"""回答流水线：敏感词 → 检索 → 阈值 → 生成 → 追加来源 → 落库。"""

from __future__ import annotations

import json

import re

import time
from dataclasses import dataclass, field

from ..knowledge.redact import redact
from ..knowledge.retriever import Hit, Retriever
from ..logging import get_logger
from ..agent.loop import AgentLoop
from ..knowledge.context import ContextBundle, build_context
from .difficulty import LEVELS
from ..conversation.context import build_context_block
from ..conversation.resolve import resolve as _resolve_reference
from ..conversation.store import record_turn as _record_turn
from ..router.intent import classify as classify_intent
from ..router.rules import match_rules
from ..router.classifier import classify as classify_strategy
from ..router.dispatch import decide as decide_route
from ..agent.runtime import AgentRuntime
from .synthesizers import choose_strategy, refine, tree, estimate_tokens
from .compose import split_agent_text as _split_agent_text, compose as _compose_answer, collect_labels as _collect_labels
from ..knowledge.multiquery import expand as _expand
from ..knowledge.linkfetch import fetch_question_links as _fetch_links
from ..knowledge.expand import expand as _expand_related
from . import prompts
from .citations import format_sources, render_sources

log = get_logger("answer")


@dataclass(slots=True)
class Answer:
    text: str
    sources: list[str]
    score: float
    grounded: bool
    latency_ms: int
    retrieval_ms: int = 0
    llm_ms: int = 0
    steps: int = 0
    trace: list = field(default_factory=list)
    route: str = ""


class AnswerPipeline:
    def __init__(self, settings, store, retriever: Retriever, llm, cli=None) -> None:
        self.settings = settings
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.cli = cli
        if self.cli is None:
            try:
                from ..feishu.client import CliSender

                self.cli = CliSender(getattr(settings, "lark_cli", "lark-cli"),
                                     getattr(settings, "lark_profile", ""))
            except Exception:  # noqa: BLE001
                self.cli = None
        self._cache: dict[str, tuple[float, Answer]] = {}
        self.searcher = self._build_searcher(settings, retriever)
        self.answer_llm = self._build_answer_llm(settings, llm)
        self._agent = (
            AgentLoop(llm, store, retriever, settings, searcher=self.searcher)
            if getattr(settings, "agent_enabled", True) else None
        )

    def refresh_index(self) -> None:
        """索引重载后重建检索器（否则 searcher 会停留在 0 chunk 状态）。"""
        try:
            self.searcher = self._build_searcher(self.settings, self.retriever)
            self._toolbox_cache = None
            log.info("searcher_refreshed", chunks=len(self.retriever.chunks))
        except Exception as exc:  # noqa: BLE001
            log.warning("searcher_refresh_failed", error=str(exc)[:120])

    # ---------- 缓存：同一问题短时间内复用，省时延与 token ----------
    def _cache_key(self, question: str) -> str:
        return question.strip().lower()[:200]

    def _cache_get(self, question: str) -> Answer | None:
        ttl = getattr(self.settings, "answer_cache_seconds", 0)
        if ttl <= 0:
            return None
        hit = self._cache.get(self._cache_key(question))
        if not hit:
            return None
        stored_at, answer = hit
        if time.time() - stored_at > ttl or not answer.grounded:
            return None
        return answer

    def _cache_put(self, question: str, answer: Answer) -> None:
        # 没有来源的答案不进缓存：避免把「无引用」的旧结果反复返回
        if getattr(self.settings, "answer_cache_seconds", 0) <= 0 or not answer.grounded:
            return
        if not answer.sources:
            return
        if len(self._cache) > 500:
            self._cache.clear()
        self._cache[self._cache_key(question)] = (time.time(), answer)

    @staticmethod
    def _build_answer_llm(settings, fallback):
        """最终作答用强模型；不可用时回退到默认模型。"""
        model = getattr(settings, "llm_answer_model", "")
        if not model or model == settings.llm_model or settings.resolved_llm != "openai":
            return fallback
        try:
            from ..answer.llm import OpenAiCompatLlm

            return OpenAiCompatLlm(
                base_url=settings.llm_base_url, api_key=settings.llm_api_key,
                model=model, max_tokens=max(settings.llm_max_tokens, 1600),
                timeout=settings.llm_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("answer_llm_init_failed", error=str(exc)[:120])
            return fallback

    @staticmethod
    def _build_searcher(settings, retriever):
        """有 embed key 且向量索引存在时用混合检索，否则退回 BM25。"""
        if not (getattr(settings, "hybrid", False) and getattr(settings, "embed_key", "")):
            return retriever
        try:
            from ..knowledge.embeddings import VectorIndex, build_embedder
            from ..knowledge.hybrid import HybridRetriever
            from ..knowledge.rerank import RerankClient

            vectors = VectorIndex(settings.data_dir / "vectors.npy", settings.data_dir / "vectors.json")
            if not vectors.load() or len(vectors) != len(retriever.chunks):
                log.warning("vector_index_missing_or_stale", vectors=len(vectors), chunks=len(retriever.chunks))
                return retriever
            embedder = build_embedder(settings)
            if getattr(embedder, "dim", None) and embedder.dim != vectors.matrix.shape[1]:
                log.error("embed_dim_mismatch", query_dim=embedder.dim, index_dim=vectors.matrix.shape[1])
                return retriever
            reranker = RerankClient(settings.embed_base, settings.embed_key, settings.rerank_model,
                                    timeout=getattr(settings, "rerank_timeout", 8))
            return HybridRetriever(
                retriever, vectors, embedder, reranker,
                top_n=settings.rerank_top_n, enabled=True,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("hybrid_init_failed", error=str(exc)[:160])
            return retriever

    # ---------- 公共入口 ----------
    def answer(self, question: str, chat_id: str, asker: str = "", progress=None, deep: bool = False,
               guard_text: str = "") -> Answer:
        started = time.perf_counter()

        def report(stage: str, detail: str = "") -> None:
            if progress:
                try:
                    progress(stage, detail)
                except Exception:  # noqa: BLE001 - 进度提示失败不影响回答
                    pass
        question = question.strip()
        if not question:
            return Answer("想问我什么？直接发问题就行。", [], 0.0, False, 0)

        guarded = guard_text or question
        if any(word in guarded for word in prompts.SENSITIVE_KEYWORDS):
            return self._finish(Answer(prompts.SENSITIVE_REPLY, [], 0.0, False, 0), started, chat_id, question)

        cached = self._cache_get(question)
        if cached:
            log.info("cache_hit", chars=len(cached.text))
            return cached

        # 先剥掉 /deep 前缀，避免污染检索词
        if question.strip().lower().startswith("/deep"):
            question = question.strip()[5:].strip()
            deep = True

        if False:  # 旧的「展开」特判已移除，改为统一 condense
            last = next((turn["content"] for turn in reversed(self.store.recent_turns(chat_id, 6))
                         if turn["role"] == "user"), "")
            if last:
                log.info("expand_followup", base=last[:40])
                question, deep = last, True

        original_question = question
        conv_block = ""
        try:
            conv_block = build_context_block(self.store, chat_id, self.llm)
            resolved = _resolve_reference(question, self.store, chat_id, self.llm)
            if resolved.get("clarify"):
                text = resolved.get("clarify_text") or "你指的是哪一条？可以再说具体一点。"
                answer = Answer(text=text, sources=[], score=0.0, grounded=True,
                                latency_ms=int((time.perf_counter() - started) * 1000),
                                route="clarify")
                return self._finish(answer, started, chat_id, original_question)
            if resolved.get("question") and resolved["question"] != question:
                log.info("reference_resolved", before=question[:30], after=resolved["question"][:40],
                         via=resolved.get("reason"))
                question = resolved["question"]
        except Exception as exc:  # noqa: BLE001
            log.warning("conversation_layer_failed", error=str(exc)[:120])

        utterance = (guard_text or "").strip() or question.strip()
        context_hint = ""
        if getattr(self, "_last_context_hint", ""):
            context_hint = self._last_context_hint
        intent = classify_intent(utterance, context_hint, self.llm)
        if intent["label"] == "chat":
            reply = self.llm.chat(
                [{"role": "system", "content": "你是文档作者的文档替身，住在飞书里。"},
                 {"role": "user", "content": question + "\n\n（闲聊：只回一句，20 字内，像同事随手回。不要介绍自己、不要罗列能力、不要举例推荐）"}],
                reasoning_effort="low", max_tokens=60).content or ""
            import re as _re

            reply = _re.split(r"[。！？\n]", reply.strip())[0].strip() or "在。"
            answer = Answer(text=reply, sources=[], score=0.0, grounded=True,
                            latency_ms=int((time.perf_counter() - started) * 1000), route="intent·chat")
            return self._finish(answer, started, chat_id, original_question)

        if intent["label"] in ("meta", "verify") and conv_block:
            # 仍允许调工具（如取引用消息前后几条），但作答只陈述确认结果
            self._meta_mode = intent["label"]
            log.info("meta_mode", label=intent["label"])

        # 四层路由：规则 → 分类 → 置信度 → 预算
        rule_hit = match_rules(question)
        if rule_hit is not None and rule_hit.action in ("refuse", "chitchat"):
            decision = decide_route(rule_hit, {})
        else:
            decision = decide_route(rule_hit, classify_strategy(question, self.llm))
        level = LEVELS.get(decision.level, LEVELS["L2"])
        try:
            self.store.log_routing(question, decision.rule, decision.strategy, decision.path,
                                   decision.level, decision.confidence, decision.reason)
        except Exception:  # noqa: BLE001
            pass
        log.info("route_decided", rule=decision.rule or "-", strategy=decision.strategy,
                 path=decision.path, level=decision.level, confidence=decision.confidence)

        if decision.path == "refuse":
            text = prompts.REFUSAL_TEMPLATE.format(question=question[:60])
            answer = Answer(text=text, sources=[], score=0.0, grounded=False,
                            latency_ms=int((time.perf_counter() - started) * 1000),
                            route="refuse")
            return self._finish(answer, started, chat_id, question)
        question = self._condense_question(question, chat_id)

        # 服务端先决定「读多少」：注入全文/目录，再让 Agent 取证
        top_k = 1 if level.name == "L1" else (40 if level.name == "L4" else 4)
        if level.name in ("L2", "L3") and getattr(self.settings, "multi_query", False):
            seed_hits = self._multi_search(question, top_k)
        elif not isinstance(self.searcher, Retriever):
            seed_hits = self.searcher.search(question, top_k=top_k)
        else:
            seed_hits = self.retriever.search(question, top_k=top_k)
        # 上下文压缩：低于最高分 30% 的召回直接丢弃（EmbeddingsFilter 的思路）
        if seed_hits and getattr(self.settings, "context_compress_floor", 0.3) > 0:
            top_score = max(float(getattr(h, "score", 0.0)) for h in seed_hits)
            floor = top_score * getattr(self.settings, "context_compress_floor", 0.3)
            kept_hits = [h for h in seed_hits if float(getattr(h, "score", 0.0)) >= floor]
            if kept_hits:
                seed_hits = kept_hits[:20]

        bundle = build_context(
            seed_hits, self.retriever.chunks,
            mode="full_scan" if level.name == "L4" else "compact",
            question=question,
        )
        # 用户贴的链接：抓下来并入本轮资料（gpt-researcher browse_urls 的做法）
        linked = _fetch_links(getattr(self, "cli", None), question)
        if linked:
            extra = "\n\n".join(f"《{title}》\n{body}" for title, _url, body in linked)
            bundle.text = bundle.text.replace("【资料结束】", f"\n\n【用户提供的链接】\n{extra}\n【资料结束】")
            for title, url, body in linked:
                bundle.segments.append((f"《{title}》", url, body))
            bundle.docs = list(dict.fromkeys(bundle.docs + [t for t, _u, _b in linked]))
            log.info("links_merged", count=len(linked), chars=len(extra))

        # 关联扩展：从命中内容抽实体，去其他文档找相关内容（最多 2 跳 / 6 块）
        try:
            related = _expand_related(bundle, self.searcher, question,
                                      chunks=self.retriever.chunks)
        except Exception as exc:  # noqa: BLE001
            log.warning("expand_failed", error=str(exc)[:120])
            related = []
        if related:
            extra = "\n\n".join(f"{label}\n{body[:1200]}" for label, _url, body in related)
            bundle.text = bundle.text.replace(
                "【资料结束】", f"\n\n【关联资料】\n{extra}\n【资料结束】")
            bundle.segments.extend(related)
            log.info("related_merged", chunks=len(related))

        log.info("context_built", strategy=bundle.strategy[:80], chars=bundle.chars)

        # 默认走 agent：模型自己决定查什么（规则只保留安全拦截）
        if (getattr(self.settings, "agent_runtime", True)
                and decision.path in ("agent", "pipeline", "reply")):
            runtime = AgentRuntime(self.settings, self._agent_handlers(chat_id), progress=report,
                                   llm=self.llm, context_block=conv_block,
                                   resolve_label=lambda lab: self._resolve_label(lab, bundle))
            result = runtime.run(question, session_id=f"chat:{chat_id}", decision=decision,
                                 meta_mode=getattr(self, "_meta_mode", ""))
            self._want_steps = getattr(result, "shape", "") == "steps"
            if result.ok and result.text:
                body = result.text
                if getattr(result, "sources", None):
                    answer = Answer(text=body, sources=result.sources, score=0.0, grounded=True,
                                    latency_ms=result.elapsed_ms, steps=result.steps,
                                    trace=result.trace, route=f"{decision.strategy}·{decision.level}")
                    self._cache_put(question, answer)
                    return self._finish(answer, started, chat_id, question)
                # 伪链接拍平（模型会把小节名当 URL）
                body = re.sub(r"\[([^\]]+)\]\((?!https?://)[^)]*\)", r"\1", body)
                conclusion, analysis, unknown = _split_agent_text(body)
                label_urls = self._label_url_map(bundle)
                body, sources = _compose_answer(conclusion, analysis, unknown, label_urls,
                                               resolver=lambda lab: self._resolve_label(lab, bundle))
                answer = Answer(text=body, sources=sources, score=0.0, grounded=bool(sources),
                                latency_ms=result.elapsed_ms, steps=result.steps,
                                trace=result.trace, route=f"{decision.strategy}·{decision.level}")
                try:
                    self.store.log_trace(question, answer.route, result.trace, result.elapsed_ms)
                except Exception:  # noqa: BLE001
                    pass
                self._cache_put(question, answer)
                return self._finish(answer, started, chat_id, question)
            log.warning("agent_fallback_to_pipeline", ms=result.elapsed_ms)

        # 多主题文档：按大节覆盖，避免只答一条主线
        from .sections import candidate as _coverage_candidate, coverage_answer as _coverage_answer
        primary_doc = bundle.docs[0] if bundle.docs else ""
        primary_segments = [
            seg for seg in bundle.segments if primary_doc and primary_doc in seg[0]
        ]
        log.info("coverage_check", level=level.name, segments=len(primary_segments),
                 candidate=_coverage_candidate(primary_segments),
                 doc=primary_doc[:20] if primary_doc else "")
        if (getattr(self.settings, "coverage_answer", False)
                and primary_segments and _coverage_candidate(primary_segments)
                and level.name in ("L2", "L3")):
            report("📚 分大节核对")
            covered = _coverage_answer(self.answer_llm, question, primary_segments)
            if covered[0]:
                body, used = covered
                src = "\n".join(f"{i}. [{label}]({url})" if url else f"{i}. {label}"
                                 for i, (label, url) in enumerate(used, 1))
                text = f"{body}\n\n来源：\n{src}" if used else body
                answer = Answer(text=self._trim_body(text),
                                sources=[l for l, _ in used], score=0.0, grounded=bool(used),
                                latency_ms=0, retrieval_ms=0, steps=2)
                self._cache_put(question, answer)
                return self._finish(answer, started, chat_id, question)

        # L4 深度：按体量选 refine / tree，避免只读到一部分
        if getattr(level, "name", "") == "L4" and bundle.text:
            strategy = "tree"  # L4 固定 map-reduce：refine 逐段改写会漂移
            report("🧠 分段精读，最后汇总" if strategy == "tree" else "📑 逐段补充阅读")
            deep = self._deep_answer(question, bundle, chat_id, strategy)
            if deep:
                text, labels = deep
                answer = Answer(text=text, sources=labels, score=0.0, grounded=bool(labels),
                                latency_ms=0, retrieval_ms=0, steps=2)
                self._cache_put(question, answer)
                return self._finish(answer, started, chat_id, question)

        # 枚举模式：问题要「列步骤/流程」时，用提纲当骨架，禁止摘要化
        if bundle.segments and getattr(self, "_want_steps", False):
            report("📋 按提纲逐条核对")
            enum = self._enum_answer(question, bundle, chat_id, level)
            if enum:
                text, labels = enum
                answer = Answer(text=text, sources=labels, score=0.0, grounded=bool(labels),
                                latency_ms=0, retrieval_ms=0, steps=1,
                                route=f"{decision.strategy}·{decision.level}")
                self._cache_put(question, answer)
                return self._finish(answer, started, chat_id, question)

        # 主路径：结构化作答（结论 + 逐条依据），引用由程序校验并渲染
        if bundle.text and not deep:
            report("📄 资料到手，正在核对")
            structured = self._structured_answer(question, bundle, chat_id, level, conv_block)
            if structured:
                text, labels = structured
                answer = Answer(text=text, sources=labels, score=0.0, grounded=bool(labels),
                                latency_ms=0, retrieval_ms=0, steps=1,
                                route=f"{decision.strategy}·{decision.level}")
                self._cache_put(question, answer)
                return self._finish(answer, started, chat_id, question)

        if self._agent is not None:
            history = self.store.recent_turns(chat_id, limit=6)
            result = self._agent.run(
                question, history=history, progress=lambda text: report(text), deep=deep,
                extra_context=bundle.text,
                max_steps_override=level.max_steps,
                budget_override=level.budget_s,
            )
            if result and result.text.strip():
                if not result.sources and bundle.sections:
                    result.sources = list(bundle.sections[:3])
                labels = self._normalize_sources(result.sources[:3], bundle)
                answer = Answer(
                    text=result.text,
                    sources=labels,
                    score=0.0,
                    grounded=bool(labels),
                    latency_ms=0,
                    retrieval_ms=0,
                    llm_ms=result.elapsed_ms,
                    steps=result.steps,
                )
                self._cache_put(question, answer)
                return self._finish(answer, started, chat_id, question)

        report("🔍 正在检索我的笔记…")
        retrieve_started = time.perf_counter()
        if isinstance(self.searcher, Retriever):
            hits = self.retriever.search_diverse(question, top_k=self.settings.top_k)
        else:
            hits = self.searcher.search(question, top_k=self.settings.top_k)
        retrieval_ms = int((time.perf_counter() - retrieve_started) * 1000)
        top_score = hits[0].score if hits else 0.0

        # 实体兜底：问题里带标识符（dataset-x 这类）时，
        # 先在语料里做字面子串匹配——语义检索对专利名/编号常常失效。
        if (not hits or top_score < self.settings.min_score):
            from ..knowledge.expand import _substring_hits, extract_entities

            rescued: list[tuple[str, str, str]] = []
            seen_labels: set[str] = set()
            for entity in extract_entities(question, limit=2):
                if len(entity) < 6 or not any(ch.isdigit() for ch in entity + "-_"):
                    continue
                rescued.extend(_substring_hits(self.retriever.chunks, entity, seen_labels, limit=2))
                seen_labels.update(label for label, _u, _b in rescued)
            if rescued:
                log.info("entity_rescue", chunks=len(rescued), question=question[:40])
                hits = [Hit(chunk=c, score=self.settings.min_score + 0.1)
                        for c in self.retriever.chunks
                        for label, _u, body in rescued
                        if body is c.text][:4]
                top_score = hits[0].score if hits else 0.0

        if not hits or top_score < self.settings.min_score:
            log.info("low_score_refusal", score=round(top_score, 3), question=question[:40])
            text = prompts.REFUSAL_TEMPLATE.format(question=question[:60])
            # 拒答前给「可能相关」的文档线索，比只说没有更有用（但绝不编答案）
            related = self.retriever.search_relaxed(question, top_k=2)
            if related:
                lines = [
                    "",
                    "不过我笔记里这两处可能相关，你可以自己翻一下：",
                ]
                for hit in related:
                    label = hit.chunk.citation
                    if hit.chunk.doc_url:
                        lines.append(f"- 《{label}》{hit.chunk.doc_url}")
                    else:
                        lines.append(f"- 《{label}》")
                text += "\n".join(lines)
            answer = Answer(text, [h.chunk.citation for h in related], top_score, False, 0, retrieval_ms, 0)
            if asker:
                self.store.add_unresolved(chat_id, asker, question)
            return self._finish(answer, started, chat_id, question, hits)

        docs = {hit.chunk.doc_title for hit in hits}
        report(
            f"📚 找到 {len(hits)} 段材料，正在组织回答…",
            "、".join(sorted(docs)[:3]),
        )
        blocks = self._build_blocks(hits)
        history = self.store.recent_turns(chat_id, limit=6)
        user_prompt = prompts.build_user_prompt(question, blocks, history)

        llm_started = time.perf_counter()
        try:
            draft = self.llm.complete(prompts.SYSTEM, user_prompt).strip()
        except Exception as exc:  # noqa: BLE001
            log.error("llm_failed", error=str(exc)[:200])
            draft = ""
        llm_ms = int((time.perf_counter() - llm_started) * 1000)

        if not draft:
            draft = self._fallback_from_hits(hits)

        draft, _ = redact(draft)  # 双保险：模型若复述敏感串，也在这里抹掉
        labels = format_sources(hits, limit=3)
        urls = {hit.chunk.citation: hit.chunk.doc_url for hit in hits if hit.chunk.doc_url}
        text = draft + render_sources(labels, urls)
        text = self._trim(text, limit=self.SAFETY_MAX)

        answer = Answer(text, labels, top_score, True, 0, retrieval_ms, llm_ms)
        self._cache_put(question, answer)
        return self._finish(answer, started, chat_id, question, hits)

    def _condense_question(self, question: str, chat_id: str) -> str:
        """把「然后呢 / 这个怎么弄」这类指代改写成独立问题，避免检索跑偏。"""
        history = self.store.recent_turns(chat_id, limit=4)
        if not history:
            return question
        # 闲聊/问候不参与改写：改写了会把「你好呀」变成检索问题（实测事故）
        if len(question.strip()) <= 8 and not any(ch in question for ch in "?？怎么哪什么如何"):
            return question
        snippet = "\n".join(f"{t['role']}: {t['content'][:120]}" for t in history[-4:])
        prompt = (
            "把用户最新这句话改写成一句不依赖上下文、可以独立检索的问题。\n"
            "只输出 JSON：{\"standalone\": \"改写后的问题\"}\n"
            "如果这句话本身已经是完整问题或是问候/闲聊，standalone 原样返回。\n\n"
            f"最近对话：\n{snippet}\n\n最新一句：{question}"
        )
        # 结构化输出（照 OpenAI structured outputs / dspy Signature 的做法）：
        # 让模型只填字段，就不存在「把推理写进结果」的问题，无需再靠关键词兜底。
        import json as _json

        try:
            try:
                reply = self.llm.chat(
                    [{"role": "user", "content": prompt}],
                    reasoning_effort="none",
                    response_format={"type": "json_object"},
                )
            except TypeError:
                reply = self.llm.chat([{"role": "user", "content": prompt}], reasoning_effort="none")
            raw = (reply.content or "").strip()
            try:
                rewritten = str(_json.loads(raw).get("standalone", "")).strip()[:120]
            except _json.JSONDecodeError:
                rewritten = raw[:120] if raw.startswith("{") is False and len(raw) <= 120 else ""
            from ..knowledge.retriever import content_terms as _terms

            original_terms = set(_terms(question))
            rewritten_terms = set(_terms(rewritten))
            keep = bool(original_terms & rewritten_terms) or not original_terms
            if rewritten and rewritten != question and keep:
                log.info("question_rewritten", before=question[:40], after=rewritten[:60])
                return rewritten
        except Exception as exc:  # noqa: BLE001
            log.debug("condense_failed", error=str(exc)[:100])
        return question

    ANSWER_SCHEMA = (
        "只输出 JSON，不要多余文字：\n"
        '{"conclusion": "结论：1~2 句，用白话说清答案，不要出现内部字段名", '
        '"background": "背景：为什么是这样（1~2 句，可省略）", '
        '"analysis": "怎么做：编号步骤，写清在哪个页面/菜单/命令操作；每条末尾用（[来源n](url)）标注", '
        '"caveats": ["注意点：1~2 条容易踩的坑"], '
        '"glossary": [{"term": "内部名词", "plain": "一句白话解释"}], '
        '"points": [{"text": "一条要点", "evidence": "资料里逐字摘录的原句（≤80字）"}], '
        '"unknown": ["笔记里没有覆盖的点"]}\n'
        "硬性要求：\n"
        "0a) 全文控制在 400 字以内，要点最多 3 条；一句话能说清就不展开。\n"
        "0) 引用只能写编号 `[1]`、`[2]`（对应「可用来源」），不要写文档名。\n"
        "0) 每一条 analysis / points 末尾必须带 `（[来源n](url)）`，n 取自下方「可用来源」编号；"
        "没有对应来源的句子不要写，或写进 unknown。\n"
        "1) conclusion 必须单独成段，只放结论，且**先给已确认的可行做法/事实**，"
        "不要用「笔记里没有」「笔记里只写了」开头（缺口一律写进 unknown）；\n"
        "2) analysis 另起一段，用 2~4 个小点说明依据与推理；\n"
        "3) 「不确定」只放在 unknown 字段里，**不要写进 conclusion 或 analysis**；\n"
        "4) 不要把「笔记里没有」放在开头，先答你知道的，再在 unknown 里说明缺什么；\n"
        "5) 凡是要用户执行的命令，必须放在 ```bash 代码块里（每个步骤一块），不要写成行内。\n"
        "6) 引用统一写（《文档名》· 小节），系统会转成编号与链接。"
    )

    def _deep_answer(self, question: str, bundle: ContextBundle, chat_id: str, strategy: str):
        """长文：tree（分段提炼）或 refine（逐段补充）。"""
        if strategy == "refine":
            body = refine(self.answer_llm, question, bundle.text)
        else:
            body = tree(self.answer_llm, question, bundle.text)
        if not body:
            return None
        labels = [seg[0] for seg in bundle.segments[:3]]
        sources = "\n".join(f"[{i}] {l}" for i, l in enumerate(labels, 1))
        text = body + (f"\n\n来源：\n{sources}" if labels else "")
        log.info("deep_answer", strategy=strategy, chars=len(text), labels=len(labels))
        return self._trim_body(text), labels

    def _map_reduce_answer(self, question: str, bundle: ContextBundle, chat_id: str):
        """分段提炼 → 合并成完整答案。段间并行 2 路（gpt-researcher 默认 concurrency=2）。"""
        import concurrent.futures

        text = bundle.text
        size = 8000
        segments = [text[i:i + size] for i in range(0, len(text), size)][:4]
        if len(segments) <= 1:
            return None

        def map_segment(seg: str) -> str:
            prompt = (
                f"问题：{question}\n\n"
                "从下面这段资料里提取与问题直接相关的要点，保留具体数字、命令、结论；"
                "没有相关内容就只回「无」。不要展开无关内容。\n\n" + seg
            )
            try:
                reply = self.answer_llm.chat(
                    [{"role": "user", "content": prompt}], reasoning_effort="low"
                )
                return (reply.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                log.warning("map_segment_failed", error=str(exc)[:120])
                return ""

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            partials = list(pool.map(map_segment, segments))
        useful = [p for p in partials if p and p != "无"]
        if not useful:
            return None

        merged = "\n\n".join(f"【第{i}段】\n{p}" for i, p in enumerate(useful, 1))
        prompt = (
            f"问题：{question}\n\n下面是分段精读的结果，请合并成一份完整回答：\n"
            "① 先给结论；② 再按主题分节（背景/做法/数据/风险等），每节 2~4 句；"
            "③ 只用这些材料里的内容，材料没有的写进「不确定」。\n\n" + merged
        )
        try:
            reply = self.answer_llm.chat(
                [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": prompt}],
                reasoning_effort="low",
            )
            body = (reply.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.error("reduce_failed", error=str(exc)[:160])
            return None
        if not body:
            return None

        labels = [bundle.segments[0][0]] if bundle.segments else []
        text_out = body + ("\n\n来源：\n" + "\n".join(f"[{i}] {l}" for i, l in enumerate(labels, 1)) if labels else "")
        log.info("map_reduce_done", segments=len(segments), useful=len(useful), chars=len(text_out))
        return self._trim_body(text_out), labels

    def _enum_answer(self, question: str, bundle: ContextBundle, chat_id: str, level=None):
        """提纲驱动：先把步骤骨架抽出来，再让模型逐步补内容，不自己挑。"""
        steps: list[str] = []
        step_label = ""
        for label, _url, body in bundle.segments:
            import re as _re
            for line in body.splitlines():
                stripped = line.strip()
                if _re.search(r'(step\s*"?\d+\s*/\s*\d+"?|第\s*\d+\s*步)', stripped, _re.I):
                    if stripped not in steps:
                        steps.append(stripped[:120])
                        step_label = step_label or label
        if len(steps) < 3:
            return None

        skeleton = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        prompt = (
            f"问题：{question}\n\n"
            f"笔记里这一节一共有 {len(steps)} 步，骨架如下（顺序固定，不许增删）：\n{skeleton}\n\n"
            "请逐条补全每一步「具体做什么」，只能用下面资料里的内容，每条一到两句话。\n"
            "输出格式：每行一条，以「- 」开头，不要写标题、不要总结、不要漏掉任何一步。\n\n"
            f"资料：\n{bundle.text[:24000]}"
        )
        try:
            reply = self.answer_llm.chat(
                [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": prompt}],
                reasoning_effort="low",
            )
            body = (reply.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.error("enum_answer_failed", error=str(exc)[:160])
            return None
        if not body:
            return None

        lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith(("-", "1", "2", "3"))]
        if len(lines) < len(steps) * 0.6:
            log.warning("enum_incomplete", got=len(lines), expect=len(steps))
        text = f"共 {len(steps)} 步：\n" + "\n".join(lines)
        url = ""
        for seg_label, seg_url, _body in bundle.segments:
            if step_label and (step_label in seg_label or seg_label in step_label):
                url, step_label = seg_url, seg_label
                break
        text += f"\n\n来源：\n1. [{step_label}]({url})" if url else f"\n\n来源：\n1. {step_label}"
        log.info("enum_answer", steps=len(steps), lines=len(lines))
        # 枚举类问题天然长，给足空间，宁长勿缺
        return self._trim_body(text), [step_label]

    def _verify_points(self, kept: list[tuple[str, int]], bundle: ContextBundle) -> list[tuple[str, int]]:
        """逐条判定「摘句能否支持这条结论」，判不出的丢掉（RAGAS faithfulness 的做法）。"""
        if not kept:
            return kept
        lines = []
        for index, (text, _number) in enumerate(kept, 1):
            lines.append(f'{index}. 结论：{text}')
        prompt = (
            "下面每条「结论」都要判断：能否从「资料」中直接得出？\n"
            "只能基于资料，不要用常识补。\n"
            + "\n".join(lines)
            + f"\n\n资料：\n{bundle.text[:12000]}\n\n"
            '只输出 JSON：{"1": true, "2": false, ...}（true=资料能支持，false=不支持）'
        )
        try:
            reply = self.answer_llm.chat(
                [{"role": "user", "content": prompt}], reasoning_effort="low"
            )
            data = _parse_json((reply.content or "").strip()) or {}
        except Exception as exc:  # noqa: BLE001
            log.warning("nli_verify_failed", error=str(exc)[:120])
            return kept

        verified: list[tuple[str, int]] = []
        for index, point in enumerate(kept, 1):
            verdict = data.get(str(index))
            if verdict is False or str(verdict).lower() in ("false", "0", "no"):
                log.info("point_dropped_by_nli", text=point[0][:40])
                continue
            verified.append(point)
        log.info("nli_verified", before=len(kept), after=len(verified))
        return verified

    SHAPES = {
        "terse": "只写一两句话直接回答，不要列点、不要分节。",
        "bullets": "先一句结论，再列 3~5 条要点，每条一行。",
        "analysis": "先说结论，再列依据（每条带 [n]），最后用一句写不确定的地方。",
        "sections": "可以分节写：背景 / 做法 / 关键数据 / 风险或待办，每节 2~4 句。",
    }

    @staticmethod
    def _fmt_source(label: str, url: str) -> str:
        label = (label or "").strip().strip("[]")
        if not label:
            return ""
        return f"[{label}]({url})" if url else label

    def _normalize_sources(self, sources: list, bundle) -> list[str]:
        """把任意来源（heading_path / (label,url) / 已格式化）统一成带链接的标签。"""
        out: list[str] = []
        seen: set[str] = set()
        for item in sources or []:
            label, url = (item if isinstance(item, (tuple, list)) and len(item) == 2 else (str(item), ""))
            label = str(label).strip()
            if not label:
                continue
            if not url:
                # 用 segment 反查 url；再不行用文档级 url
                for seg_label, seg_url, _body in getattr(bundle, "segments", []):
                    if label in seg_label or seg_label.endswith(label):
                        url = seg_url
                        label = seg_label
                        break
            label = label if label.startswith("《") else label
            text = self._fmt_source(label, url)
            if text and text not in seen:
                seen.add(text)
                out.append(text)
        return out[:6]

    def _resolve_label(self, label: str, bundle=None) -> str:
        """把「文档 · 小节」模糊匹配到真实链接：文档名必须对上，小节用相似度取最优。"""
        import difflib

        segments = getattr(bundle, "segments", []) if bundle is not None else []
        if not segments:
            return ""
        doc = label.split("》")[0].lstrip("《").strip()
        section = label.split("·", 1)[-1].strip().strip("）》")
        best_url, best_score = "", 0.0
        for seg_label, seg_url, _body in segments:
            seg_doc = seg_label.split("》")[0].lstrip("《").strip()
            seg_section = seg_label.split("·", 1)[-1].strip() if "·" in seg_label else ""
            if doc and seg_doc and doc not in seg_doc and seg_doc not in doc:
                continue
            score = difflib.SequenceMatcher(None, section, seg_section).ratio()
            if score > best_score:
                best_url, best_score = seg_url, score
        if best_score >= 0.5:
            return best_url
        # 退一步：只要文档名匹配得上就用文档链接
        for seg_label, seg_url, _body in segments:
            seg_doc = seg_label.split("》")[0].lstrip("《").strip()
            if doc and (doc in seg_doc or seg_doc in doc):
                return seg_url
        return ""

    def _label_url_map(self, bundle=None) -> dict[str, str]:
        """「文档 · 小节」→ 飞书链接；用于把正文引用转成可点链接。"""
        mapping: dict[str, str] = {}
        segments = getattr(bundle, "segments", []) if bundle is not None else []
        for seg_label, seg_url, _body in segments:
            title = seg_label.split("》")[0].lstrip("《") if "》" in seg_label else seg_label
            tail = seg_label.split("》·", 1)[-1].strip() if "》·" in seg_label else ""
            if tail:
                mapping[f"《{title}》· {tail}"] = seg_url
                mapping[f"{title} · {tail}"] = seg_url
            if title:
                mapping.setdefault(f"《{title}》", seg_url)
        for chunk in self.retriever.chunks:
            if chunk.doc_url:
                mapping.setdefault(f"《{chunk.doc_title}》", chunk.doc_url)
        return mapping

    def _extract_sources_from_text(self, text: str, bundle=None) -> list[str]:
        """从答案正文里抓来源（支持《文档》· 小节 和 文档 · 小节 两种写法），补上链接。"""
        import re as _re

        segments = getattr(bundle, "segments", []) if bundle is not None else []
        known_titles = []
        for seg_label, seg_url, _body in segments:
            title = seg_label.split("》")[0].lstrip("《") if "》" in seg_label else seg_label
            if title and (title, seg_url) not in known_titles:
                known_titles.append((title, seg_url))

        patterns = [
            r"《[^》]{1,40}》\s*·\s*[^\n，。；）]{1,40}",          # 《文档》· 小节
            r"[^\n，。；：（）]{2,40}\s*·\s*[^\n，。；）]{1,40}",   # 文档 · 小节
        ]
        raw: list[str] = []
        for pattern in patterns:
            raw.extend(_re.findall(pattern, text or ""))

        out, seen = [], set()
        for label in raw[:12]:
            label = label.strip(" ·")
            if not label or label in seen:
                continue
            url = ""
            for seg_label, seg_url, _body in segments:
                if label in seg_label or seg_label.endswith(label):
                    url, label = seg_url, seg_label
                    break
            if not url:
                for item in known_titles:
                    title = item[0] if len(item) > 0 else ""
                    seg_url = item[1] if len(item) > 1 else ""
                    if title and title in label:
                        url = seg_url
                        break
            text_label = label if label.startswith("《") else f"《{label}》"[0] + label
            seen.add(label)
            out.append(f"[{label}]({url})" if url else label)
        return out[:6]

    def _agent_handlers(self, chat_id: str):
        """把工具能力包成 agent 可调用的函数。"""
        from ..knowledge.expand import _substring_hits, extract_entities
        from ..knowledge.linkfetch import fetch_link, extract_links

        toolbox = self._toolbox()

        def search_notes(params: dict) -> str:
            raw = toolbox.search_notes(str(params.get("query", "")), k=4)
            try:
                data = json.loads(raw)
                lines = []
                for item in (data.get("items") or [])[:4]:
                    lines.append(f"【出处：《{item.get('doc','')}》· {item.get('section','')}】{item.get('snippet','')}")
                if lines:
                    return "\n".join(lines)
            except Exception:  # noqa: BLE001
                pass
            return raw

        def open_section(params: dict) -> str:
            raw = toolbox.open_section(str(params.get("doc_token", "")),
                                       str(params.get("heading_contains", "")),
                                       int(params.get("page", 1) or 1))
            try:
                data = json.loads(raw)
                prefix = f"【出处：《{data.get('doc','')}》· {data.get('section','')}】"
                return prefix + str(data.get("content", ""))[:1000]
            except Exception:  # noqa: BLE001
                return raw

        def list_docs(_params: dict) -> str:
            return toolbox.list_docs()

        def find_related(params: dict) -> str:
            entity = str(params.get("entity", ""))
            hits = _substring_hits(self.retriever.chunks, entity, set(), limit=3)
            if not hits:
                found = self.searcher.search(entity, top_k=3) if self.searcher else []
                hits = [(f"《{h.chunk.doc_title}》· {h.chunk.heading_path}", h.chunk.doc_url, h.chunk.text)
                        for h in found]
            return "\n\n".join(f"{label}\n{body[:600]}" for label, _u, body in hits) or "没有找到相关内容"

        def follow_citation(params: dict) -> str:
            tokens = extract_entities(str(params.get("query", "")), limit=2)
            for token in tokens:
                hits = _substring_hits(self.retriever.chunks, token, set(), limit=2)
                if hits:
                    return "\n\n".join(f"{label}\n{body[:600]}" for label, _u, body in hits)
            return "没有找到被引用的文档内容"

        def fetch_link_tool(params: dict) -> str:
            url = str(params.get("url", ""))
            links = extract_links(url) or []
            if not links:
                return "链接格式无法识别"
            kind, token, full = links[0]
            title, body = fetch_link(self.cli, kind, token, full)
            return f"《{title}》\n{body}" if body else "链接读取失败"

        def base_records(params: dict) -> str:
            target = str(params.get("url_or_token", ""))
            links = extract_links(target)
            if links:
                kind, token, full = links[0]
                if params.get("table_id"):
                    full = f"{full}&table={params['table_id']}"
                title, body = fetch_link(self.cli, kind, token, full)
                return f"《{title}》\n{body}" if body else "表格读取失败"
            return "需要传入 Base 链接"

        def search_conversations(params: dict) -> str:
            from ..feishu.history import (fetch_messages, search_messages,
                                          store_messages)
            
            query = str(params.get("query", ""))
            try:
                store_messages(self.store, fetch_messages(self.cli, chat_id, days=7, limit=50))
            except Exception:  # noqa: BLE001
                pass
            hits = search_messages(self.store, chat_id, query, limit=6)
            if hits:
                return "聊天记录里找到：\n" + "\n".join(
                    f"{h.get('when_label', '')} {h.get('text', '')[:120]}" for h in hits)

            result = answer_conversation_query(
                str(params.get("query", "")) or "最近聊了什么", self.store, chat_id)
            if result:
                return result["text"]
            rows = self.store.search_turns(str(params.get("query", "")), limit=3)
            if not rows:
                return "本机器人的对话记录里没有相关条目"
            return "\n\n".join(f"[{role}] {content[:200]}" for role, content in rows)

        def list_recent_conversations(params: dict) -> str:
            from ..feishu.history import fetch_messages, recent_messages, store_messages

            days = int(params.get("days", 1) or 1)
            try:
                msgs = fetch_messages(self.cli, chat_id, days=max(days, 1), limit=50)
                if msgs:
                    store_messages(self.store, msgs)
            except Exception as exc:  # noqa: BLE001
                log.warning("history_fetch_failed", error=str(exc)[:120])
            rows = recent_messages(self.store, chat_id, days=max(days, 1), limit=30)
            if not rows:
                return f"最近 {days} 天这个会话里没有可读的聊天记录。"
            lines = [f"{r.get('when_label', '')}  {r.get('text', '')[:120]}" for r in rows]
            return f"最近 {days} 天这个会话有 {len(rows)} 条消息：\n" + "\n".join(lines)

        def search_memory(params: dict) -> str:
            from ..conversation.memory_search import search as _search

            query = str(params.get("query", ""))
            rows = _search(self.store, chat_id, query, limit=int(params.get("limit", 5) or 5))
            from ..conversation.facts import search as _facts

            facts = _facts(self.store, chat_id, query, limit=3)
            if facts:
                head = "关于他的一些事实：\n" + "\n".join(f"- {f}" for f in facts)
                body = "\n".join(f"{r['when']}  {r['text'][:120]}" for r in rows)
                return head + ("\n\n相关聊天：\n" + body if body else "")
            if not rows:
                return "历史聊天记录里没有相关消息"
            return "\n".join(f"{r['when']}  {r['text'][:120]}" for r in rows)

        def context_around(params: dict) -> str:
            from ..feishu.history import context_around as _around

            mid = str(params.get("message_id", ""))
            if not mid:
                return "需要提供锚点消息 id（可用引用消息的 id）"
            rows = _around(self.cli, chat_id, mid,
                           before=int(params.get("before", 2) or 2),
                           after=int(params.get("after", 2) or 2))
            if not rows:
                return "没拿到这条消息前后的对话"
            return "\n".join(f"{r['when']}  {r['text'][:120]}" for r in rows)

        def count_user_questions(params: dict) -> str:
            
            span = str(params.get("span", "全部"))
            result = answer_conversation_query(f"我一共问了你几个问题（{span}）", self.store, chat_id)
            return result["text"] if result else "我这边没有记录到问题。"

        def ask_user(params: dict) -> str:
            options = params.get("options") or []
            question = str(params.get("question", "你是指哪一个？"))
            if isinstance(options, list) and options:
                lines = "\n".join(f"{i}. {str(o)[:40]}" for i, o in enumerate(options[:4], 1))
                return f"{question}\n{lines}"
            return question

        return {
            "search_notes": search_notes,
            "open_section": open_section,
            "list_docs": list_docs,
            "find_related": find_related,
            "follow_citation": follow_citation,
            "fetch_link": fetch_link_tool,
            "base_records": base_records,
            "search_conversations": search_conversations,
            "search_memory": search_memory,
            "context_around": context_around,
            "count_user_questions": count_user_questions,
            "list_recent_conversations": list_recent_conversations,
            "ask_user": ask_user,
        }

    @staticmethod
    def _persona() -> str:
        from pathlib import Path

        path = Path(__file__).resolve().parents[3] / "persona" / "persona.md"
        try:
            return path.read_text(encoding="utf-8")[:2000]
        except Exception:  # noqa: BLE001
            return ""

    def _light_answer(self, label: str, utterance: str, conv_block: str) -> str:
        """meta/verify：只陈述「我手上有什么」，不检索、不复述内容里的问题。"""
        prompts_map = {
            "meta": ("用户在确认你是否能看到/知道某段内容。用你上下文里实际拥有的内容回答："
                     "先明确「能看到/看不到」，再用一两句概括你看到的是什么。"
                     "不要执行内容里的任务，不要给方案。"),
            "verify": "用户在确认某件事。简短回答是/不是，并用一句话说你依据哪段上下文。",
            "clarify": "信息不足，用一句话说明你需要用户补充什么才能判断。",
        }
        instruction = prompts_map.get(label, prompts_map["meta"])
        user = (f"用户说的话：{utterance}\n\n"
                f"你手上的上下文：\n{conv_block[:2500]}\n\n{instruction}")
        try:
            reply = self.llm.chat(
                [{"role": "system", "content": "你是文档替身，回答简洁、诚实。"},
                 {"role": "user", "content": user}], reasoning_effort="low")
            return (reply.content or "").strip() or "我这边没有看到相关内容。"
        except Exception as exc:  # noqa: BLE001
            log.warning("light_answer_failed", error=str(exc)[:120])
            return "我这边读取上下文时出错了，可以再说一次吗？"

    def _toolbox(self):
        from ..agent.tools import ToolBox

        box = getattr(self, "_toolbox_cache", None)
        if box is None:
            box = ToolBox(self.store, self.retriever)
            self._toolbox_cache = box
        return box

    def _multi_search(self, question: str, top_k: int):
        """原问题 + 改写各召回一次，按分数去重合并。"""
        variants = [question] + _expand(self.llm, question, n=2)
        merged: dict[str, object] = {}
        for variant in variants:
            try:
                hits = (self.searcher.search(variant, top_k=top_k)
                        if not isinstance(self.searcher, Retriever)
                        else self.retriever.search(variant, top_k=top_k))
            except Exception as exc:  # noqa: BLE001
                log.warning("variant_search_failed", variant=variant[:30], error=str(exc)[:80])
                continue
            for hit in hits or []:
                chunk = getattr(hit, "chunk", None)
                if chunk is None:
                    continue
                key = self._chunk_key(chunk)
                best = merged.get(key)
                if best is None or getattr(hit, "score", 0) > getattr(best, "score", 0):
                    merged[key] = hit
        hits = sorted(merged.values(), key=lambda h: getattr(h, "score", 0), reverse=True)
        log.info("multi_search", variants=len(variants), hits=len(hits))
        return hits[: max(top_k, 6)]

    @staticmethod
    def _chunk_key(chunk) -> str:
        return f"{chunk.doc_token}:{chunk.heading_path}:{chunk.ordinal}"

    def _structured_answer(self, question: str, bundle: ContextBundle, chat_id: str, level=None,
                           conv_block: str = ""):
        """结构化作答：每条结论必须配原文摘句；摘句校验不过就丢弃。"""
        history = self.store.recent_turns(chat_id, limit=4)
        persona = self._persona()
        if persona:
            history = [{"role": "system", "content": "以下是你的身份与说话方式，务必遵守：\n" + persona}] + list(history or [])
        # 编号来源：与 agent 路径共用同一套机制（模型只写 [n]，代码负责渲染链接）
        registry: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label, url, _body in getattr(bundle, "segments", []) or []:
            if label in seen or not url:
                continue
            seen.add(label)
            registry.append((label, url))
            if len(registry) >= 8:
                break
        from ..agent.citations import prompt_block as _cite_block

        user = (
            prompts.build_user_prompt(question, [bundle.text], history)
            + _cite_block(registry)
            + (f"\n\n【对话上下文】\n{conv_block}" if conv_block else "")
            + "\n\n" + self.ANSWER_SCHEMA
            + "\n\n" + self.SHAPES.get(getattr(level, "shape", "bullets"), self.SHAPES["bullets"])
        )
        try:
            reply = self.answer_llm.chat(
                [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": user}],
                reasoning_effort="low",
            )
            raw = (reply.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.error("structured_answer_failed", error=str(exc)[:160])
            return None

        import re as _re

        def _clean(text: str) -> str:
            text = _re.sub(r"^\s*\[\d+\]\s*", "", text)          # 行首引用标记
            text = _re.sub(r"\s*\[\d+\]\s*$", "", text)          # 行尾引用标记
            return text.strip()

        data = _parse_json(raw)
        if not data:
            log.warning("structured_parse_failed", preview=raw[:120])
            return None

        answer_text = _clean(str(data.get("conclusion") or data.get("answer") or ""))
        analysis_text = _clean(str(data.get("analysis") or ""))
        background_text = _clean(str(data.get("background") or ""))
        caveats = [str(c).strip()[:120] for c in (data.get("caveats") or []) if str(c).strip()][:3]
        glossary = [(str(g.get("term", ""))[:30], str(g.get("plain", ""))[:80])
                    for g in (data.get("glossary") or []) if isinstance(g, dict) and g.get("term")]
        points = data.get("points") or []
        unknown = [str(u).strip() for u in (data.get("unknown") or []) if str(u).strip()]

        kept, labels = [], []
        label_index: dict[str, int] = {}
        for point in points[:4]:
            text = _clean(str(point.get("text") or ""))
            evidence = str(point.get("evidence") or "").strip()
            if not text or (len(text) < 8 and not any(ch.isdigit() for ch in text)):
                continue
            located = _locate_quote(evidence, bundle) if evidence else None
            if evidence and not located:
                log.info("quote_not_found", point=text[:40], evidence=evidence[:60])
                continue
            label, url = located if located else ("", "")
            if label and label not in label_index:
                labels.append((label, url))
                label_index[label] = len(labels)
            kept.append((text, label_index.get(label, 0)))

        # 逐句校验：不被证据支持的要点标注「待核实」，不整条丢弃
        verified = self._verify_points(kept, bundle)
        verified_set = set(verified)
        kept = [(t if (t, n) in verified_set else f"{t}（待核实）", n) for t, n in kept]

        if not kept and not answer_text:
            return None

        def _link(number: int) -> str:
            if not number or number > len(labels):
                return ""
            _, url = labels[number - 1]
            return f"（[来源{number}]({url})）" if url else f"（来源{number}）"

        lines = [answer_text] if answer_text else []
        if background_text:
            bg = background_text.strip()
            lines.append(bg if bg.startswith("背景") else "背景：" + bg)
        if analysis_text:
            lines.append(analysis_text)
        used_chars = len(answer_text)
        for text, number in ([] if analysis_text else kept):
            if used_chars > 220:
                break
            line = f"- {text}{_link(number)}"
            lines.append(line)
            used_chars += len(line)
        if caveats:
            lines.append("注意：\n" + "\n".join(f"- {c}" for c in caveats))
        if unknown:
            lines.append(f"不确定：{'；'.join(unknown[:2])}")
        if glossary:
            lines.append("术语：\n" + "\n".join(f"- {t}：{p}" for t, p in glossary))

        if not labels:
            joined = "\n".join(lines)
            extracted = self._extract_sources_from_text(joined, bundle)
            pairs = []
            for item in extracted:
                match = re.match(r"^\[(.+?)\]\((.+?)\)$", item)
                pairs.append((match.group(1), match.group(2)) if match else (item, ""))
            labels = pairs

        if labels:
            src_lines = []
            for i, (label, url) in enumerate(labels, 1):
                src_lines.append(f"{i}. [{label}]({url})" if url else f"{i}. {label}")
            lines.append("\n来源：\n" + "\n".join(src_lines))

        text = "\n".join(lines).strip()
        from .eraser import clean as _erase

        text = _erase(text)
        text = self._trim_body(text)
        log.info("structured_answer", points=len(kept), dropped=len(points) - len(kept),
                 labels=len(labels), level=getattr(level, "name", "?"), chars=len(text))
        return text, labels[:3]

    # ---------- 内部 ----------
    def _build_blocks(self, hits: list[Hit]) -> list[str]:
        blocks: list[str] = []
        used = 0
        for index, hit in enumerate(hits, 1):
            body = hit.chunk.text.strip()
            if used + len(body) > self.settings.max_context_chars:
                body = body[: max(0, self.settings.max_context_chars - used)]
            if not body:
                break
            blocks.append(f"[{index}] 来自《{hit.chunk.citation}》\n{body}")
            used += len(body)
            if used >= self.settings.max_context_chars:
                break
        return blocks

    @staticmethod
    def _fallback_from_hits(hits: list[Hit]) -> str:
        top = hits[0].chunk
        snippet = top.text.strip().replace("\n", " ")[:300]
        return f"模型暂时没响应，先给你笔记里的原话：{snippet}"

    BOILERPLATE = ("这是根据他的笔记整理的", "根据文档作者的笔记整理", "以上内容取自下列笔记片段")

    SAFETY_MAX = 30_000  # 只防异常输出，不是产品限制

    def _trim_body(self, text: str, limit: int | None = None) -> str:
        limit = min(limit or self.SAFETY_MAX, self.SAFETY_MAX)
        """只裁正文部分，来源行保留完整。"""
        if len(text) <= limit:
            return text
        head, sep, tail = text.partition("\n来源：")
        if not sep:
            return text[:limit].rstrip() + "…"
        budget = limit - len(tail) - len(sep) - 1
        cut = head[: max(80, budget)]
        for mark in ("。", "；", "！", "\n"):
            idx = cut.rfind(mark)
            if idx > 60:
                cut = cut[: idx + 1]
                break
        return cut.rstrip() + "…（已截断）" + sep + tail

    def _trim(self, text: str, limit: int | None = None) -> str:
        for phrase in self.BOILERPLATE:
            text = text.replace(phrase, "").strip("；; ，,。\n")
        limit = limit or min(self.settings.max_reply_chars, 260)
        if len(text) <= limit:
            return text
        cut = text[:limit]
        for mark in ("。", "；", "\n", "!"):
            idx = cut.rfind(mark)
            if idx > limit * 0.5:
                return cut[: idx + 1].strip()
        return cut.rstrip() + "…"

    def _finish(
        self,
        answer: Answer,
        started: float,
        chat_id: str,
        question: str,
        hits: list[Hit] | None = None,
    ) -> Answer:
        answer.latency_ms = int((time.perf_counter() - started) * 1000)
        # 后置归因：有来源但正文没有内联引用时，由代码补上（不依赖模型自觉）
        try:
            if answer.sources and "[来源" not in (answer.text or ""):
                from .attribution import attach as _attach

                body, src = _attach(answer.text or "", answer.sources)
                if "[来源" in body:
                    answer.text = body
                    answer.sources = src
        except Exception:  # noqa: BLE001
            pass
        try:
            head = (answer.text or "").strip().splitlines()[0][:120]
            turn_no = _record_turn(self.store, chat_id, question, head)
            if turn_no % 6 == 0 and getattr(self.settings, "facts_enabled", True):
                from ..conversation.facts import extract as _extract_facts

                _extract_facts(self.store, self.llm, chat_id,
                               f"用户：{question[:300]}\n助手：{answer.text[:600]}")
        except Exception:  # noqa: BLE001
            pass
        except Exception:  # noqa: BLE001
            pass
        # 流水线路径也生成一份过程记录，保证卡片能展示「怎么查的」
        if not answer.trace:
            answer.trace = [
                {"tool": "route", "args": {"route": answer.route or "pipeline"},
                 "ms": 0, "chars": 0},
                {"tool": "retrieve", "args": {"hits": len(hits or [])},
                 "ms": answer.retrieval_ms, "chars": 0},
                {"tool": "synthesize", "args": {"steps": answer.steps},
                 "ms": answer.llm_ms or max(0, answer.latency_ms - answer.retrieval_ms), "chars": len(answer.text)},
            ]
        self.store.log_qa(
            chat_id=chat_id,
            question=question,
            answer=answer.text,
            sources=answer.sources,
            score=answer.score,
            latency_ms=answer.latency_ms,
            message_id="",
            retrieval_ms=answer.retrieval_ms,
            llm_ms=answer.llm_ms,
        )
        log.info(
            "answered",
            grounded=answer.grounded,
            score=round(answer.score, 3),
            latency_ms=answer.latency_ms,
            retrieval_ms=answer.retrieval_ms,
            llm_ms=answer.llm_ms,
            steps=answer.steps,
            chars=len(answer.text),
        )
        return answer


def _is_enumeration(question: str) -> bool:
    return any(h in question for h in ("哪几步", "几步", "什么步骤", "流程", "哪些环节", "清单"))


def _parse_json(text: str) -> dict | None:
    import json as _json
    import re as _re

    cleaned = _re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=_re.M).strip()
    try:
        data = _json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except _json.JSONDecodeError:
        match = _re.search(r"\{.*\}", cleaned, _re.S)
        if not match:
            return None
        try:
            data = _json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except _json.JSONDecodeError:
            return None


def _norm(text: str) -> str:
    return "".join(text.split())


def _locate_quote(quote: str, bundle):
    """摘句必须逐字出现在资料里，返回 (标签, url)。"""
    target = _norm(quote)
    if len(target) < 6:
        return None
    for segment in bundle.segments:
        label, url, body = segment[0], segment[1], segment[2]
        if target in _norm(body):
            return label, url
    return None
