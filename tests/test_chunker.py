from feishu_bot.knowledge.chunker import split_markdown


MD = """# 项目介绍

## 2. FDB
### 2.3 adapter
v2 用 JS adapter 接实时 API，不用改推理代码，模型和考官都通过 adapter 接入评测框架。

```bash
./single_conversation.sh --adapter-a a.js --adapter-b b.js
```

## 3. CPMo
把外部厂商双工 API 拉进同一套评测，做横向对比。
"""


def test_heading_path_and_citation():
    chunks = split_markdown(MD, doc_token="t", doc_title="项目介绍", doc_url="u")
    paths = [c.heading_path for c in chunks]
    assert any("2. FDB" in p and "2.3 adapter" in p for p in paths)
    # citation 不应重复文档名
    assert all(not c.citation.startswith("项目介绍 · 项目介绍") for c in chunks)
    assert all("项目介绍" in c.citation for c in chunks)


def test_code_block_kept_intact():
    chunks = split_markdown(MD, doc_token="t", doc_title="项目介绍", doc_url="u")
    joined = "\n".join(c.text for c in chunks)
    assert "./single_conversation.sh --adapter-a a.js" in joined


def test_long_section_split():
    body = "\n\n".join("这是一段用于测试切分的正文内容。" * 5 for _ in range(10))
    md = f"## 长小节\n\n{body}\n"
    chunks = split_markdown(md, doc_token="t", doc_title="T", doc_url="u", max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)


def test_short_sections_skipped():
    md = "## A\n\n短\n\n## B\n\n另一个很短的小节\n"
    chunks = split_markdown(md, doc_token="t", doc_title="T", doc_url="u", min_chars=12)
    assert all(len(c.text) >= 12 for c in chunks)
