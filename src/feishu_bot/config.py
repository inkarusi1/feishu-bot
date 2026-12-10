"""配置：环境变量优先，.env 兜底，启动即校验。"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FEISHU_BOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- 飞书应用 ----------
    app_id: str = ""
    app_secret: str = ""
    transport: str = "auto"  # auto | sdk | cli
    lark_cli: str = "lark-cli"
    # 凭证工具名与配置目录由环境变量注入（仓库里保持通用占位，真实值放本机 .env）
    sso_login: str = "sso-login"
    sso_config_dir: str = "sso-login"
    lark_profile: str = "safari"
    event_key: str = "im.message.receive_v1"

    # ---------- 机器人行为 ----------
    bot_name: str = "文档作者的文档替身"
    admin_open_ids: list[str] = Field(default_factory=list)
    reply_in_group_only_when_mentioned: bool = True
    group_allowed_chat_ids: list[str] = Field(default_factory=list)
    rate_limit_per_minute: int = 10
    max_reply_chars: int = 1200

    # ---------- 检索增强（SiliconFlow） ----------
    embed_base: str = "https://api.siliconflow.cn/v1"
    embed_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_backend: str = "local"  # local=fastembed 本地推理；remote=SiliconFlow
    embed_model_local: str = "BAAI/bge-small-zh-v1.5"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    hybrid: bool = True
    rerank_top_n: int = 4
    contextual_chunks: bool = True
    resolve_resources: bool = True
    coverage_answer: bool = False  # 按大节覆盖式作答（评测显示整体拉低，默认关）
    nli_drop: bool = False  # NLI verdict 只记日志不丢要点（实测丢弃会拉低完整性）
    multi_query: bool = False  # 评测显示多查询会扩大召回但也带入噪声，默认关
    context_compress_floor: float = 0.0  # 0=关闭（实测 0.3 会砍掉相关内容）
    long_context_reorder: bool = False  # 默认关，等评测确认
    chunk_overlap: int = 100

    # ---------- 知识库 ----------
    index_folders: list[str] = Field(default_factory=list)
    index_doc_tokens: list[str] = Field(default_factory=list)
    agent_enabled: bool = True
    agent_runtime: bool = True
    plan_execute: bool = True  # 规划→执行→作答，替代自由工具循环  # 用 openai-agents 跑多跳
    agent_max_steps: int = 4
    agent_deep_max_steps: int = 8
    agent_timeout: int = 18

    top_k: int = 6
    per_doc_limit: int = 3
    min_coverage: float = 0.7
    min_score: float = 2.0
    max_context_chars: int = 4000
    chunk_max_chars: int = 900

    # ---------- LLM ----------
    llm_backend: str = "auto"  # auto | openai | anthropic | cli
    llm_protocol: str = "openai"  # openai（OpenAI 兼容网关）| anthropic
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "deepseek-v4.1-flash-mb"
    llm_answer_model: str = ""  # 留空=与 llm_model 相同（只用 deepseek-v4.1-flash-mb）
    embed_timeout: float = 25.0
    rerank_timeout: float = 20.0
    llm_timeout: int = 25
    llm_max_tokens: int = 2400  # 结构化 JSON 要留足空间，避免被截断

    # ---------- 运行 ----------
    data_dir: Path = Path("data")
    log_level: str = "INFO"
    log_json: bool = False
    progress: str = "text"  # off | text | card
    progress_min_interval: float = 1.2
    answer_cache_seconds: int = 0  # 迭代期关闭，避免旧答案掩盖新逻辑
    heartbeat_seconds: int = 60
    daily_report_hour: int = 20

    @field_validator("transport")
    @classmethod
    def _check_transport(cls, value: str) -> str:
        if value not in {"auto", "sdk", "cli"}:
            raise ValueError("transport 只能是 auto / sdk / cli")
        return value

    @field_validator("llm_backend")
    @classmethod
    def _check_backend(cls, value: str) -> str:
        if value not in {"auto", "openai", "anthropic", "cli"}:
            raise ValueError("llm_backend 只能是 auto / anthropic / cli")
        return value

    @property
    def resolved_transport(self) -> str:
        if self.transport != "auto":
            return self.transport
        return "sdk" if (self.app_id and self.app_secret) else "cli"

    @property
    def resolved_llm(self) -> str:
        if self.llm_backend != "auto":
            return self.llm_backend
        if self.llm_api_key and self.llm_base_url:
            return "openai" if self.llm_protocol == "openai" else "anthropic"
        return "cli"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "bot.sqlite3"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "docs"

    @property
    def heartbeat_path(self) -> Path:
        return self.data_dir / "heartbeat.json"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def is_admin(self, open_id: str) -> bool:
        return open_id in self.admin_open_ids
