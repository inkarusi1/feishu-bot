"""内部消息模型：把飞书事件/SDK 结构收敛成统一对象，屏蔽两套传输差异。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Message:
    message_id: str
    chat_id: str
    chat_type: str            # p2p | group
    sender_id: str
    sender_type: str          # user | app
    text: str
    mentions_bot: bool = False
    thread_id: str = ""
    message_type: str = "text"
    file_key: str = ""
    file_name: str = ""
    parent_id: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def is_p2p(self) -> bool:
        return self.chat_type == "p2p"
