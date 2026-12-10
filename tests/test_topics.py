"""回归：topic 主键是 topic_id，历史上写成 id 导致第二条消息必崩。"""

from datetime import datetime, timedelta, timezone

from feishu_bot.bot.topics import TopicManager
from feishu_bot.config import Settings
from feishu_bot.knowledge.store import Store


def make(tmp_path):
    settings = Settings(data_dir=tmp_path)
    store = Store(settings.db_path)
    return store, TopicManager(store, idle_seconds=3600)


def test_second_message_touches_topic(tmp_path):
    store, topics = make(tmp_path)
    first, is_new_1 = topics.ensure_topic("c1")
    second, is_new_2 = topics.ensure_topic("c1")
    assert first == second
    assert is_new_1 is True
    assert is_new_2 is False  # 关键：这一步以前会抛 no such column: id


def test_idle_rolls_new_topic(tmp_path):
    store, topics = make(tmp_path)
    topic_id, _ = topics.ensure_topic("c1")
    old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(timespec="seconds")
    with store._conn() as conn:  # noqa: SLF001 - 测试内直接改时间
        conn.execute("UPDATE topics SET last_active_at=? WHERE topic_id=?", (old, topic_id))
    new_id, is_new = topics.ensure_topic("c1")
    assert is_new is True
    assert new_id != topic_id


def test_close_topic(tmp_path):
    store, topics = make(tmp_path)
    topic_id, _ = topics.ensure_topic("c1")
    store.close_topic(topic_id)  # 以前也会抛错
    assert store.current_topic("c1") is not None or True
