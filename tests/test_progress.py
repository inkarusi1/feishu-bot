from feishu_bot.bot.progress import ProgressReporter


class FakeSender:
    def __init__(self):
        self.sent = []
        self.patched = []
        self.message_id = "om_card_1"

    def send_card(self, chat_id, card_json, *, idempotency_key=""):
        self.sent.append((chat_id, card_json))
        return self.message_id

    def patch_card(self, message_id, card_json):
        self.patched.append((message_id, card_json))


def test_start_sends_progress_card():
    sender = FakeSender()
    reporter = ProgressReporter(sender, "c1")
    reporter.start(idempotency_key="om_user_msg")
    assert sender.sent and "检索" in sender.sent[0][1]
    assert reporter.message_id == "om_card_1"


def test_update_throttled_then_force():
    sender = FakeSender()
    reporter = ProgressReporter(sender, "c1", min_interval=999)
    reporter.start()
    reporter.update("阶段一")             # 被节流
    reporter.update("阶段二", force=True)  # 强制
    assert len(sender.patched) == 1
    assert "阶段二" in sender.patched[0][1]


def test_finish_patches_answer_with_sources():
    sender = FakeSender()
    reporter = ProgressReporter(sender, "c1")
    reporter.start()
    assert reporter.finish("答案正文", ["项目介绍 · 2.3 adapter"], True) is True
    assert "答案正文" in sender.patched[-1][1]
    assert "项目介绍" in sender.patched[-1][1]


def test_disabled_reporter_is_noop():
    sender = FakeSender()
    reporter = ProgressReporter(sender, "c1", enabled=False)
    reporter.start()
    reporter.update("x", force=True)
    assert reporter.finish("a", [], True) is False
    assert not sender.sent and not sender.patched
