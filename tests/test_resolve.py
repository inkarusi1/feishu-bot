"""嵌入资源解析：表格替换、富文本拍平、缓存命中、失败降级。"""

from pathlib import Path

from feishu_bot.knowledge.resolve import ResourceResolver, _flatten, _to_markdown


class FakeCli:
    def __init__(self, rows=None, fail=False):
        self.rows = rows or []
        self.fail = fail
        self.calls = 0

    def read_sheet(self, token, sheet_id, cell_range="A1:H30"):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return self.rows


def test_flatten_rich_text():
    assert _flatten([{"text": "旧 "}, {"text": "_fix"}]) == "旧 _fix"
    assert _flatten(59) == "59"
    assert _flatten(None) == ""


def test_markdown_table():
    md = _to_markdown([["对象", "行数"], ["数据集平台 表", 59], ["旧 _fix", "57 ❌"]])
    assert "| 对象 | 行数 |" in md
    assert "| 数据集平台 表 | 59 |" in md


def test_sheet_placeholder_replaced(tmp_path: Path):
    cli = FakeCli([["对象", "行数"], ["数据集平台 表", 59]])
    resolver = ResourceResolver(cli, tmp_path)
    text, stats = resolver.resolve('前面\n<sheet sheet-id="Qk0VvA" token="WLSG"></sheet>\n后面')
    assert "| 数据集平台 表 | 59 |" in text
    assert "<sheet" not in text
    assert stats["sheets"] == 1


def test_cache_hit_avoids_second_call(tmp_path: Path):
    cli = FakeCli([["a"], ["1"]])
    resolver = ResourceResolver(cli, tmp_path)
    resolver.resolve('<sheet sheet-id="s1" token="t1"></sheet>')
    resolver.resolve('<sheet sheet-id="s1" token="t1"></sheet>')
    assert cli.calls == 1  # 第二次走缓存


def test_failure_degrades(tmp_path: Path):
    cli = FakeCli(fail=True)
    resolver = ResourceResolver(cli, tmp_path)
    text, stats = resolver.resolve('<sheet sheet-id="s" token="t"></sheet>')
    assert "表格读取失败" in text
    assert stats["sheets_failed"] == 1


def test_cite_replaced_with_title():
    resolver = ResourceResolver(FakeCli(), None)
    text, stats = resolver.resolve('<cite doc-id="abc" title="项目介绍" type="doc"></cite>')
    assert "《项目介绍》" in text and "abc" in text
    assert stats["cites"] == 1
