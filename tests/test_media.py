from pathlib import Path

from feishu_bot.media import files, images


def test_csv_parse(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text("name,score\n张三,90\n李四,85\n", encoding="utf-8")
    text = files.parse(p)
    assert "张三" in text and "90" in text


def test_txt_parse_and_truncate(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("x" * 10000, encoding="utf-8")
    text = files.parse(p)
    assert "已截断" in text
    assert len(text) < 7000


def test_unsupported_suffix(tmp_path: Path):
    p = tmp_path / "a.xyz"
    p.write_text("data", encoding="utf-8")
    assert "暂不支持" in files.parse(p)


def test_data_uri_for_png(tmp_path: Path):
    p = tmp_path / "x.png"
    p.write_bytes(bytes.fromhex("89504e470d0a1a0a"))  # PNG 头
    uri = images.to_data_uri(p)
    assert uri.startswith("data:image/png;base64,")


def test_oversize_image_rejected(tmp_path: Path, monkeypatch):
    p = tmp_path / "big.png"
    p.write_bytes(b"\x89PNG" + b"0" * 1024)
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 100)
    try:
        images.to_data_uri(p)
    except ValueError as exc:
        assert "超过" in str(exc)
    else:
        raise AssertionError("应当拒绝超大图片")
