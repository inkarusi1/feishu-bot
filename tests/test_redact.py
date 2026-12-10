from feishu_bot.knowledge.redact import redact


def test_known_patterns_masked():
    text = (
        "key=sk-REDACTED "
        "pat=github_pat_11A2YL2GI0YGD5YDJdM7fx_gzEQApRgSUkGvs8l4liJHXP4Pd "
        "ghp=ghp_45fqFVpPp59m7C1qWawk9QSROGLOl2A1C2MPr "
        "tvly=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"
    )
    clean, counts = redact(text)
    assert "sk-dc59" not in clean
    assert "github_pat_" not in clean
    assert "ghp_45fq" not in clean
    assert "tvly-dev" not in clean
    assert counts


def test_normal_text_untouched():
    text = "路径 /user/<user>/hou 与命令 git status 保持原样"
    clean, counts = redact(text)
    assert clean == text
    assert counts == {}
