"""Safe comment annotations never replace executable arguments or shared previews."""

from copy import deepcopy

import pytest

from agent import display


@pytest.mark.parametrize("tool,key", [("terminal", "command"), ("execute_code", "code")])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_only_the_exact_first_physical_line_is_used(tool, key, newline):
    args = {key: " \t# Check branch and status #" + newline + "print('other')"}
    original = deepcopy(args)
    preview = display.prepare_tool_comment_preview(tool, args, max_len=40)
    assert preview == display.ToolPreview("Check branch and status")
    assert args == original


@pytest.mark.parametrize("code", [
    "", "# Missing closer", "# No separator#", "# #", "##", "#!/bin/sh #",
    "\n# Not first #", "echo hi\n# Not first #", "\u00a0# Not shell indentation #",
    "# " + "x" * 257 + " #", "# \u034f\ufe0f #", "# ```***<> #",
    "# unsafe\x00text #", "# unsafe\u2028text #",
    " # Check #" + " " * 250 + "echo actual",
])
def test_malformed_or_unsafe_comments_keep_native_fallback(code):
    assert display.prepare_tool_comment_preview("terminal", {"command": code}, max_len=40) is None


@pytest.mark.parametrize("tool,args", [
    ("read_file", {"path": "# Check #"}), ("browser_exec", {"code": "# Check #"}),
    ("terminal", {"command": ["# Check #"]}), ("terminal", {"code": "# Check #"}),
    ("execute_code", None),
])
def test_only_string_arguments_of_the_two_code_tools_are_eligible(tool, args):
    assert display.prepare_tool_comment_preview(tool, args, max_len=40) is None


def test_markup_mentions_html_and_all_link_shapes_become_inert_text():
    text = "# **Check** `branch` @everyone <b>safe</b> [docs](https://example.com) localhost:80 www.test.org #"
    result = display.prepare_tool_comment_preview("terminal", {"command": text}, max_len=200)
    assert result == display.ToolPreview(
        "Check branch everyone b safe b docs https example com localhost 80 www test org"
    )


@pytest.mark.parametrize("invisible", ["\u200b", "\u202e", "\u034f", "\ufe0f"])
def test_normalization_precedes_forced_redaction_and_cap(monkeypatch, invisible):
    from agent import redact
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    secret = "ghp_Ab12Cd34Ef56Gh78Ij90Kl12Mn34Op56Qr78"
    hidden = secret[:8] + invisible + secret[8:]
    result = display.prepare_tool_comment_preview("execute_code", {"code": f"# Check {hidden} #"}, max_len=40)
    assert result is not None
    assert "Ab12Cd34" not in result.text
    assert invisible not in result.text
    assert result.text.startswith("Check")


@pytest.mark.parametrize("tool,key", [("terminal", "command"), ("execute_code", "code")])
@pytest.mark.parametrize("cap,expected", [(3, "..."), (40, "Redacted")])
def test_credential_only_comment_keeps_safe_annotation(monkeypatch, tool, key, cap, expected):
    from agent import redact

    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    secret = "ghp_" + "Ab12Cd34Ef"
    args = {key: f"# {secret} #\nprint('actual code')"}
    original = deepcopy(args)
    preview = display.prepare_tool_comment_preview(tool, args, max_len=cap)
    assert preview is not None
    assert preview.text == expected
    assert preview.url is None
    assert secret not in preview.text
    assert args == original


@pytest.mark.parametrize("tool,key", [("terminal", "command"), ("execute_code", "code")])
@pytest.mark.parametrize("credential_only", [False, True])
@pytest.mark.parametrize("start,end", [
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C),
    (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F),
    (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
    (0xD800, 0xD800), (0xE000, 0xE000),
])
def test_split_credentials_leave_no_recoverable_body(monkeypatch, tool, key, credential_only, start, end):
    from agent import redact

    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    body = "Ab12Cd34Ef"
    for codepoint in range(start, end + 1):
        invisible = chr(codepoint)
        secret = "ghp_" + body[:5] + invisible + body[5:]
        label = secret if credential_only else "Check " + secret
        args = {key: f"# {label} #\nprint('actual code')"}
        original = deepcopy(args)
        preview = display.prepare_tool_comment_preview(tool, args, max_len=200)
        assert preview is not None, f"U+{codepoint:04X}"
        recovered = "".join(c for c in preview.text if c.isalnum())
        assert body not in recovered, f"U+{codepoint:04X}"
        assert preview.text == ("Redacted" if credential_only else "Check"), f"U+{codepoint:04X}"
        assert preview.url is None
        assert args == original


def test_url_credentials_are_redacted_before_link_neutralization():
    result = display.prepare_tool_comment_preview(
        "terminal", {"command": "# Check https://user:opaque-password@host/?access_token=opaque-value #"}, max_len=200
    )
    assert result is not None
    for secret in ("opaque-password", "opaque-value"):
        assert secret not in result.text
    assert ":" not in result.text and "." not in result.text and "@" not in result.text


@pytest.mark.parametrize("cap", [1, 2, 3, 4, 17, 40])
def test_cap_applies_after_sanitization(cap):
    result = display.prepare_tool_comment_preview("terminal", {"command": "# Check **branch** and status #"}, max_len=cap)
    assert len(result.text) <= cap
    assert result.url is None


def test_friendly_override_does_not_change_shared_cli_or_status_policy(monkeypatch):
    monkeypatch.setattr(display, "_friendly_tool_labels", False)
    assert display.get_tool_verb("terminal", friendly=True) == "Running"
    assert display.get_tool_verb("terminal") is None
    assert display.build_status_phrase("terminal", {"command": "# Check #\necho ok"}) is None
    monkeypatch.setattr(display, "_friendly_tool_labels", True)
    assert display.get_tool_verb("execute_code", friendly=False) is None
    assert display.get_tool_verb("execute_code") == "Running code"
