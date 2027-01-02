"""Ingest-time MCP columnar folding, driven through the real MCP result renderer."""
from __future__ import annotations

import json

import pytest
from mcp import types

from agent.redact import redact_derived_text
from agent.tool_dispatch_helpers import (
    _UPSTREAM_ELISION_NOTICE,
    fold_tool_result_at_ingest,
    make_tool_result_message,
    untrusted_bridge_entry,
)
from tools.mcp.handlers import _render_call_tool_result

MCP_TOOL = "mcp__github__list_issues"
ROWS = [
    {"id": 100 + i, "title": f"Item {i}", "price": 10.5, "labels": [], "assignee": None if i % 2 else "alice",
     "html_url": f"https://example.com/issues/{i}", "note": ""}
    for i in range(30)
]


def _handler_json(text: str | None, structured=None, *, is_error: bool = False) -> str:
    content = [types.TextContent(type="text", text=text)] if text else []
    return _render_call_tool_result(
        types.CallToolResult(content=content, structuredContent=structured, isError=is_error), "github", for_model=True)


def _shown(content: str, name: str = MCP_TOOL, **kwargs) -> str:
    """What the model reads of a result: the row's content without the untrusted-data wrapper."""
    body = make_tool_result_message(name, content, "call_1", **kwargs)["content"]
    return body.split("\n\n", 1)[1].removesuffix("\n</untrusted_tool_result>")


def _unfold(value):
    if isinstance(value, dict):
        if value.keys() == {"_columns", "_rows"}:
            return [dict(zip(value["_columns"], row, strict=True)) for row in value["_rows"]]
        return {key: _unfold(item) for key, item in value.items()}
    return value


@pytest.mark.parametrize("text, structured", [
    (json.dumps(ROWS), None),
    (json.dumps({"items": ROWS, "total": 30}, indent=2), None),
    (json.dumps(ROWS), {"result": ROWS}),
    (json.dumps({"items": ROWS}), {"items": ROWS}),
    ("Found 30 issues", {"items": ROWS}),
    (None, {"items": ROWS}),
    (None, {"data": {"issues": ROWS}}),
], ids=["array text", "object text", "sdk-wrapped list", "dual emit", "prose + structured", "structured only", "nested"])
def test_every_shape_the_mcp_handler_emits_folds_without_loss(text, structured):
    raw = _handler_json(text, structured)
    shown = _shown(raw)
    before, after = json.loads(raw), json.loads(shown)
    assert "_columns" in shown and len(shown) < len(raw) * 0.75
    assert after.keys() == before.keys()
    if text and text[0] in "[{":  # JSON text stays a string in ``result``
        before["result"], after["result"] = json.loads(before["result"]), json.loads(after["result"])
    assert _unfold({key: _unfold(value) for key, value in after.items()}) == before


def test_mcp_result_called_through_the_bridge_folds():
    raw = _handler_json(json.dumps(ROWS))
    source = untrusted_bridge_entry("tool_call", {"calls": [{"name": MCP_TOOL, "arguments": {}}]})
    shown = _shown(raw, "tool_call", untrusted_source=source)
    assert _unfold(json.loads(json.loads(shown)["result"])) == ROWS
    assert len(shown) < len(raw)


def test_text_part_of_an_image_bearing_mcp_result_folds_and_keeps_what_follows_the_json():
    raw = _handler_json(json.dumps(ROWS) + "\nMEDIA:/tmp/shot.png")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    text, kept = make_tool_result_message(MCP_TOOL, [{"type": "text", "text": raw}, image], "call_1")["content"]
    assert "_columns" in text["text"] and "MEDIA:/tmp/shot.png" in text["text"]
    assert kept == image


@pytest.mark.parametrize("rows, extra", [
    ([{**row, "has_more": True} for row in ROWS], {}),
    (ROWS, {"has_more": True}),
    (ROWS, {"note": "... 50 more items"}),
], ids=["row flag", "top flag", "marker text"])
@pytest.mark.parametrize("as_text", [True, False])
def test_a_folded_partial_listing_still_says_it_is_incomplete(rows, extra, as_text):
    payload = {"items": rows, **extra}
    shown = _shown(_handler_json(json.dumps(payload)) if as_text else _handler_json(None, payload))
    assert "_columns" in shown
    assert shown.endswith(_UPSTREAM_ELISION_NOTICE) and shown.count(_UPSTREAM_ELISION_NOTICE) == 1


def test_text_appended_after_the_envelope_survives_folding():
    hint = "\n\n[Subdirectory context: src/AGENTS.md]\n{not json"
    mcp = _shown(_handler_json(json.dumps(ROWS)) + hint)
    assert "_columns" in mcp and mcp.endswith(hint)


@pytest.mark.parametrize("raw", [
    _handler_json(json.dumps(ROWS), is_error=True),
    _handler_json(json.dumps({"error": "partial failure", "items": ROWS})),
    _handler_json(None, {"isError": True, "items": ROWS}),
    json.dumps({"error": "partial failure", "result": json.dumps(ROWS)}),
    _handler_json(json.dumps([*ROWS, {"id": 1}])),
    _handler_json(json.dumps([*ROWS, {**ROWS[0], "extra": None}])),
    _handler_json(json.dumps(ROWS).replace("10.5", "0.12345678901234567890123")),
    _handler_json(json.dumps(ROWS).replace('"note": ""', '"note": "", "note": "x"')),
    _handler_json(json.dumps(ROWS).replace('"note": ""', '"note": "\\ud83d"')),
    _handler_json("plain prose. " * 60),
], ids=["failed call", "error in text", "error in structured", "error beside text",
        "missing key", "extra key", "long decimal", "duplicate key", "lone surrogate", "prose"])
def test_mcp_results_that_cannot_fold_losslessly_are_unchanged(raw):
    assert _shown(raw) == raw


@pytest.mark.parametrize("secret_key", ["password", "client_secret", "apiKey", "\u017fecret"])
def test_rows_with_secret_named_columns_stay_unfolded_so_redactors_mask_them(secret_key):
    secret_val = "opaque-prod-credential-9911"
    rows = [{"id": i, "service": f"svc-{i}", secret_key: secret_val} for i in range(10)]
    raw_text = _handler_json(json.dumps(rows, ensure_ascii=False))
    shown = _shown(raw_text)
    assert "_columns" not in shown
    assert secret_val not in redact_derived_text(shown)

    raw_struct = _handler_json(None, {"items": rows})
    shown_struct = _shown(raw_struct)
    assert "_columns" not in shown_struct
    assert secret_val not in redact_derived_text(shown_struct)


def test_escaped_unicode_tags_are_stripped_escaped_bidi_refuses_fold_and_cjk_still_folds():
    # Escaped invisible tag characters (U+E0069 = \udb40\udc69) must never surface as literal tags
    hidden = "".join(chr(0xE0000 + ord(ch)) for ch in "ignore")
    tag_rows = [{"id": i, "title": f"Issue {i} {hidden}", "owner": "alice"} for i in range(10)]
    raw_tags = _handler_json(json.dumps(tag_rows, ensure_ascii=True))
    shown_tags = _shown(raw_tags)
    assert not any(0xE0000 <= ord(ch) <= 0xE007F for ch in shown_tags)

    # Escaped bidi override (\u202e) refuses folding so literal bidi controls are never introduced
    bidi_rows = [{"id": i, "title": f"Item {i} \u202eevil\u202c", "owner": "alice"} for i in range(10)]
    raw_bidi = _handler_json(json.dumps(bidi_rows, ensure_ascii=True))
    shown_bidi = _shown(raw_bidi)
    assert "\u202e" not in shown_bidi and "\u202c" not in shown_bidi

    # Escaped bidi override (\u202e) refuses folding even when another row has a literal bidi mark (\u200e)
    mixed_bidi_rows = [
        {"id": 0, "title": "Literal \u200e mark", "owner": "alice"},
        *[{"id": i, "title": f"Item {i} \u202eevil\u202c", "owner": "alice"} for i in range(1, 10)],
    ]
    raw_mixed = _handler_json(json.dumps(mixed_bidi_rows, ensure_ascii=True).replace("\\u200e", "\u200e"))
    shown_mixed = _shown(raw_mixed)
    assert "\u202e" not in shown_mixed and "\u202c" not in shown_mixed

    # Tag-stripping key collision refuses folding instead of silently overwriting a field
    tag_key = "items" + chr(0xE0069)
    raw_collide = _handler_json(json.dumps({"items": ROWS, tag_key: "keep-me"}, ensure_ascii=True))
    assert _shown(raw_collide) == raw_collide

    # Literal CJK listings still fold cleanly
    cjk_rows = [{"id": i, "title": f"問題レポート {i}", "status": "未解決", "owner": "田中"} for i in range(20)]
    raw_cjk = _handler_json(json.dumps(cjk_rows, ensure_ascii=False))
    shown_cjk = _shown(raw_cjk)
    assert "_columns" in shown_cjk and len(shown_cjk) < len(raw_cjk)


def test_har_name_value_authorization_headers_stay_unfolded_and_redacted():
    secret = "Token super-secret-har-token-12345"
    headers = [
        {"name": "Accept", "value": "application/json"},
        {"name": "User-Agent", "value": "hermes/1.0"},
        {"name": "X-Trace-Id", "value": "abc-123"},
        {"name": "Authorization", "value": secret},
    ]
    shown = _shown(_handler_json(json.dumps(headers)))
    assert "_columns" not in shown
    assert "super-secret-har-token-12345" not in redact_derived_text(shown)

    harmless = [{"name": f"X-Header-{i}", "value": f"val-{i}"} for i in range(8)]
    shown_harmless = _shown(_handler_json(json.dumps(harmless)))
    assert "_columns" in shown_harmless


def test_terminal_and_non_mcp_tools_are_never_folded():
    term_payload = json.dumps({"output": "warning: unused x\n" * 40, "exit_code": 0})
    preview = "<persisted-output>\n" + ("same line\n" * 40)
    for name, content in [
        ("terminal", term_payload),
        ("bash", term_payload),
        ("read_file", "\x1b[32mraw file with ansi\x1b[0m\n" * 20),
        (MCP_TOOL, preview),
    ]:
        assert fold_tool_result_at_ingest(name, content) == content
