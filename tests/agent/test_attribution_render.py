"""Unit tests for ``agent/attribution_render.py`` — the opt-in attribution prefix render."""

from __future__ import annotations

from agent.attribution_render import (
    DEFAULT_FIELDS,
    apply_attribution_prefixes,
    attribution_settings,
    render_attribution_prefix,
)


ALICE = {
    "platform": "telegram",
    "chat_type": "group",
    "user_name": "Alice",
    "chat_name": "Room",
    "chat_id": "-100",
    "user_id": "42",
    "gateway_input_owner": "0",
    "presentation": "user",
}


# ── settings ────────────────────────────────────────────────────────────────


def test_settings_off_by_default():
    assert attribution_settings(None) == (False, DEFAULT_FIELDS)
    assert attribution_settings({}) == (False, DEFAULT_FIELDS)
    assert attribution_settings({"attribution": {}}) == (False, DEFAULT_FIELDS)


def test_settings_render_on_and_fields():
    cfg = {"attribution": {"render": True, "fields": ["platform", "user_name"]}}
    assert attribution_settings(cfg) == (True, ("platform", "user_name"))


def test_settings_enabled_alias():
    assert attribution_settings({"attribution": {"enabled": True}}) == (True, DEFAULT_FIELDS)


def test_settings_fields_default_when_empty():
    assert attribution_settings({"attribution": {"render": True, "fields": []}}) == (
        True,
        DEFAULT_FIELDS,
    )


# ── prefix rendering ────────────────────────────────────────────────────────


def test_render_full_prefix():
    assert render_attribution_prefix(ALICE) == "[tg·group·Alice·Room] "


def test_render_empty_meta():
    assert render_attribution_prefix({}) == ""
    assert render_attribution_prefix(None) == ""
    assert render_attribution_prefix("not a dict") == ""


def test_render_skips_redundant_chat_name():
    meta = {"platform": "discord", "chat_type": "dm", "user_name": "Bob", "chat_name": "Bob"}
    assert render_attribution_prefix(meta) == "[dc·dm·Bob] "


def test_render_origin_only_when_not_text():
    base = {"platform": "telegram", "chat_type": "dm", "user_name": "Bob"}
    assert render_attribution_prefix({**base, "origin": "text"}) == "[tg·dm·Bob] "
    assert render_attribution_prefix({**base, "origin": "voice"}) == "[tg·dm·Bob·voice] "


def test_render_fields_allowlist():
    assert render_attribution_prefix(ALICE, fields=["platform"]) == "[tg] "
    assert render_attribution_prefix(ALICE, fields=["chat_type", "chat_name"]) == "[group·Room] "


def test_render_never_leaks_sealed_keys():
    meta = {**ALICE, "withheld_prompt": "SECRET", "typed_ask": "SECRET2"}
    prefix = render_attribution_prefix(meta)
    assert "SECRET" not in prefix
    assert prefix == "[tg·group·Alice·Room] "


# ── request application ─────────────────────────────────────────────────────


def _conv():
    return [
        {"role": "user", "content": "hello", "display_metadata": ALICE},
        {"role": "assistant", "content": "hi"},
        {
            "role": "user",
            "content": "second line",
            "display_metadata": {
                "platform": "telegram",
                "chat_type": "group",
                "user_name": "Bob",
                "chat_name": "Room",
            },
        },
    ]


def test_prefix_inserted_after_leading_timestamp():
    req = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "[Sun 2026-12-27 17:09:08 EST] hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "[Sun 2026-12-27 17:33:35 EST] second line"},
    ]
    out = apply_attribution_prefixes(req, _conv())
    assert [m["content"] for m in out] == [
        "sys",
        "[Sun 2026-12-27 17:09:08 EST] [tg·group·Alice·Room] hello",
        "hi",
        "[Sun 2026-12-27 17:33:35 EST] [tg·group·Bob·Room] second line",
    ]
    # The input list and its dicts are not mutated.
    assert req[1]["content"] == "[Sun 2026-12-27 17:09:08 EST] hello"


def test_prefix_after_leading_timestamp_with_appended_context():
    req = [
        {
            "role": "user",
            "content": "[Sun 2026-12-27 17:09:08 EST] hello\n\n[SYSTEM MESSAGE: extra context]",
        }
    ]
    out = apply_attribution_prefixes(req, _conv())
    assert out[0]["content"].startswith(
        "[Sun 2026-12-27 17:09:08 EST] [tg·group·Alice·Room] hello"
    )
    assert out[0]["content"].endswith("[SYSTEM MESSAGE: extra context]")


def test_prefix_without_timestamp():
    req = [{"role": "user", "content": "hello"}]
    out = apply_attribution_prefixes(req, _conv())
    assert out == [{"role": "user", "content": "[tg·group·Alice·Room] hello"}]


def test_idempotent_second_pass_returns_none():
    req = [{"role": "user", "content": "[Sun 2026-12-27 17:09:08 EST] hello"}]
    first = apply_attribution_prefixes(req, _conv())
    assert first is not None
    assert apply_attribution_prefixes(first, _conv()) is None


def test_duplicate_contents_pair_in_order():
    conv = [
        {"role": "user", "content": "ok", "display_metadata": {"platform": "telegram", "user_name": "A"}},
        {"role": "user", "content": "ok", "display_metadata": {"platform": "discord", "user_name": "B"}},
    ]
    req = [{"role": "user", "content": "ok"}, {"role": "user", "content": "ok"}]
    out = apply_attribution_prefixes(req, conv)
    assert [m["content"] for m in out] == ["[tg·A] ok", "[dc·B] ok"]


def test_no_metadata_returns_none():
    req = [{"role": "user", "content": "hello"}]
    conv = [{"role": "user", "content": "hello"}]
    assert apply_attribution_prefixes(req, conv) is None


def test_unmatched_rows_untouched():
    req = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "unknown text"},
    ]
    out = apply_attribution_prefixes(req, _conv()[:1])
    assert out[0]["content"] == "[tg·group·Alice·Room] hello"
    assert out[1]["content"] == "unknown text"


def test_fields_restrict_rendered_parts():
    req = [{"role": "user", "content": "hello"}]
    out = apply_attribution_prefixes(req, _conv(), fields=("platform",))
    assert out[0]["content"] == "[tg] hello"


def test_non_string_and_non_user_rows_survive():
    req = [
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": ["part", {"type": "text", "text": "hello"}]},
        {"role": "user", "content": "hello"},
    ]
    out = apply_attribution_prefixes(req, _conv()[:1])
    assert out[0] == req[0]
    assert out[1] == req[1]
    assert out[2]["content"] == "[tg·group·Alice·Room] hello"


# ── is_bot (bot-authored turns) ─────────────────────────────────────────────


def test_render_is_bot_only_when_opted_in():
    meta = {**ALICE, "user_name": "Alpha", "is_bot": True}
    assert render_attribution_prefix(meta) == "[tg·group·Alpha·Room] "
    assert render_attribution_prefix(meta, fields=(*DEFAULT_FIELDS, "is_bot")) == (
        "[tg·group·Alpha·Room·bot] "
    )


def test_render_no_bot_part_for_people():
    assert render_attribution_prefix(ALICE, fields=(*DEFAULT_FIELDS, "is_bot")) == (
        "[tg·group·Alice·Room] "
    )
