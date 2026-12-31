"""Unit tests for gateway.runtime_footer — the opt-in runtime-metadata footer
appended to final gateway replies."""

from __future__ import annotations


import pytest

from gateway.runtime_footer import (
    _model_short,
    build_footer_line,
    format_runtime_footer,
    resolve_footer_config,
)


# ---------------------------------------------------------------------------
# _model_short
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "model,expected",
    [
        ("openai/gpt-5.4", "gpt-5.4"),
        ("gpt-5.4", "gpt-5.4"),
        ("", ""),
        (None, ""),
    ],
)
def test_model_short_drops_vendor_prefix(model, expected):
    assert _model_short(model) == expected


# ---------------------------------------------------------------------------
# format_runtime_footer
# ---------------------------------------------------------------------------

def test_format_footer_all_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path / "projects" / "hermes"))
    (tmp_path / "projects" / "hermes").mkdir(parents=True)
    out = format_runtime_footer(
        model="openrouter/openai/gpt-5.4",
        context_tokens=68000,
        context_length=100000,
        cwd=None,  # falls back to TERMINAL_CWD env var
        fields=("model", "context_pct", "cwd"),
    )
    assert out == "gpt-5.4 · 68% · ~/projects/hermes"


def test_format_footer_skips_missing_context_length():
    out = format_runtime_footer(
        model="openai/gpt-5.4",
        context_tokens=500,
        context_length=None,
        cwd="/tmp/wd",
        fields=("model", "context_pct", "cwd"),
    )
    # context_pct dropped silently; no "?%" artifact
    assert "%" not in out
    assert "gpt-5.4" in out
    assert "/tmp/wd" in out


# ---------------------------------------------------------------------------
# resolve_footer_config
# ---------------------------------------------------------------------------


def test_resolve_platform_can_add_fields_only():
    user = {
        "display": {
            "runtime_footer": {"enabled": True},
            "platforms": {
                "discord": {"runtime_footer": {"fields": ["context_pct"]}},
            },
        },
    }
    tg = resolve_footer_config(user, "telegram")
    assert tg["enabled"] is True
    assert tg["fields"] == ["model", "context_pct", "cwd"]
    dc = resolve_footer_config(user, "discord")
    assert dc["enabled"] is True
    assert dc["fields"] == ["context_pct"]


# ---------------------------------------------------------------------------
# build_footer_line — top-level entry point used by gateway/run.py
# ---------------------------------------------------------------------------


def test_build_footer_per_platform_off_suppresses():
    user = {
        "display": {
            "runtime_footer": {"enabled": True},
            "platforms": {"slack": {"runtime_footer": {"enabled": False}}},
        },
    }
    out = build_footer_line(
        user_config=user,
        platform_key="slack",
        model="openai/gpt-5.4",
        context_tokens=10, context_length=100,
        cwd="/tmp",
    )
    assert out == ""


# ---------------------------------------------------------------------------
# latency — opt-in wall-clock turn duration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0.999, "<1s"),
        (1.0, "1s"),
        (22.4, "22s"),
        (59.6, "1m00s"),
        (125.0, "2m05s"),
        (3600.0, "60m00s"),
    ],
)
def test_format_latency(seconds, expected):
    from gateway.runtime_footer import _format_latency

    assert _format_latency(seconds) == expected


def test_format_footer_latency_skipped_when_unmeasured():
    """A call site that doesn't measure timing leaves the field out entirely."""
    out = format_runtime_footer(
        model="m",
        context_tokens=0,
        context_length=None,
        cwd="",
        turn_seconds=None,
        fields=("latency",),
    )
    assert out == ""


def test_format_footer_latency_skipped_when_negative():
    """A nonsensical (negative) duration is dropped rather than rendered."""
    out = format_runtime_footer(
        model="m",
        context_tokens=0,
        context_length=None,
        cwd="",
        turn_seconds=-1.0,
        fields=("latency",),
    )
    assert out == ""


def test_format_footer_latency_zero_renders_sub_second():
    """Zero is a real measurement (a very fast turn), not missing data."""
    out = format_runtime_footer(
        model="m",
        context_tokens=0,
        context_length=None,
        cwd="",
        turn_seconds=0.0,
        fields=("latency",),
    )
    assert out == "<1s"


def test_build_footer_line_threads_turn_seconds(monkeypatch):
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    out = build_footer_line(
        user_config={
            "display": {
                "runtime_footer": {
                    "enabled": True,
                    "fields": ["model", "latency"],
                }
            }
        },
        platform_key="discord",
        model="gpt-5.4",
        context_tokens=0,
        context_length=None,
        cwd="",
        turn_seconds=22.0,
    )
    assert out == "gpt-5.4 · 22s"


# ---------------------------------------------------------------------------
# Byte-stability: `latency` is opt-in, so the DEFAULT footer is unchanged.
#
# Upstream doctrine: a system prompt / rendered surface must be byte-stable for
# the life of a conversation.  Adding a field to _DEFAULT_FIELDS would silently
# change the footer text of every user who already enabled it.  The test below
# checks default-config output is unaffected by turn timing.
# ---------------------------------------------------------------------------


def test_default_build_footer_line_ignores_turn_seconds(monkeypatch):
    """build_footer_line with default fields is unaffected by turn_seconds."""
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    common = dict(
        user_config={"display": {"runtime_footer": {"enabled": True}}},
        platform_key="discord",
        model="openai/gpt-5.4",
        context_tokens=50_247,
        context_length=1_000_000,
        cwd="/var/data",
    )
    baseline = build_footer_line(**common)
    with_timing = build_footer_line(**common, turn_seconds=125.0)
    assert baseline == "gpt-5.4 · 5% · /var/data"
    assert with_timing == baseline


def test_format_footer_served_model_is_opt_in_and_skips_same_model():
    """#54864: `served_model` renders `alias → served` only when listed AND the served model
    differs from the requested one; the default field set never shows it."""
    # Default fields: served model is invisible.
    assert "→" not in format_runtime_footer(
        model="hermes-router", context_tokens=0, context_length=None, cwd="/x",
        served_model="gpt-4o-2024-11-20")
    line = format_runtime_footer(
        model="hermes-router", context_tokens=0, context_length=None, cwd="/x",
        served_model="gpt-4o-2024-11-20", fields=["served_model"])
    assert line == "hermes-router → gpt-4o-2024-11-20"
    # Hermes fallback route: requested primary → active model.
    line = format_runtime_footer(
        model="qwen/qwen3.8-max", context_tokens=0, context_length=None, cwd="/x",
        requested_model="gpt-5.6-sol", served_model="qwen/qwen3.8-max", fields=["served_model"])
    assert line == "gpt-5.6-sol → qwen/qwen3.8-max"
    # Served == requested (no header, no fallback): field skipped, nothing empty rendered.
    assert format_runtime_footer(
        model="gpt-5.4", context_tokens=0, context_length=None, cwd="/x",
        served_model=None, fields=["served_model"]) == ""


@pytest.mark.parametrize("streamed", [False, True])
def test_a_local_reply_shows_the_footer_its_stored_row_keeps(tmp_path, monkeypatch, streamed):
    """Desktop redraws a chat from its stored rows: the live footer is the one the reply's row holds,
    whether or not the reply streamed, and it never becomes part of the stored text."""
    import asyncio
    import json

    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from gateway.session_results import execution_result
    from gateway.session_settlement_recovery import completion_payload
    from persistence_assembly import close_stores_under
    from tests.fixtures.storage_read import transcript_rows

    source = SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u")

    async def check():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        sid = store.get_or_create_session(source).session_id
        store.append_to_transcript(sid, {"role": "user", "content": "q"})
        store.append_to_transcript(sid, {"role": "assistant", "content": "answer"})
        db = store._persistence_for_session_id(sid)
        row_id = transcript_rows(db, sid)[-1]["id"]
        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        monkeypatch.setattr(runner, "_hmwa_runtime_footer_line", lambda *_a: "m · 5%", raising=False)
        result = {"final_response": "answer", "completed": True, "already_sent": streamed,
                  "persisted_turn": {"final_assistant_row_id": row_id}}
        captured = {"result": {**result, "local_viewer": True}}
        token = execution_result.set(captured)
        try:
            _line, reply = await runner._hmwa_footered_reply(result, source, sid, "answer", 1.0, False)
        finally:
            execution_result.reset(token)
        row = transcript_rows(db, sid)[-1]
        close_stores_under(db.scope.profile_dir)
        return row, completion_payload({"admission_id": "a", "request_id": "r"}, {"outcome": "completed"},
                                       None if streamed else str(reply), captured)

    row, complete = asyncio.run(check())
    metadata = row["display_metadata"]
    metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
    assert row["content"] == "answer" and metadata["runtime_footer"] == "m · 5%"
    assert complete["runtime_footer"] == "m · 5%"
    assert complete["text"] == "answer\n\nm · 5%"  # an app that predates the field reads it here


# ---------------------------------------------------------------------------
# provider — the provider that served the turn (opt-in)
# ---------------------------------------------------------------------------

def test_provider_field_is_optin_and_skipped_when_missing():
    assert format_runtime_footer(
        model="gpt-5.4", context_tokens=0, context_length=None, cwd="/x",
        provider="openrouter") == "gpt-5.4 · /x"
    assert format_runtime_footer(
        model="openrouter/gpt-5.4", context_tokens=68, context_length=100,
        provider="openrouter", fields=("provider", "model", "context_pct")) == "openrouter · gpt-5.4 · 68%"
    # No provider on the result (or a blank one): the field is skipped, no empty slot.
    assert format_runtime_footer(
        model="gpt-5.4", context_tokens=0, context_length=None,
        provider="  ", fields=("provider", "model")) == "gpt-5.4"


def test_provider_label_maps_the_id_to_a_display_label():
    user = {"display": {"runtime_footer": {
        "enabled": True, "fields": ["provider", "model"],
        "provider_labels": {"opencode-go": "OpenCode Go"},
    }}}
    out = build_footer_line(
        user_config=user, platform_key=None, model="deepseek-v4.1-flash",
        context_tokens=0, context_length=None, provider="opencode-go")
    assert out == "OpenCode Go · deepseek-v4.1-flash"


def test_provider_keeps_the_named_custom_entry_instead_of_generic_custom():
    """agent.provider collapses every named custom provider to ``custom``; the configured
    ``custom:<name>`` entry id is what the footer must show."""
    user = {
        "display": {"runtime_footer": {
            "enabled": True, "fields": ["provider", "model"],
            "provider_labels": {"custom:deepseek": "DeepSeek API"},
        }},
        "custom_providers": [{
            "name": "deepseek", "base_url": "https://api.deepseek.com/v1",
            "models": {"deepseek-chat": {}},
        }],
    }
    out = build_footer_line(
        user_config=user, platform_key=None, model="deepseek-chat",
        context_tokens=0, context_length=None, provider="custom",
        requested_provider="custom:deepseek", base_url="https://api.deepseek.com/v1")
    assert out == "DeepSeek API · deepseek-chat"
    # Without a label map the configured identity is still shown, not the bare adapter.
    user["display"]["runtime_footer"].pop("provider_labels")
    out = build_footer_line(
        user_config=user, platform_key=None, model="deepseek-chat",
        context_tokens=0, context_length=None, provider="custom",
        requested_provider="custom:deepseek", base_url="https://api.deepseek.com/v1")
    assert out == "custom:deepseek · deepseek-chat"


def test_provider_label_of_a_fallback_is_the_provider_that_served():
    user = {"display": {"runtime_footer": {"enabled": True, "fields": ["provider"]}}}
    out = build_footer_line(
        user_config=user, platform_key=None, model="qwen3.8-max", context_tokens=0,
        context_length=None, provider="openrouter", requested_provider="openrouter")
    assert out == "openrouter"


def test_resolve_footer_config_merges_provider_labels_per_platform():
    user = {
        "display": {
            "runtime_footer": {"enabled": True, "provider_labels": {"custom:deepseek": "DeepSeek API"}},
            "platforms": {"telegram": {"runtime_footer": {
                "provider_labels": {"custom:deepseek": "DeepSeek (TG)"}}}}},
    }
    assert resolve_footer_config(user, "telegram")["provider_labels"] == {"custom:deepseek": "DeepSeek (TG)"}
    assert resolve_footer_config(user, "slack")["provider_labels"] == {"custom:deepseek": "DeepSeek API"}
