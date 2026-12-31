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
# context_usage / session_tokens — opt-in token counters
# ---------------------------------------------------------------------------

def test_format_footer_context_usage_tokens_and_percent():
    out = format_runtime_footer(
        model="m", context_tokens=18_900, context_length=200_000, cwd="",
        fields=("context_usage",),
    )
    assert out == "18.9K (9%)"


def test_format_footer_context_usage_skips_missing_window():
    assert format_runtime_footer(
        model="m", context_tokens=18_900, context_length=None, cwd="",
        fields=("context_usage",),
    ) == ""


def test_format_session_token_usage_canonical_buckets():
    from gateway.runtime_footer import format_session_token_usage

    usage = {
        "input_tokens": 290_000,
        "cache_read_tokens": 2_600_000,
        "cache_write_tokens": 0,
        "output_tokens": 9_800,
        "api_calls": 27,
        "total_tokens": 2_900_000,
    }
    rendered = format_session_token_usage(usage)
    assert rendered == "📊 27 req · In: 2.9M (cache: 2.6M) · Out: 9.8K · Total: 2.9M"
    assert "Sesión" not in rendered


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}])
def test_format_session_token_usage_skips_empty(usage):
    from gateway.runtime_footer import format_session_token_usage

    assert format_session_token_usage(usage) == ""


def test_default_footer_never_renders_token_counters():
    """The new fields are opt-in: an unset fields list renders exactly the default set."""
    out = format_runtime_footer(
        model="m", context_tokens=100, context_length=1000, cwd="/x",
        session_usage={"input_tokens": 10, "output_tokens": 5, "api_calls": 1},
    )
    assert out == "m · 10% · /x"


def test_build_footer_line_threads_session_usage_when_selected():
    out = build_footer_line(
        user_config={"display": {"runtime_footer": {"enabled": True, "fields": ["model", "session_tokens"]}}},
        platform_key="telegram", model="gpt-5.4", context_tokens=0, context_length=None, cwd="/x",
        session_usage={"input_tokens": 1500, "output_tokens": 40, "api_calls": 3, "total_tokens": 1540},
    )
    assert out == "gpt-5.4 · 📊 3 req · In: 1.5K · Out: 40 · Total: 1.5K"


def test_footer_field_enabled_resolves_platform_override():
    from gateway.runtime_footer import footer_field_enabled

    user = {"display": {
        "runtime_footer": {"enabled": False},
        "platforms": {"telegram": {"runtime_footer": {"enabled": True, "fields": ["model", "session_tokens"]}}},
    }}
    assert footer_field_enabled(user, "telegram", "session_tokens") is True
    assert footer_field_enabled(user, "discord", "session_tokens") is False
    assert footer_field_enabled({"display": {"runtime_footer": {"enabled": True}}}, "discord",
                                "session_tokens") is False  # opt-in field not selected
