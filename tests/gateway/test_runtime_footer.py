"""Unit tests for gateway.runtime_footer — the opt-in runtime-metadata footer
appended to final gateway replies."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import gateway.run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.runtime_footer import (
    _model_short,
    build_footer_line,
    format_runtime_footer,
    resolve_footer_config,
)
from gateway.session import SessionSource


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


# ---------------------------------------------------------------------------
# /footer slash command argument parsing (message-event field regression)
# ---------------------------------------------------------------------------

def _footer_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM, user_id="u1", chat_id="c1",
        user_name="tester", chat_type="dm",
    )


def _make_footer_runner(tmp_path: Path):
    """A runner whose _handle_footer_command has enough plumbing to run."""
    runner = object.__new__(GatewayRunner)
    runner.config = MagicMock()
    runner.config.multiplex_profiles = False
    runner._resolve_profile_home_for_source = lambda _source: tmp_path
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,expect",
    [
        ("/footer status", "📎 Runtime footer: **OFF**"),
        ("/footer on", "📎 Runtime footer: **ON**"),
    ],
)
async def test_footer_command_reads_event_text(tmp_path, monkeypatch, text, expect):
    """Regression: the handler used to read ``event.message`` (a field
    MessageEvent doesn't have), so every argument was silently swallowed and
    bare ``/footer`` toggled the global setting even for ``/footer status``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path, raising=False)
    user_config = {"display": {"runtime_footer": {"enabled": False}}}
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda *_a, **_k: user_config)
    monkeypatch.setattr(
        gateway_run, "_write_raw_config_leaf",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not write on a read-only arg")),
        raising=False,
    )
    runner = _make_footer_runner(tmp_path)
    out = await runner._handle_footer_command(
        MessageEvent(text=text, source=_footer_source()))
    assert out.startswith(expect)


def test_format_footer_served_equal_requested_renders_nothing():
    """Served == requested (no header, no fallback): field skipped, nothing rendered."""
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
