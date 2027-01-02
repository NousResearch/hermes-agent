"""Unit tests for gateway.runtime_footer — the opt-in runtime-metadata footer
appended to final gateway replies."""

from __future__ import annotations


import pytest

from gateway.run_turn import GatewayTurnMixin

from gateway.runtime_footer import (
    _model_short,
    build_footer_line,
    footer_turn_usage_delta,
    format_runtime_footer,
    record_turn_usage_delta,
    resolve_footer_config,
    snapshot_footer_turn_usage,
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
# per-turn usage fields: tokens / cost / api_calls
# ---------------------------------------------------------------------------

def _usage_fields(**overrides):
    """A fully-accounted turn: 1234 in / 567 out / 89 reasoning, 3 calls, priced $0.0123."""
    fields = dict(input_tokens=1234, output_tokens=567, reasoning_tokens=89,
                  api_calls=3, cost_usd=0.0123, cost_status="estimated")
    fields.update(overrides)
    return fields


def test_tokens_field_renders_in_out_and_reasoning():
    out = format_runtime_footer(model="zai/glm-5.4", context_tokens=0, context_length=None,
                                fields=("tokens",), **_usage_fields())
    assert out == "↑1.2k ↓567 💭89"


def test_tokens_field_hides_reasoning_when_zero():
    out = format_runtime_footer(model="zai/glm-5.4", context_tokens=0, context_length=None,
                                fields=("tokens",), **_usage_fields(reasoning_tokens=0))
    assert out == "↑1.2k ↓567"


def test_tokens_field_compact_thousands():
    out = format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("tokens",),
                                input_tokens=12345, output_tokens=1200000, reasoning_tokens=0)
    assert out == "↑12.3k ↓1.2m"


def test_tokens_field_skipped_when_turn_reported_no_usage():
    """A turn whose deltas are 0/0 (usage-less provider path) shows nothing: ``↑0 ↓0`` reads as
    broken data, and the rest of the footer must not gain a dead field."""
    out = format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("tokens",),
                                input_tokens=0, output_tokens=0, reasoning_tokens=0)
    assert out == ""


def test_tokens_field_skipped_without_snapshot():
    out = format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("tokens",))
    assert out == ""


def test_cost_field_renders_priced_turn():
    out = format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("cost",), **_usage_fields())
    assert out == "$0.0123"


@pytest.mark.parametrize("status", ["unknown", "none", "", None])
def test_cost_field_hidden_without_known_status(status):
    out = format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("cost",),
                                cost_usd=0.0123, cost_status=status)
    assert out == ""


def test_cost_field_hidden_at_zero_and_without_snapshot():
    assert format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("cost",),
                                 cost_usd=0.0, cost_status="estimated") == ""
    assert format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("cost",)) == ""


def test_api_calls_field_hidden_at_one_call_and_below():
    assert format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("api_calls",),
                                 api_calls=1) == ""
    assert format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("api_calls",)) == ""


def test_api_calls_field_renders_multi_call_turn():
    out = format_runtime_footer(model="m", context_tokens=0, context_length=None, fields=("api_calls",),
                                api_calls=7)
    assert out == "7 calls"


def test_usage_fields_join_in_field_order():
    out = format_runtime_footer(model="zai/glm-5.4", context_tokens=0, context_length=None, cwd="/tmp",
                                fields=("model", "tokens", "cost", "api_calls", "cwd"),
                                **_usage_fields())
    assert out == "glm-5.4 · ↑1.2k ↓567 💭89 · $0.0123 · 3 calls · /tmp"


def test_default_fields_unchanged_by_usage_kwargs():
    """Existing callers (and an unset ``fields``) render exactly as before the usage fields existed."""
    out = format_runtime_footer(model="openai/gpt-5.4", context_tokens=68000, context_length=100000,
                                cwd="/tmp", **_usage_fields())
    assert out == "gpt-5.4 · 68% · /tmp"


def test_build_footer_line_threads_usage_kwargs(monkeypatch, tmp_path):
    monkeypatch.setattr("gateway.runtime_footer._env_cwd", lambda: "/tmp")
    cfg = {"display": {"runtime_footer": {"enabled": True,
                                          "fields": ["model", "tokens", "cost", "api_calls"]}}}
    out = build_footer_line(user_config=cfg, platform_key="feishu_card2", model="zai/glm-5.4",
                            context_tokens=0, context_length=None, **_usage_fields())
    assert out == "glm-5.4 · ↑1.2k ↓567 💭89 · $0.0123 · 3 calls"


# ---------------------------------------------------------------------------
# snapshot_footer_turn_usage / footer_turn_usage_delta
# ---------------------------------------------------------------------------

class _FakeAgent:
    session_input_tokens = 1500
    session_output_tokens = 700
    session_reasoning_tokens = 90
    session_api_calls = 4
    session_estimated_cost_usd = 0.05
    session_cost_status = "estimated"
    session_cost_source = "models_dev"


def test_snapshot_takes_all_cumulative_counters():
    snap = snapshot_footer_turn_usage(_FakeAgent())
    assert snap == {"session_input_tokens": 1500, "session_output_tokens": 700,
                    "session_reasoning_tokens": 90, "session_api_calls": 4,
                    "session_estimated_cost_usd": 0.05}


def test_snapshot_none_without_agent():
    assert snapshot_footer_turn_usage(None) is None


def test_delta_computes_per_turn_deltas_and_end_cost_status():
    base = snapshot_footer_turn_usage(_FakeAgent())
    agent = _FakeAgent()
    agent.session_input_tokens = 2500
    agent.session_output_tokens = 1700
    agent.session_reasoning_tokens = 250
    agent.session_api_calls = 6
    agent.session_estimated_cost_usd = 0.14
    delta = footer_turn_usage_delta(agent, base)
    assert delta == {"input_tokens": 1000, "output_tokens": 1000, "reasoning_tokens": 160,
                     "api_calls": 2, "cost_usd": pytest.approx(0.09),
                     "cost_status": "estimated", "cost_source": "models_dev"}


def test_delta_clamps_negatives_to_zero():
    """A mid-turn agent swap or counter reset must not show negative deltas."""
    base = {"session_input_tokens": 5000, "session_output_tokens": 2000, "session_reasoning_tokens": 100,
            "session_api_calls": 9, "session_estimated_cost_usd": 0.5}
    agent = _FakeAgent()
    agent.session_input_tokens = 10
    agent.session_estimated_cost_usd = 0.01
    delta = footer_turn_usage_delta(agent, base)
    assert delta["input_tokens"] == 0
    assert delta["output_tokens"] == 0
    assert delta["api_calls"] == 0
    assert delta["cost_usd"] == 0.0


def test_delta_none_without_snapshot():
    assert footer_turn_usage_delta(_FakeAgent(), None) is None


def test_delta_of_zero_turn_shows_no_usage_fields():
    """A usage-less turn on a fresh agent folds nothing and renders no usage fields (zai path)."""
    agent = _FakeAgent()
    base = snapshot_footer_turn_usage(agent)
    delta = footer_turn_usage_delta(agent, base)
    delta.pop("cost_source")  # the renderer takes the six footer kwargs, not the diagnostic source
    out = format_runtime_footer(model="zai/glm-5.4", context_tokens=0, context_length=None,
                                fields=("tokens", "cost", "api_calls"), **delta)
    assert out == ""


# ---------------------------------------------------------------------------
# call points: the turn's captured execution result carries the deltas to the builder
# ---------------------------------------------------------------------------


class _FooterHarness(GatewayTurnMixin):
    """Only the footer-line decision under test; the real persistence mixin method runs."""


def test_turn_usage_reaches_the_footer_builder_from_the_captured_execution_result(monkeypatch):
    """The helper tests above stay green if production stopped using the helpers, so this pins the
    handoff between the two production call points: ``record_turn_usage_delta`` (turn end, in
    ``run_turn_runner``) folds the per-turn deltas onto the turn's captured execution result, and
    ``_hmwa_runtime_footer_line`` (``run_turn_persistence``) pops them and hands the six usage kwargs
    to ``build_footer_line`` next to the routing kwargs — and pops, so a re-build never reuses them."""
    from types import SimpleNamespace

    from gateway.config import Platform
    from gateway.session_results import execution_result

    received = []
    monkeypatch.setattr("gateway.runtime_footer.build_footer_line",
                        lambda **kwargs: received.append(kwargs) or "FOOTER-USAGE")
    monkeypatch.setattr("gateway.run._load_gateway_config", dict, raising=False)

    base = snapshot_footer_turn_usage(_FakeAgent())
    agent = _FakeAgent()
    agent.session_input_tokens = 2500
    agent.session_output_tokens = 1700
    agent.session_reasoning_tokens = 250
    agent.session_api_calls = 6
    agent.session_estimated_cost_usd = 0.14
    captured = {"local_viewer": False}
    record_turn_usage_delta(agent, captured, base)
    assert captured["_footer_turn_usage"]["input_tokens"] == 1000  # the turn runner's write

    token = execution_result.set(captured)
    try:
        line = _FooterHarness()._hmwa_runtime_footer_line(
            {"model": "zai/glm-5.4"}, SimpleNamespace(platform=Platform.LOCAL), 3.0)
    finally:
        execution_result.reset(token)

    assert line == "FOOTER-USAGE"
    kwargs = received[-1]
    # The usage fields travel with the routing fields the builder already took.
    assert kwargs["model"] == "zai/glm-5.4" and kwargs["platform_key"] and kwargs["turn_seconds"] == 3.0
    assert (kwargs["input_tokens"], kwargs["output_tokens"], kwargs["reasoning_tokens"]) == (1000, 1000, 160)
    assert kwargs["api_calls"] == 2
    assert kwargs["cost_usd"] == pytest.approx(0.09) and kwargs["cost_status"] == "estimated"
    # Popped on read: a second build of the same turn (or a stale captured dict) gets no usage.
    assert "_footer_turn_usage" not in captured
    _FooterHarness()._hmwa_runtime_footer_line({"model": "zai/glm-5.4"},
                                               SimpleNamespace(platform=Platform.LOCAL), 3.0)
    assert received[-1]["input_tokens"] is None and received[-1]["api_calls"] is None
