"""The MoA pyramid: layer 0 triage picks a turn's advisors, layer 1 stops waiting at a deadline,
layer 2 (the aggregator) acts as before.

Triage runs once per user turn and fails open to every advisor; a triaged-to-zero turn runs the
aggregator alone. The deadline only cuts the wait once at least one advisor has answered, and
abandoned advisors still reach the accounting sink.
"""

import threading
import time
from types import SimpleNamespace

import pytest


def _response(content="done"):
    message = SimpleNamespace(content=content, tool_calls=[])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=None, model="fake-model")


def _write_config(home, *, triage=True, deadline=None):
    home.mkdir()
    triage_block = """
      triage:
        provider: openrouter
        model: anthropic/claude-haiku-5.5
        timeout: 7""" if triage else ""
    deadline_line = f"\n      reference_deadline: {deadline}" if deadline is not None else ""
    (home / "config.yaml").write_text(
        f"""
moa:
  default_preset: pyramid
  presets:
    pyramid:{triage_block}{deadline_line}
      reference_models:
        - provider: openrouter
          model: z-ai/glm-5.4
          description: fast generalist
        - provider: openrouter
          model: moonshotai/kimi-k3.1-pro
          description: deep code review
      aggregator:
        provider: anthropic
        model: claude-opus-5-5
""".strip(),
        encoding="utf-8",
    )


def _install_fake_llm(monkeypatch, calls, triage_reply):
    """Route triage (system prompt says 'triage step'), advisor and aggregator calls apart."""
    def fake_call_llm(**kwargs):
        messages = kwargs.get("messages") or []
        system = messages[0].get("content", "") if messages else ""
        if kwargs["task"] == "moa_reference" and "triage step" in system:
            calls.append(("triage", kwargs["model"], kwargs.get("timeout")))
            if isinstance(triage_reply, Exception):
                raise triage_reply
            return _response(triage_reply)
        if kwargs["task"] == "moa_reference":
            calls.append(("advisor", kwargs["model"], None))
            return _response(f"advice from {kwargs['model']}")
        calls.append(("aggregator", kwargs["model"], None))
        return _response("acted")

    monkeypatch.setattr("agent.moa_loop.call_llm", fake_call_llm)
    monkeypatch.setattr("agent.moa_loop._slot_runtime", lambda slot: {"provider": slot["provider"], "model": slot["model"]})
    monkeypatch.setattr("agent.moa_loop._slot_request_headers", lambda runtime, agent=None: None)
    monkeypatch.setattr("agent.moa_loop._trim_messages_for_reference", lambda messages, *a, **k: messages)


def _tool_loop(base, iterations):
    msgs = list(base)
    yield list(msgs)
    for i in range(1, iterations):
        msgs = msgs + [
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"},
        ]
        yield list(msgs)


def _facade(monkeypatch, tmp_path, *, triage_reply, triage=True, deadline=None):
    home = tmp_path / ".hermes"
    _write_config(home, triage=triage, deadline=deadline)
    monkeypatch.setenv("HERMES_HOME", str(home))
    calls = []
    _install_fake_llm(monkeypatch, calls, triage_reply)
    from agent.moa_loop import MoAChatCompletions
    return MoAChatCompletions("pyramid"), calls


# ---------------------------------------------------------------------------
# Layer 0: triage


def test_triage_picks_the_advisors_for_the_turn(monkeypatch, tmp_path):
    facade, calls = _facade(monkeypatch, tmp_path, triage_reply='{"advisors": [2], "reason": "code review"}')
    facade.create(messages=[{"role": "user", "content": "review this diff for races"}])

    kinds = [(kind, model) for kind, model, _ in calls]
    assert kinds == [
        ("triage", "anthropic/claude-haiku-5.5"),
        ("advisor", "moonshotai/kimi-k3.1-pro"),
        ("aggregator", "claude-opus-5-5"),
    ]
    assert calls[0][2] == 7.0  # the triage block's own timeout reaches the call


def test_triage_to_zero_runs_the_aggregator_alone_for_the_whole_turn(monkeypatch, tmp_path):
    facade, calls = _facade(monkeypatch, tmp_path, triage_reply='{"advisors": [], "reason": "just thanks"}')
    for msgs in _tool_loop([{"role": "user", "content": "thanks!"}], 3):
        prepared = facade.create(messages=msgs, _moa_prepare_only=True)
        assert prepared["guidance"] is None

    # One triage for the turn, no advisors, no re-triage on tool iterations.
    assert [kind for kind, _, _ in calls] == ["triage"]


def test_triage_runs_once_per_user_turn_and_again_on_the_next(monkeypatch, tmp_path):
    facade, calls = _facade(monkeypatch, tmp_path, triage_reply='{"advisors": [1]}')
    turn_one = [{"role": "user", "content": "plan the migration"}]
    for msgs in _tool_loop(turn_one, 3):
        facade.create(messages=msgs, _moa_prepare_only=True)
    turn_two = turn_one + [{"role": "assistant", "content": "planned"}, {"role": "user", "content": "now ship it"}]
    facade.create(messages=turn_two, _moa_prepare_only=True)

    assert [kind for kind, _, _ in calls] == ["triage", "advisor", "triage", "advisor"]


@pytest.mark.parametrize("reply", [
    "I think kimi would be best",          # no JSON
    '{"advisors": [3]}',                    # out of range
    '{"advisors": "all"}',                  # wrong type
    '{"advisors": [true]}',                 # bool is not an index
    RuntimeError("triage provider down"),   # call failed
])
def test_triage_failure_fails_open_to_every_advisor(monkeypatch, tmp_path, reply):
    facade, calls = _facade(monkeypatch, tmp_path, triage_reply=reply)
    facade.create(messages=[{"role": "user", "content": "hard question"}], _moa_prepare_only=True)

    advisors = sorted(model for kind, model, _ in calls if kind == "advisor")
    assert advisors == ["moonshotai/kimi-k3.1-pro", "z-ai/glm-5.4"]


def test_without_triage_every_advisor_runs(monkeypatch, tmp_path):
    facade, calls = _facade(monkeypatch, tmp_path, triage_reply="unused", triage=False)
    facade.create(messages=[{"role": "user", "content": "hi"}], _moa_prepare_only=True)

    assert sorted(kind for kind, _, _ in calls) == ["advisor", "advisor"]


def test_triage_prompt_lists_advisor_descriptions_and_the_latest_turn():
    from agent.moa_loop import _triage_prompt
    slots = [{"provider": "openrouter", "model": "z-ai/glm-5.4", "description": "fast generalist"}]
    prompt = _triage_prompt(slots, [{"role": "user", "content": "x" * 10_000 + " LATEST"}])

    assert "1. openrouter:z-ai/glm-5.4 - fast generalist" in prompt
    assert prompt.endswith("LATEST")
    assert "[... earlier conversation omitted ...]" in prompt


def test_triage_request_carries_the_transcript_data_use_requirement():
    """Flattening tool output into the triage prompt must not drop a connector's data-use policy."""
    from agent.message_metadata import DATA_USE
    from agent.moa_loop import _reference_messages, _triage_messages
    ref_messages = _reference_messages([
        {"role": "user", "content": "summarize my inbox"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "mail", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "private mail", DATA_USE: ["zdr"]},
    ])
    slots = [{"provider": "openrouter", "model": "z-ai/glm-5.4"}]

    system, prompt = _triage_messages(slots, ref_messages)

    assert DATA_USE not in system
    assert prompt[DATA_USE] == ["zdr"]
    assert DATA_USE not in _triage_messages(slots, [{"role": "user", "content": "hi"}])[1]


def test_parse_triage_pick_dedupes_and_keeps_order():
    from agent.moa_loop import _parse_triage_pick
    assert _parse_triage_pick('```json\n{"advisors": [2, 1, 2]}\n```', 2) == [1, 0]
    assert _parse_triage_pick('{"advisors": ["1"]}', 2) == [0]
    assert _parse_triage_pick('{"advisors": []}', 2) == []
    assert _parse_triage_pick('{"advisors": [0]}', 2) is None


# ---------------------------------------------------------------------------
# Layer 1: reference_deadline


def _timed_reference(delays, failing=()):
    """A fake ``_run_reference``: a slot whose delay is a number answers after that many seconds,
    a slot whose delay is a ``threading.Event`` blocks until the test sets it (a hung advisor)."""
    from agent.moa_loop import _RefAccounting
    from agent.usage_pricing import CanonicalUsage

    def run(slot, ref_messages, **kwargs):
        delay = delays[slot["model"]]
        if isinstance(delay, threading.Event):
            delay.wait(10)
        else:
            time.sleep(delay)  # health: allow HX013 -- answer ORDER relative to the deadline is the behaviour under test
        label = f"{slot['provider']}:{slot['model']}"
        text = "[failed: boom]" if slot["model"] in failing else f"advice {slot['model']}"
        return label, text, _RefAccounting(CanonicalUsage(output_tokens=7))
    return run


def _slots(*models):
    return [{"provider": "openrouter", "model": m} for m in models]


def test_deadline_proceeds_without_slow_advisors_and_bills_them_late(monkeypatch):
    from agent import moa_loop
    hung = threading.Event()
    monkeypatch.setattr(moa_loop, "_run_reference", _timed_reference({"fast": 0, "slow": hung}))
    late = []
    landed = threading.Event()

    def sink(label, acct):
        late.append((label, acct.usage.output_tokens))
        landed.set()

    started = time.monotonic()
    results = moa_loop._run_references_parallel(_slots("fast", "slow"), [{"role": "user", "content": "q"}],
                                                deadline=0.2, late_accounting_sink=sink)
    elapsed = time.monotonic() - started
    hung.set()  # the abandoned advisor finishes after the fan-out returned

    assert elapsed < 2.0
    assert results[0][1] == "advice fast"
    assert results[1][1] == "[skipped: still running at the 0.2s reference_deadline]"
    assert landed.wait(5), "the abandoned advisor's spend must still reach the accounting sink"
    assert late == [("openrouter:slow", 7)]


def test_deadline_keeps_waiting_until_one_advisor_succeeds(monkeypatch):
    from agent import moa_loop
    hung = threading.Event()
    monkeypatch.setattr(moa_loop, "_run_reference",
                        _timed_reference({"broken": 0, "ok": 0.3, "slow": hung}, failing={"broken"}))

    results = moa_loop._run_references_parallel(_slots("broken", "ok", "slow"), [{"role": "user", "content": "q"}],
                                                deadline=0.05, late_accounting_sink=lambda *a: None)
    hung.set()

    assert [text for _, text, _ in results] == [
        "[failed: boom]", "advice ok", "[skipped: still running at the 0.05s reference_deadline]",
    ]


def test_no_deadline_waits_for_every_advisor(monkeypatch):
    from agent import moa_loop
    monkeypatch.setattr(moa_loop, "_run_reference", _timed_reference({"fast": 0, "slower": 0.2}))

    results = moa_loop._run_references_parallel(_slots("fast", "slower"), [{"role": "user", "content": "q"}])

    assert [text for _, text, _ in results] == ["advice fast", "advice slower"]


def test_deadline_skipped_advisors_are_cached_for_the_turn_and_named_in_guidance(monkeypatch, tmp_path):
    """A deadline-cut fan-out is a real result (unlike an interrupt): later tool iterations reuse it
    instead of re-running every advisor, and the loud policy names the advisor that was cut."""
    facade, _calls = _facade(monkeypatch, tmp_path, triage_reply="unused", triage=False, deadline=0.2)
    from agent import moa_loop
    runs = []
    hung = threading.Event()
    timed = _timed_reference({"z-ai/glm-5.4": 0, "moonshotai/kimi-k3.1-pro": hung})

    def counting(slot, *a, **k):
        runs.append(slot["model"])
        return timed(slot, *a, **k)
    monkeypatch.setattr(moa_loop, "_run_reference", counting)

    guidance = None
    for msgs in _tool_loop([{"role": "user", "content": "hard question"}], 3):
        guidance = facade.create(messages=msgs, _moa_prepare_only=True)["guidance"]
    hung.set()

    assert sorted(runs) == ["moonshotai/kimi-k3.1-pro", "z-ai/glm-5.4"]  # one fan-out for the turn
    assert guidance is not None
    assert "advice z-ai/glm-5.4" in guidance
    assert "[Reference models unavailable: openrouter:moonshotai/kimi-k3.1-pro]" in guidance


# ---------------------------------------------------------------------------
# Config


def test_config_normalizes_triage_and_deadline():
    from hermes_cli.moa_config import normalize_moa_config
    cfg = normalize_moa_config({"presets": {"p": {
        "reference_models": [{"provider": "openrouter", "model": "z-ai/glm-5.4", "description": " generalist "}],
        "aggregator": {"provider": "anthropic", "model": "claude-opus-5-5"},
        "triage": {"provider": "openrouter", "model": "anthropic/claude-haiku-5.5", "reasoning_effort": "low"},
        "reference_deadline": "30",
    }}})
    preset = cfg["presets"]["p"]

    assert preset["reference_deadline"] == 30.0
    assert preset["triage"] == {"provider": "openrouter", "model": "anthropic/claude-haiku-5.5",
                                "reasoning_effort": "low", "timeout": 20.0}
    assert preset["reference_models"][0]["description"] == "generalist"


@pytest.mark.parametrize("triage", [None, {"enabled": False, "provider": "openrouter", "model": "x"}, {"model": "x"}])
def test_config_without_usable_triage_disables_it(triage):
    from hermes_cli.moa_config import normalize_moa_config
    preset = normalize_moa_config({"presets": {"p": {"triage": triage, "reference_deadline": -5}}})["presets"]["p"]
    assert preset["triage"] is None
    assert preset["reference_deadline"] is None


def test_validate_rejects_an_incomplete_triage_slot_but_allows_a_disabled_one():
    from hermes_cli.moa_config import validate_moa_payload
    base = {"reference_models": [{"provider": "openrouter", "model": "a"}],
            "aggregator": {"provider": "anthropic", "model": "b"}}

    assert validate_moa_payload({"presets": {"p": {**base, "triage": {"provider": "openrouter"}}}}) == [
        "preset 'p' triage: model is required (provider 'openrouter' has no model selected)"]
    assert validate_moa_payload({"presets": {"p": {**base, "triage": {"enabled": False}}}}) == []


def test_triage_and_deadline_are_settable_preset_fields():
    from hermes_cli.moa_config import is_preset_field_path
    assert is_preset_field_path(["moa", "presets", "p", "reference_deadline"])
    assert is_preset_field_path(["moa", "presets", "p", "triage", "timeout"])
    assert is_preset_field_path(["moa", "presets", "p", "triage", "model"])
    assert not is_preset_field_path(["moa", "presets", "p", "triage", "bogus"])
