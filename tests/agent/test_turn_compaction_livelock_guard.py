"""In-turn compaction must converge when a turn needs more files at once than fit under the threshold (#163542).

Each elective summary drops some of the files, the model reads them again, and the refill triggers the
next summary forever. The guard's progress test is the tool output: summaries after cycles that only
re-read already-seen content (identical or slightly varied read arguments) pause elective compaction
for the rest of the turn; a cycle with genuinely new output resets the count, provider-proven overflow
recovery is never paused, and every user turn starts fresh.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.turn import preflight_flow as guard_mod
from agent.compaction.turn.preflight_flow import PAUSE_STRIKES, TurnCompactionGuard
from agent.compaction.turn.preflight_flow import PreflightGateVerdict, compress_after_tool_results, run_preflight_compression
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Text, ToolCall


def _file_lines(name: str, n: int = 300) -> list[str]:
    return [f"{name} line {i:04d}: " + " ".join(f"w{(i * 31 + k * 977 + len(name) * 7) % 9973}" for k in range(8))
            for i in range(n)]


def _read_row(name: str, *, offset: int = 1, suffix: str = "") -> dict[str, Any]:
    """A read_file-shaped tool row: JSON with an ``N|`` gutter, optionally a tool-loop note appended."""
    lines = _file_lines(name)[offset - 1:]
    body = json.dumps({"content": "\n".join(f"{offset + i}|{line}" for i, line in enumerate(lines)),
                       "total_lines": 300, "path": f"/w/{name}.txt"})
    return {"role": "tool", "tool_call_id": f"c-{name}", "content": body + suffix}


_LOOP_NOTE = (
    "\n\n[Tool loop warning: idempotent_no_progress_warning; count=2; read_file returned the same result 2 "
    "times. Use the result already provided or change the query instead of repeating it unchanged.]"
)


class _Warnings:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def _emit_warning(self, message: str) -> None:
        self.warnings.append(message)


def _cycle(guard: TurnCompactionGuard, host: _Warnings, rows: list[dict[str, Any]]) -> None:
    guard.observe_tool_rows(rows)
    guard.note_compaction(host, elective=True)


# --- progress test ----------------------------------------------------------------------------------


def test_rereads_pause_after_strikes_with_one_warning_for_identical_and_varied_arguments():
    guard, host = TurnCompactionGuard(), _Warnings()
    _cycle(guard, host, [_read_row(n) for n in ("a", "b", "c")])
    assert (guard.strikes, guard.paused) == (0, False)
    # Identical re-read: already-seen content.
    _cycle(guard, host, [_read_row("a"), _read_row("b")])
    assert (guard.strikes, guard.paused) == (1, False)
    # Varied arguments (a later offset) plus the repeat-read note the tool loop appends: still re-reads.
    _cycle(guard, host, [_read_row("c", offset=7, suffix=_LOOP_NOTE), _read_row("a", offset=2, suffix=_LOOP_NOTE)])
    assert guard.strikes == PAUSE_STRIKES and guard.paused
    _cycle(guard, host, [_read_row("b")])
    assert len(host.warnings) == 1 and "rest of this turn" in host.warnings[0]


def test_new_output_every_cycle_never_pauses_a_long_turn():
    guard, host = TurnCompactionGuard(), _Warnings()
    for i in range(25):
        # Each cycle re-reads two earlier files AND reads one new file: real progress.
        earlier = [_read_row(f"f{j}") for j in range(max(0, i - 2), i)]
        _cycle(guard, host, [*earlier, _read_row(f"f{i}")])
        assert guard.strikes == 0 and not guard.paused
    assert host.warnings == []


def test_overflow_recovery_is_never_scored():
    guard, host = TurnCompactionGuard(), _Warnings()
    _cycle(guard, host, [_read_row("a")])
    for _ in range(5):
        guard.observe_tool_rows([_read_row("a")])
        guard.note_compaction(host, elective=False)
    assert (guard.strikes, guard.paused) == (0, False)


def test_fingerprint_memory_is_bounded_and_forgetting_errs_toward_progress(monkeypatch):
    monkeypatch.setattr(guard_mod, "MAX_FINGERPRINTS", 50)
    guard, host = TurnCompactionGuard(), _Warnings()
    _cycle(guard, host, [_read_row("a"), _read_row("b")])
    assert len(guard._seen) <= 50
    # "a" was evicted by "b": re-reading it looks new, so the guard does not strike.
    _cycle(guard, host, [_read_row("a")])
    assert guard.strikes == 0


# --- the real gates -------------------------------------------------------------------------------


def _paused_guard() -> TurnCompactionGuard:
    guard = TurnCompactionGuard()
    guard.paused = True
    return guard


@pytest.mark.parametrize("overflow", [False, True], ids=["elective", "provider_overflow"])
def test_pre_api_gate_pauses_elective_but_never_overflow_recovery(overflow):
    calls: list[dict[str, Any]] = []

    def _compress(msgs, sys_msg, **kw):
        calls.append(kw)
        return ([{"role": "user", "content": "summary"}, {"role": "user", "content": "a"}], sys_msg)

    compressor = SimpleNamespace(should_compress=lambda *_a, **_k: True, threshold_tokens=10_000,
                                 context_length=64_000)
    agent = SimpleNamespace(
        compression_enabled=True, model="m", context_compressor=compressor, _compress_context=_compress,
        _emit_status=lambda _m: None, _interrupt_requested=False, _last_compression_skipped_due_to_lock=False,
        _last_compression_blocked_transiently=False, _last_compression_timed_out=False, max_tokens=None,
        _compression_feasibility_checked=False, _compression_feasibility_route=None,
        _persist_session=lambda *_a, **_k: None, iteration_budget=SimpleNamespace(refund=lambda: None),
    )
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    verdict = PreflightGateVerdict(
        action="", pending_moa_prepared_request=None, messages=msgs, active_system_prompt="sys",
        conversation_history=list(msgs), api_call_count=1, compression_attempts=0, final_response=None,
        failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False, _provider_overflow_recovery_pending=overflow,
        _last_preflight_pressure=None,
    )
    out = run_preflight_compression(
        agent, verdict, compressor=compressor, request_pressure_tokens=12_000,
        provider_overflow_preflight=overflow, defer_preflight=lambda _t: False, moa_prepared_request=None,
        system_message="sys", user_message="a", max_compression_attempts=3, effective_task_id="t",
        turn_compaction_guard=_paused_guard(),
    )
    assert (out.action, len(calls)) == (("continue", 1) if overflow else ("fallthrough", 0))


@pytest.mark.parametrize(
    ("request_tokens", "max_tokens", "compacts"),
    [(12_000, None, False), (60_000, None, False), (66_188, None, True), (60_000, 8_000, True)],
    ids=["fits", "fits_uncapped", "above_window", "fits_window_but_not_output_reserve"],
)
def test_paused_pre_api_gate_skips_only_requests_that_fit_with_output_reserve(request_tokens, max_tokens, compacts):
    """A paused turn may skip elective compaction only while request + output cap fits the window;
    otherwise a clipping provider (Ollama) would answer from a silently truncated prompt."""
    calls: list[dict[str, Any]] = []

    def _compress(msgs, sys_msg, **kw):
        calls.append(kw)
        return ([{"role": "user", "content": "summary"}, {"role": "user", "content": "a"}], sys_msg)

    compressor = SimpleNamespace(should_compress=lambda *_a, **_k: True, threshold_tokens=32_000,
                                 context_length=64_000)
    agent = SimpleNamespace(
        compression_enabled=True, model="m", context_compressor=compressor, _compress_context=_compress,
        _emit_status=lambda _m: None, _interrupt_requested=False, _last_compression_skipped_due_to_lock=False,
        _last_compression_blocked_transiently=False, _last_compression_timed_out=False, max_tokens=max_tokens,
        _compression_feasibility_checked=False, _compression_feasibility_route=None,
        _persist_session=lambda *_a, **_k: None, iteration_budget=SimpleNamespace(refund=lambda: None),
        _emit_warning=lambda _m: None,
    )
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    verdict = PreflightGateVerdict(
        action="", pending_moa_prepared_request=None, messages=msgs, active_system_prompt="sys",
        conversation_history=list(msgs), api_call_count=1, compression_attempts=0, final_response=None,
        failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False, _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None,
    )
    out = run_preflight_compression(
        agent, verdict, compressor=compressor, request_pressure_tokens=request_tokens,
        provider_overflow_preflight=False, defer_preflight=lambda _t: False, moa_prepared_request=None,
        system_message="sys", user_message="a", max_compression_attempts=3, effective_task_id="t",
        turn_compaction_guard=_paused_guard(),
    )
    assert (out.action, len(calls)) == (("continue", 1) if compacts else ("fallthrough", 0))


def test_paused_post_tool_gate_compacts_a_request_above_the_window(monkeypatch):
    calls: list[int] = []
    compressor = SimpleNamespace(
        last_prompt_tokens=66_188, threshold_tokens=32_000, context_length=64_000,
        should_compress=lambda _t: True, should_compress_info=lambda _t: (True, None),
    )
    agent = SimpleNamespace(
        _compression_feasibility_checked=False, _compression_feasibility_route=None,
        context_compressor=compressor, compression_enabled=True, _safe_print=lambda *_a: None,
        _compress_context=lambda *_a, **_k: calls.append(1) or ([{"role": "user", "content": "s"}], "sys"),
        _warn_context_overflow_blocked=lambda *_a: None, _emit_warning=lambda _m: None,
        _current_turn_message_uid=None, max_tokens=None,
    )
    monkeypatch.setattr("agent.compaction.turn.preflight_flow._proactive_tool_result_prune", lambda _a, _c, msgs, *_x, **_k: msgs)
    compress_after_tool_results(
        agent, messages=[{"role": "user", "content": "ask"}], system_message="sys", user_message="ask",
        active_system_prompt="sys", conversation_history=[], compression_attempts=0, max_compression_attempts=3,
        effective_task_id="t", final_response="", turn_exit_reason=None, current_turn_user_idx=0,
        turn_compaction_guard=_paused_guard(),
    )
    assert calls == [1]


def test_post_tool_gate_pauses_elective_compaction(monkeypatch):
    calls: list[int] = []

    class Compressor:
        last_prompt_tokens, threshold_tokens, context_length = 100, 50, 64_000

        @staticmethod
        def should_compress(_tokens):
            return True

        @staticmethod
        def should_compress_info(_tokens):
            return (True, None)

    warned: list[str] = []
    agent = SimpleNamespace(
        _compression_feasibility_checked=False, _compression_feasibility_route=None,
        context_compressor=Compressor(), compression_enabled=True, _safe_print=lambda *_a: None,
        _compress_context=lambda *_a, **_k: calls.append(1) or ([], "sys"),
        _warn_context_overflow_blocked=lambda reason, *_a: warned.append(reason), max_tokens=None,
    )
    monkeypatch.setattr("agent.compaction.turn.preflight_flow._proactive_tool_result_prune", lambda _a, _c, msgs, *_x, **_k: msgs)
    msgs = [{"role": "user", "content": "ask"}]
    verdict = compress_after_tool_results(
        agent, messages=msgs, system_message="sys", user_message="ask", active_system_prompt="sys",
        conversation_history=[], compression_attempts=0, max_compression_attempts=3, effective_task_id="t",
        final_response="", turn_exit_reason=None, current_turn_user_idx=0, turn_compaction_guard=_paused_guard(),
    )
    assert calls == [] and verdict.messages is msgs and not verdict.end_turn
    assert warned == []  # the pause already warned once; no misleading "attempts exhausted" line


def test_unchanged_compaction_never_burns_a_strike(monkeypatch):
    """Aborted/rejected/unchanged _compress_context calls must not count as committed strikes."""
    class Compressor:
        last_prompt_tokens, threshold_tokens = 100, 50

        @staticmethod
        def should_compress(_tokens):
            return True

        @staticmethod
        def should_compress_info(_tokens):
            return (True, None)

    guard = TurnCompactionGuard()
    warnings: list[str] = []
    agent = SimpleNamespace(
        _compression_feasibility_checked=False, _compression_feasibility_route=None,
        context_compressor=Compressor(), compression_enabled=True, _safe_print=lambda *_a: None,
        _compress_context=lambda msgs, *_a, **_k: (msgs, "sys"),  # unchanged: no commit
        _emit_warning=warnings.append, _warn_context_overflow_blocked=lambda *_a: None,
        _current_turn_message_uid=None, _compression_skipped_due_to_lock=None, _compression_blocked_transient=None,
    )
    monkeypatch.setattr("agent.compaction.turn.preflight_flow._proactive_tool_result_prune", lambda _a, _c, msgs, *_x, **_k: msgs)
    msgs = [{"role": "user", "content": "ask"}]
    for _ in range(PAUSE_STRIKES + 1):
        compress_after_tool_results(
            agent, messages=msgs, system_message="sys", user_message="ask", active_system_prompt="sys",
            conversation_history=[], compression_attempts=0, max_compression_attempts=5, effective_task_id="t",
            final_response="", turn_exit_reason=None, current_turn_user_idx=0, turn_compaction_guard=guard,
        )
    assert guard.strikes == 0 and not guard.paused and warnings == []


def test_paused_turn_skips_prepared_compaction_before_tool_batch(monkeypatch):
    """Once paused for this turn, tool-batch prepare-ahead must not launch background passes."""
    from agent.turn_tool_round import _maybe_prepare_tool_batch

    prepared: list[str] = []
    monkeypatch.setattr("agent.compaction.modes.prepared.maybe_prepare", lambda *_a, **k: prepared.append(k.get("origin", "")))
    _maybe_prepare_tool_batch(SimpleNamespace(), [{"role": "user", "content": "hi"}], _paused_guard())
    assert prepared == []
    _maybe_prepare_tool_batch(SimpleNamespace(), [{"role": "user", "content": "hi"}], TurnCompactionGuard())
    assert prepared == ["tool-batch"]


def test_envelopes_refusals_and_small_edit_cycles_scored_accurately():
    """Wrapped MCP/spilled outputs still pause on re-read; refusal stubs don't reset strikes;
    negligible-output edit cycles don't add false strikes."""
    warnings: list[str] = []
    agent = SimpleNamespace(_emit_warning=warnings.append)

    # 1. Spilled output with changing archive path still pauses on repeated content
    g1 = TurnCompactionGuard()
    body = "\n".join(f"stable content line {i:03d} with enough chars" for i in range(10))
    for i in range(PAUSE_STRIKES + 1):
        spilled = f"<persisted-output>\nOutput too large.\nFull output saved to: /tmp/call_{i}.txt\n{body}\n</persisted-output>"
        g1.observe_tool_rows([{"role": "tool", "content": spilled}])
        g1.note_compaction(agent, elective=True)
    assert g1.paused

    # 2. Guardrail refusal / dedup stub does not reset strikes
    g2 = TurnCompactionGuard()
    g2.observe_tool_rows([{"role": "tool", "content": body}])
    g2.note_compaction(agent, elective=True)
    g2.observe_tool_rows([{"role": "tool", "content": body}])
    g2.observe_tool_rows([{"role": "tool", "content": json.dumps({"guardrail_refusal": True, "error": "blocked #2 " + "z" * 200})}])
    g2.note_compaction(agent, elective=True)
    assert g2.strikes == 1

    # 3. Negligible tool-output cycle (< NOVEL_MIN_CHARS, e.g. small write_file) never adds a strike
    g3 = TurnCompactionGuard()
    for _ in range(PAUSE_STRIKES + 2):
        g3.observe_tool_rows([{"role": "tool", "content": json.dumps({"ok": True, "path": "a.py"})}])
        g3.note_compaction(agent, elective=True)
    assert g3.strikes == 0 and not g3.paused


# The masking contract: the leftmost-longest screenshot-path match of the original pattern.
_SCREENSHOT_ORACLE = re.compile(r"(?:[A-Za-z]:)?[^\s\"']*screenshot[^\s\"']*\.png", re.IGNORECASE)


@given(st.lists(st.sampled_from(["screenshot", "SCREENSHOT", ".png", ".PNG", "/", "C:", "a", " ", "\n", "'",
                                 '"', "截", "x.png", "Screenshot_1",
                                 "ſcreenshot", ".pnG", "\u212a", "\u0130"]), max_size=24).map("".join))
@settings(max_examples=400, deadline=None)
def test_summary_screenshot_masking_matches_the_path_pattern(text):
    assert guard_mod._mask_screenshot_paths(text) == _SCREENSHOT_ORACLE.sub("<screenshot>", text)


def test_unspaced_summary_scan_is_linear():
    """A CJK subagent summary with no spaces and no .png made the old pattern backtrack cubically
    (~5K chars: ~20 s before either compaction gate ran). The scan is now one pass per token."""
    summary = ("日本語の要約screenshot" * 300) + "終わり"
    row = {"role": "tool", "content": json.dumps({"summary": summary}, ensure_ascii=False)}
    lines = list(guard_mod._normalized_lines(row["content"]))
    assert lines and "<screenshot>" not in lines[0]  # no .png: nothing masked, content preserved
    masked = guard_mod._mask_screenshot_paths("see C:/tmp/Screenshot_01.PNG, then x/screenshot.png")
    assert masked == "see <screenshot>, then <screenshot>"


def test_every_user_turn_builds_a_fresh_guard():
    from agent.conversation_loop import _LoopState

    required: dict[str, Any] = {name: None for name in (
        "user_message", "system_message", "original_user_message", "conversation_history",
        "effective_task_id", "turn_id", "_should_review_memory", "_plugin_user_context",
        "_ext_prefetch_cache", "_spoken_reply_note", "messages", "active_system_prompt",
        "current_turn_user_idx", "_preflight_compression_blocked", "max_compression_attempts")}

    def _state() -> Any:
        return _LoopState(**required)

    first = _state()
    first.turn_compaction_guard.paused = True
    assert not _state().turn_compaction_guard.paused


# --- real AIAgent against the scripted loopback provider ----------------------------------------------

_CONTEXT, _THRESHOLD, _FILE_CHARS = 64_000, 32_000, 32_000
_MARK = re.compile(r"ENDMARK-(\w+)-OK")


def _estimate(body: dict[str, Any]) -> int:
    return len(json.dumps(body.get("messages", []))) // 4 + len(json.dumps(body.get("tools", []))) // 4


def _write(work: Path, name: str) -> Path:
    lines, total, i = [], 0, 0
    while total < _FILE_CHARS:
        line = f"{name} line {i:05d}: " + " ".join(f"w{(i * 7919 + k * 104729 + len(name) * 13) % 100000:05d}"
                                                   for k in range(10))
        lines.append(line)
        total, i = total + len(line) + 1, i + 1
    path = work / f"{name}.txt"
    path.write_text("\n".join([*lines, f"ENDMARK-{name}-OK"]) + "\n", encoding="utf-8")
    return path


class _Run:
    """Turn 1 needs ``need`` files visible together (or, with ``once``, read once each); turn 2 reads four
    new files, which crosses the threshold again."""

    def __init__(self, work: Path, need: list[str], *, varied: bool = False, once: bool = False) -> None:
        self.paths = {n: _write(work, n) for n in [*need, "t0", "t1", "t2", "t3"]}
        self.need, self.varied, self.once = need, varied, once
        self.turn, self.calls, self.seq = 1, {1: 0, 2: 0}, 0
        self.read: set[str] = set()

    def respond(self, rec: dict[str, Any]) -> Any:
        body = rec["body"]
        self.calls[self.turn] += 1
        if _estimate(body) > _CONTEXT:
            return Error(400, f"maximum context length is {_CONTEXT} tokens (context_length_exceeded)")
        if self.calls[self.turn] > 150:
            return Text("GAVE-UP")
        if self.turn == 2 or self.once:
            names = ["t0", "t1", "t2", "t3"] if self.turn == 2 else self.need
            todo = [n for n in names if n not in self.read]
            if not todo:
                return Text(f"RESULT {self.turn}")
            self.read.add(todo[0])
            return ToolCall("read_file", {"path": str(self.paths[todo[0]])})
        tool_text = "\n".join(str(m.get("content") or "") for m in body["messages"] if m.get("role") == "tool")
        missing = [n for n in self.need if n not in set(_MARK.findall(tool_text))]
        if not missing:
            return Text("RESULT 1")
        args: dict[str, Any] = {"path": str(self.paths[missing[0]])}
        if self.varied:
            self.seq += 1
            args.update(offset=1, limit=5_000 + self.seq)
        return ToolCall("read_file", args)


def _run_two_turns(tmp_path: Path, run: _Run) -> list[dict[str, Any]]:
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    home = Path(os.environ["HERMES_HOME"])
    compactions: list[tuple[int, Any]] = []
    statuses: list[tuple[int, str]] = []
    with FakeLLMServer(run.respond, prompt_tokens_fn=_estimate) as srv:
        (home / "config.yaml").write_text(
            f"model:\n  provider: custom\n  base_url: {srv.base_url}\n  default: {MODEL_ID}\n"
            f"  context_length: {_CONTEXT}\nagent:\n  api_max_retries: 1\nupdates:\n  check: false\n"
            f"compression:\n  threshold_tokens: {_THRESHOLD}\n"
            "auxiliary:\n  title_generation:\n    enabled: false\n", encoding="utf-8")
        (home / ".env").write_text("OPENAI_API_KEY=sk-fake\n", encoding="utf-8")
        db = open_persistence(profile_scope(home=home))
        agent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake", model=MODEL_ID,
                        persistence=db, session_id="livelock", quiet_mode=True, platform="cli",
                        enabled_toolsets=["file"], skip_context_files=True, skip_memory=True, max_iterations=200,
                        status_callback=lambda kind, msg, **_k: statuses.append((run.turn, str(msg))))
        compress = agent._compress_context

        def _recording(*a, **k):
            compactions.append((run.turn, k.get("trigger")))
            return compress(*a, **k)

        agent._compress_context = _recording
        out, history = [], []
        try:
            for turn in (1, 2):
                run.turn = turn
                res = agent.run_conversation(f"turn {turn}: read the files", conversation_history=history)
                history = res["messages"]
                out.append({
                    "answer": str(res.get("final_response") or ""), "calls": run.calls[turn],
                    "elective": sum(1 for t, trig in compactions if t == turn and trig in ("pre_api", "post_tool")),
                    "paused_warnings": sum(1 for t, m in statuses if t == turn and "rest of this turn" in m),
                })
        finally:
            agent.close()
            db.close()
    return out


@pytest.mark.parametrize("varied", [False, True], ids=["identical_reads", "varied_reads"])
def test_six_file_working_set_finishes_and_next_turn_starts_unpaused(tmp_path, varied):
    turns = _run_two_turns(tmp_path, _Run(tmp_path, [f"f{i}" for i in range(6)], varied=varied))
    first, second = turns
    assert first["answer"] == "RESULT 1", first
    assert first["calls"] <= 40 and first["elective"] <= PAUSE_STRIKES + 3, first
    assert first["paused_warnings"] == 1
    # Fresh guard: turn 2 still compacts electively when its new reads cross the threshold.
    assert second["answer"] == "RESULT 2" and second["elective"] >= 1 and second["paused_warnings"] == 0, second


def _finish_third_background_summary_late(monkeypatch) -> None:
    """Fix the order that only a slow machine hit: each background summary finishes before the loop goes on,
    except the third, which lands two tool rounds later (or once a compaction waits for it)."""
    from agent import turn_tool_round
    from agent.compaction.modes.prepared import PreparedCompaction as Prepared

    run_pass, prepare, wait = Prepared._run_pass, Prepared.maybe_prepare, Prepared._await
    after_tools = turn_tool_round.compress_after_tool_results
    entered, passes = threading.Event(), []

    def _run_pass(self, worker, turns, focus, token, origin):
        late = len(passes) == 2
        entry = SimpleNamespace(gate=threading.Event(), token=token, rounds=2 if late else 0)
        if not late:
            entry.gate.set()
        passes.append(entry)
        entered.set()
        while not entry.gate.wait(0.01) and not token.cancelled.is_set():
            pass
        return run_pass(self, worker, turns, focus, token, origin)

    def _prepare(self, *args, **kwargs):
        entered.clear()
        thread = prepare(self, *args, **kwargs)
        if thread is not None:
            assert entered.wait(20)
            if passes[-1].gate.is_set():
                thread.join(20)
        return thread

    def _wait(self, pending):
        for entry in passes:
            entry.gate.set()
        return wait(self, pending)

    def _after_tools(agent, **kwargs):
        out = after_tools(agent, **kwargs)
        for entry in passes:
            entry.rounds -= 1
            if entry.rounds == 0:
                entry.gate.set()
                assert entry.token.done.wait(20)
        return out

    monkeypatch.setattr(Prepared, "_run_pass", _run_pass)
    monkeypatch.setattr(Prepared, "maybe_prepare", _prepare)
    monkeypatch.setattr(Prepared, "_await", _wait)
    monkeypatch.setattr(turn_tool_round, "compress_after_tool_results", _after_tools)


def test_a_file_read_again_after_compaction_is_served_in_the_losing_summary_order(tmp_path, monkeypatch):
    """#146217: compaction dropped the file five times in one turn; the sixth read was then refused as
    "already above" although the text was gone, and the model asked for it until its budget ran out."""
    _finish_third_background_summary_late(monkeypatch)
    first, _second = _run_two_turns(tmp_path, _Run(tmp_path, [f"f{i}" for i in range(6)]))
    assert first["answer"] == "RESULT 1" and first["calls"] <= 40, first


def test_long_turn_reading_new_files_is_never_paused(tmp_path):
    first, _second = _run_two_turns(tmp_path, _Run(tmp_path, [f"p{i}" for i in range(24)], once=True))
    assert first["answer"] == "RESULT 1" and first["elective"] > PAUSE_STRIKES, first
    assert first["paused_warnings"] == 0
