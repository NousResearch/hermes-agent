"""Read-only prepared-compaction borrowing for detached same-model forks (#176597).

Behaviour contracts (real AIAgent, real PreparedCompaction, real build_cache_parity_fork,
real _compress_context, stubbed only at _generate_summary):

* a same-model fork splices the parent's completed prepared summary across chat, tool-round,
  already-compacted, and uid-less transcript shapes while leaving the parent's own entry intact
  and without copying the parent's per-call fallback state or writing to state.db;
* the build-time snapshot survives the parent consuming or resetting its own entry;
* when the parent's pass is running (or starts after fork build, as turn_finalizer's turn-end
  pass does), the fork waits read-only (receiving progress/reading hooks) and splices even when
  the parent concurrently takes the same pass;
* a compacted mid-turn fork whose tail cut _user_leading_tail_cut refuses (#121880) skips the
  wait immediately instead of waiting for the running pass and discarding it;
* interrupting the fork (_interrupt_background_review) or timing out its wait ends the fork's
  wait promptly without cancelling the parent's pass; parent discard wakes the waiting fork;
* live peek misses after hand_over, session reset/switch, or rewound transcript;
* routed forks and prepare_ahead=false forks do not borrow, a second fork compaction does not
  re-borrow, and borrowed forks emit no waste/double-used rows into shared metrics.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.background_review import _interrupt_background_review, build_cache_parity_fork
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from agent.compaction.prepared_compaction_fork import ForkPreparedCompaction
from agent.turn_finalizer import _clone_background_review_messages
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until

_ = close_storage_handles  # activates autouse cleanup fixture


def _make_agent(tmp_path: Path, db, session_id: str, *, prepare_ahead: bool = True):
    from run_agent import AIAgent

    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(
        f"compression:\n  prepare_ahead: {'true' if prepare_ahead else 'false'}\n",
        encoding="utf-8",
    )
    with patch.dict(os.environ, {"HERMES_HOME": str(home), "OPENROUTER_API_KEY": "test-key"}):
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent._cached_system_prompt = "SYSTEM-PROMPT-BYTES"
    _tune(agent)
    return agent


def _tune(agent):
    agent._compression_feasibility_checked = True
    cc = agent.context_compressor
    cc.context_length = 40960
    cc.threshold_tokens = 20000
    cc.tail_token_budget = 2500
    cc.protect_first_n = 3
    cc.protect_last_n = 5
    cc.last_prompt_tokens = 19500
    return cc


def _chat(n: int, *, tag: str = "m", with_uid: bool = True) -> list[dict]:
    out = []
    for i in range(n):
        row = {"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}{i} " + "z" * 1200}
        if with_uid:
            row["message_uid"] = f"uid-{tag}-{i}"
        out.append(row)
    return out


def _tool_rounds(n: int, tag: str, *, with_uid: bool = True) -> list[dict]:
    out = []
    for i in range(n):
        cid = f"call_{tag}_{i}"
        a = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "x" * 300})}}
            ],
        }
        t = {"role": "tool", "tool_call_id": cid, "content": f"out {tag}{i} " + "y" * 1500}
        if with_uid:
            a["message_uid"] = f"uid-{tag}-a-{i}"
            t["message_uid"] = f"uid-{tag}-t-{i}"
        out.extend((a, t))
    return out


def _stub_summaries(
    agent,
    calls: list[str],
    who: str,
    *,
    gate: threading.Event | None = None,
    on_worker_enter: threading.Event | None = None,
    emit_progress: bool = False,
    summary_padding: int = 0,
) -> None:
    cc = agent.context_compressor

    def summarise(turns, focus_topic=None, **_):
        worker = threading.current_thread().name == "compaction-prepare"
        if worker and on_worker_enter is not None:
            on_worker_enter.set()
        if worker and gate is not None:
            from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested

            wait_until(lambda: gate.is_set() or _aux_interrupt_cancel_requested(), what="gate or cancel")
            if not gate.is_set():
                raise AuxiliaryExplicitCancellation()
        if worker and emit_progress:
            from agent.auxiliary_client import _aux_progress
            from agent.local_prompt_progress import current_prompt_reading_hook

            if callable(getattr(_aux_progress, "hook", None)):
                _aux_progress.hook()
            if callable(read_hook := current_prompt_reading_hook()):
                read_hook(1.5)
        kind = "prepared" if worker else who
        calls.append(kind)
        body = f"{kind.upper()} summary of {len(turns)} turns." + ("w" * summary_padding)
        return cc._with_summary_prefix(body)

    cc._generate_summary = summarise


def _build_fork(tmp_path: Path, parent, task_cfg: dict | None = None):
    home = tmp_path / "home"
    with patch.dict(os.environ, {"HERMES_HOME": str(home), "OPENROUTER_API_KEY": "test-key"}):
        fork, _rt, routed = build_cache_parity_fork(parent, task_cfg or {}, max_iterations=5)
    _tune(fork)
    return fork, routed


def _fork_messages(parent_msgs: list[dict]) -> list[dict]:
    return _clone_background_review_messages(parent_msgs) + [
        {"role": "user", "content": "Review memory and skills for this session."},
        *_tool_rounds(1, "review", with_uid=False),
    ]


def _summary_contents(compressed: list[dict]) -> list[str]:
    return [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]


@pytest.mark.parametrize("shape", ["chat", "tools", "compacted", "nouid"])
def test_same_model_fork_splices_completed_summary_and_parent_keeps_its_own(tmp_path: Path, shape: str) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-FORK", "test")
    parent = _make_agent(tmp_path, db, "S-FORK")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")

    if shape == "chat":
        msgs = _chat(30, with_uid=True)
        prep_on = msgs
    elif shape == "nouid":
        msgs = _chat(30, with_uid=False)
        prep_on = msgs
    elif shape == "tools":
        msgs = [{"role": "user", "content": "do it", "message_uid": "u0"}] + _tool_rounds(24, "a") + [
            {"role": "assistant", "content": "done", "message_uid": "u-end"},
        ]
        prep_on = msgs[:-1]
    else:
        first = [{"role": "user", "content": "do it", "message_uid": "u0"}] + _tool_rounds(24, "a") + [
            {"role": "assistant", "content": "done", "message_uid": "u-end"},
        ]
        msgs, _ = parent._compress_context(first, "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-FORK")
        calls.clear()
        parent.context_compressor.awaiting_real_usage_after_compression = False
        parent.context_compressor.last_prompt_tokens = 19500
        msgs = msgs + [{"role": "user", "content": "next task", "message_uid": "u-next"}] + _tool_rounds(24, "b") + [
            {"role": "assistant", "content": "done again", "message_uid": "u-next-end"},
        ]
        prep_on = msgs[:-1]

    # Seed parent fallback call_state to prove adopt() on the fork does NOT copy parent's per-call state.
    parent_cc = parent.context_compressor
    parent_cc.summary_model = ""
    parent_cc._last_aux_model_failure_model = "parent/aux"
    parent_cc._last_aux_model_failure_error = "parent aux failed"

    thread = pc.maybe_prepare(parent, prep_on, origin="tool-batch")
    assert thread is not None
    thread.join(10.0)
    assert calls == ["prepared"]
    held_entry = parent_cc.prepared_compaction._entry
    assert held_entry is not None

    fork, routed = _build_fork(tmp_path, parent)
    assert not routed
    fork_cc = fork.context_compressor
    assert isinstance(fork_cc.prepared_compaction, ForkPreparedCompaction)
    assert fork_cc._session_db is None and fork_cc._session_id == ""
    fork_cc.summary_model = "fork/aux"
    _stub_summaries(fork, calls, "fork-inline")

    fork_out, _ = fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-FORK")
    assert calls == ["prepared"], f"fork must splice without inline summary call: {calls}"
    assert (fork_cc._last_compression_telemetry or {}).get("prepared_summary") is True
    assert any("PREPARED summary" in s for s in _summary_contents(fork_out))
    assert (fork_cc.summary_model, fork_cc._last_aux_model_failure_model, fork_cc._last_aux_model_failure_error) == (
        "fork/aux", None, None,
    )
    assert parent_cc.prepared_compaction._entry is held_entry, "parent keeps its prepared summary intact"
    assert db.sessions.get_model_config_value("S-FORK", pc.SAVED_SUMMARY_KEY) is None

    # Parent compresses later and splices its own entry independently.
    parent_grown = msgs + _chat(4, tag="later", with_uid=(shape != "nouid"))
    parent_out, _ = parent._compress_context(parent_grown, "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-FORK")
    assert calls == ["prepared"]
    assert (parent_cc._last_compression_telemetry or {}).get("prepared_summary") is True
    assert any("PREPARED summary" in s for s in _summary_contents(parent_out))

    fork.release_clients()
    parent.close()


@pytest.mark.parametrize("parent_action", ["consume", "reset"])
def test_build_time_snapshot_survives_parent_consuming_or_resetting_entry(tmp_path: Path, parent_action: str) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-SNAP", "test")
    parent = _make_agent(tmp_path, db, "S-SNAP")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")

    msgs = _chat(30)
    thread = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert thread is not None
    thread.join(10.0)

    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")

    if parent_action == "consume":
        parent._compress_context(msgs + _chat(4, tag="p"), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-SNAP")
    else:
        pc.forget_for_agent(parent)
    assert parent.context_compressor.prepared_compaction._entry is None

    fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-SNAP")
    assert calls == ["prepared"]
    assert (fork.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True

    fork.release_clients()
    parent.close()


def test_fork_and_parent_concurrently_wait_on_same_running_pass(tmp_path: Path) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-CONC", "test")
    parent = _make_agent(tmp_path, db, "S-CONC")
    calls: list[str] = []
    gate = threading.Event()
    entered = threading.Event()
    _stub_summaries(parent, calls, "parent-inline", gate=gate, on_worker_enter=entered, emit_progress=True)

    msgs = _chat(30)
    prep_thread = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert prep_thread is not None
    assert entered.wait(5.0)
    pending = parent.context_compressor.prepared_compaction._pending
    assert pending is not None

    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")

    fork_progress: list[str] = []
    fork_reading: list[float] = []
    fork_err: list[BaseException] = []
    parent_err: list[BaseException] = []

    def run_fork() -> None:
        from agent.auxiliary_client import aux_progress_hook
        from agent.local_prompt_progress import prompt_reading_hook

        try:
            with aux_progress_hook(lambda: fork_progress.append("p")), prompt_reading_hook(fork_reading.append):
                fork.context_compressor.compress(_fork_messages(msgs), current_tokens=21_000)
        except BaseException as exc:
            fork_err.append(exc)

    def run_parent() -> None:
        try:
            parent._compress_context(msgs + _chat(4, tag="p"), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-CONC")
        except BaseException as exc:
            parent_err.append(exc)

    t_fork = threading.Thread(target=run_fork, daemon=True)
    t_parent = threading.Thread(target=run_parent, daemon=True)
    t_fork.start()
    t_parent.start()
    wait_until(lambda: bool(pending._waiters) and pending.on_progress is not None, what="both waiters attached")
    gate.set()
    t_fork.join(10.0)
    t_parent.join(10.0)
    prep_thread.join(10.0)

    assert not fork_err and not parent_err
    assert calls == ["prepared"], f"expected single prepared pass shared by both, got {calls}"
    assert (fork.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
    assert (parent.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
    assert fork_progress == ["p"] and fork_reading == [1.5]
    assert not pending._waiters

    fork.release_clients()
    parent.close()


def test_turn_end_pass_started_after_fork_build_is_reused_via_live_peek(tmp_path: Path) -> None:
    """Matches agent/turn_finalizer.py order: background review spawns before turn-end maybe_prepare."""
    db = storage_handle(tmp_path)
    seed_session(db, "S-TURNEND", "test")
    parent = _make_agent(tmp_path, db, "S-TURNEND")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")

    msgs = _chat(30)
    # Fork built BEFORE parent starts turn-end pass (exact turn_finalizer order).
    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")
    assert parent.context_compressor.prepared_compaction._entry is None

    thread = pc.maybe_prepare(parent, msgs, origin="turn-end")
    assert thread is not None
    thread.join(10.0)

    fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-TURNEND")
    assert calls == ["prepared"]
    assert (fork.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True

    fork.release_clients()
    parent.close()


def test_compacted_midturn_fork_skips_running_parent_pass_without_waiting(tmp_path: Path) -> None:
    """#121880 tail-cut refusal must be checked BEFORE waiting so a fork never waits for a pass it cannot splice."""
    db = storage_handle(tmp_path)
    seed_session(db, "S-MID", "test")
    parent = _make_agent(tmp_path, db, "S-MID")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")

    first = [{"role": "user", "content": "do it", "message_uid": "u0"}] + _tool_rounds(24, "a") + [
        {"role": "assistant", "content": "done", "message_uid": "u-end"},
    ]
    msgs, _ = parent._compress_context(first, "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MID")
    calls.clear()
    parent.context_compressor.awaiting_real_usage_after_compression = False
    parent.context_compressor.last_prompt_tokens = 19500
    # Mid-turn: no final assistant reply after tool rounds.
    msgs = msgs + [{"role": "user", "content": "next task", "message_uid": "u-next"}] + _tool_rounds(24, "b")

    gate = threading.Event()
    entered = threading.Event()
    _stub_summaries(parent, calls, "parent-inline", gate=gate, on_worker_enter=entered)
    prep_thread = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert prep_thread is not None
    assert entered.wait(5.0)
    pending = parent.context_compressor.prepared_compaction._pending
    assert pending is not None

    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")

    # Gate stays closed: if the fork waited on pending, this would hang past the deadline.
    started = time.monotonic()
    fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MID")
    elapsed = time.monotonic() - started

    assert elapsed < 3.0, f"fork waited on an incompatible running pass ({elapsed:.2f}s)"
    assert calls == ["fork-inline"]
    assert not pending.cancelled.is_set(), "fork must not cancel the parent's running pass"

    gate.set()
    prep_thread.join(10.0)
    assert parent.context_compressor.prepared_compaction._entry is not None
    assert calls == ["fork-inline", "prepared"]

    fork.release_clients()
    parent.close()


def test_real_interrupt_background_review_ends_fork_wait_quickly_without_cancelling_parent_pass(tmp_path: Path) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-INT", "test")
    parent = _make_agent(tmp_path, db, "S-INT")
    calls: list[str] = []
    gate = threading.Event()
    entered = threading.Event()
    _stub_summaries(parent, calls, "parent-inline", gate=gate, on_worker_enter=entered)

    msgs = _chat(30)
    prep_thread = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert prep_thread is not None
    assert entered.wait(5.0)
    pending = parent.context_compressor.prepared_compaction._pending
    assert pending is not None

    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")

    done = threading.Event()
    fork_err: list[BaseException] = []

    def run_fork() -> None:
        try:
            fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-INT")
        except BaseException as exc:
            fork_err.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=run_fork, daemon=True)
    t.start()
    wait_until(lambda: bool(pending._waiters), what="fork waiting on parent pass")

    t0 = time.monotonic()
    _interrupt_background_review(fork)
    assert done.wait(3.0), "interrupted fork did not exit wait promptly"
    t.join(5.0)
    assert time.monotonic() - t0 < 2.5
    assert not fork_err
    assert calls == [], f"interrupted fork must not dispatch an inline summary call: {calls}"
    assert not pending.cancelled.is_set(), "interrupting the fork must never cancel the parent's pass"

    gate.set()
    prep_thread.join(10.0)
    assert parent.context_compressor.prepared_compaction._entry is not None
    parent._compress_context(msgs + _chat(4, tag="p"), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-INT")
    assert calls == ["prepared"]
    assert (parent.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True

    fork.release_clients()
    parent.close()


def test_fork_wait_timeout_leaves_parent_pass_running_and_parent_discard_wakes_fork(tmp_path: Path) -> None:
    from agent.auxiliary_client import aux_stream_deadline

    db = storage_handle(tmp_path)
    seed_session(db, "S-WAIT", "test")
    parent = _make_agent(tmp_path, db, "S-WAIT")
    msgs = _chat(30)

    # Part A: fork wait timeout -> inline fallback on fork, parent pass untouched and finishes cleanly.
    calls: list[str] = []
    gate = threading.Event()
    entered = threading.Event()
    _stub_summaries(parent, calls, "parent-inline", gate=gate, on_worker_enter=entered)
    prep_thread = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert prep_thread is not None and entered.wait(5.0)
    pending = parent.context_compressor.prepared_compaction._pending
    assert pending is not None

    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")
    with aux_stream_deadline(time.monotonic() + 0.15):
        fork.context_compressor.compress(_fork_messages(msgs), current_tokens=21_000)
    assert calls == ["fork-inline"]
    assert not pending.cancelled.is_set()
    gate.set()
    prep_thread.join(10.0)
    assert parent.context_compressor.prepared_compaction._entry is not None
    fork.release_clients()

    # Part B: parent discards its running pass while fork is waiting -> fork wakes promptly and runs inline.
    parent.context_compressor.prepared_compaction.discard("reset before part b")
    calls2: list[str] = []
    gate2 = threading.Event()
    entered2 = threading.Event()
    _stub_summaries(parent, calls2, "parent-inline", gate=gate2, on_worker_enter=entered2)
    prep_thread2 = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert prep_thread2 is not None and entered2.wait(5.0)
    pending2 = parent.context_compressor.prepared_compaction._pending
    assert pending2 is not None

    fork2, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork2, calls2, "fork-inline")

    def discard_once_waiting() -> None:
        wait_until(lambda: bool(pending2._waiters), what="fork2 waiting")
        parent.context_compressor.prepared_compaction.discard("session reset")

    watcher = threading.Thread(target=discard_once_waiting, daemon=True)
    watcher.start()
    fork2.context_compressor.compress(_fork_messages(msgs), current_tokens=21_000)
    watcher.join(5.0)
    gate2.set()
    prep_thread2.join(10.0)
    assert calls2 == ["fork-inline"]

    fork2.release_clients()
    parent.close()


@pytest.mark.parametrize("mutation", ["hand_over", "new_session", "rewound"])
def test_live_peek_misses_after_hand_over_new_session_or_rewind(tmp_path: Path, mutation: str) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-MUT", "test")
    seed_session(db, "S-OTHER", "test")
    parent = _make_agent(tmp_path, db, "S-MUT")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")
    msgs = _chat(30)

    if mutation == "rewound":
        t = pc.maybe_prepare(parent, msgs, origin="tool-batch")
        assert t is not None
        t.join(10.0)
        fork, _ = _build_fork(tmp_path, parent)
        _stub_summaries(fork, calls, "fork-inline")
        rewound = _fork_messages(msgs)
        rewound[4] = {**rewound[4], "message_uid": "uid-different", "content": "rewound turn"}
        fork._compress_context(rewound, "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MUT")
        assert calls == ["prepared", "fork-inline"]
        assert parent.context_compressor.prepared_compaction._entry is not None
    elif mutation == "hand_over":
        fork, _ = _build_fork(tmp_path, parent)
        _stub_summaries(fork, calls, "fork-inline")
        from agent.compaction.context_compressor import ContextCompressor

        old_state = parent.context_compressor.prepared_compaction
        hygiene_cc = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=25_000)
        hygiene_cc.prepared_compaction = pc.PreparedCompaction()
        hygiene = SimpleNamespace(context_compressor=hygiene_cc)
        pc.hand_over(parent, hygiene)
        assert parent.context_compressor.prepared_compaction is not old_state
        # Even if a summary lands on the swapped-out old_state, the fork must not read it.
        t = pc.maybe_prepare(parent, msgs, origin="turn-end")
        assert t is not None
        t.join(10.0)
        old_state._entry = parent.context_compressor.prepared_compaction._entry
        fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MUT")
        assert calls == ["prepared", "fork-inline"]
    else:
        fork, _ = _build_fork(tmp_path, parent)
        _stub_summaries(fork, calls, "fork-inline")
        parent.context_compressor.bind_session_state(session_db=None, session_id="S-OTHER")
        parent.session_id = "S-OTHER"
        t = pc.maybe_prepare(parent, msgs, origin="turn-end")
        assert t is not None
        t.join(10.0)
        fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MUT")
        assert calls == ["prepared", "fork-inline"]

    fork.release_clients()
    parent.close()


def test_routed_fork_prepare_ahead_off_and_second_fork_compaction(tmp_path: Path) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-CFG", "test")
    parent = _make_agent(tmp_path, db, "S-CFG", prepare_ahead=True)
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")
    msgs = _chat(30)
    t = pc.maybe_prepare(parent, msgs, origin="tool-batch")
    assert t is not None
    t.join(10.0)

    # Routed fork does NOT borrow.
    routed_cfg = {"provider": "openrouter", "model": "other/model", "api_key": "test-key", "base_url": "https://openrouter.ai/api/v1"}
    routed_fork, is_routed = _build_fork(tmp_path, parent, task_cfg=routed_cfg)
    assert is_routed
    assert not isinstance(routed_fork.context_compressor.prepared_compaction, ForkPreparedCompaction)
    routed_fork.release_clients()

    # prepare_ahead=false on fork -> no borrowing.
    (tmp_path / "home" / "config.yaml").write_text("compression:\n  prepare_ahead: false\n", encoding="utf-8")
    off_fork, is_routed = _build_fork(tmp_path, parent)
    assert not is_routed
    assert off_fork.context_compressor.prepared_compaction is None
    off_fork.release_clients()

    # Second compaction on the same fork does not re-borrow pre-compaction parent state.
    (tmp_path / "home" / "config.yaml").write_text("compression:\n  prepare_ahead: true\n", encoding="utf-8")
    fork, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork, calls, "fork-inline")
    fm = _fork_messages(msgs)
    first_out, _ = fork._compress_context(fm, "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-CFG")
    assert calls == ["prepared"]
    fork.context_compressor.awaiting_real_usage_after_compression = False
    second_in = first_out + _chat(24, tag="f2", with_uid=False)
    fork._compress_context(second_in, "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-CFG")
    assert calls == ["prepared", "fork-inline"]

    fork.release_clients()
    parent.close()


def test_borrowed_fork_emits_no_waste_or_duplicate_used_metrics(tmp_path: Path) -> None:
    db = storage_handle(tmp_path)
    seed_session(db, "S-MET", "test")
    parent = _make_agent(tmp_path, db, "S-MET")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")
    msgs = _chat(30)
    events: list[tuple[str, str | None, str | None]] = []

    with patch.object(pc, "_record", side_effect=lambda event, **d: events.append((event, d.get("reason"), d.get("origin")))):
        t = pc.maybe_prepare(parent, msgs, origin="tool-batch")
        assert t is not None
        t.join(10.0)
        after_pass = len(events)

        # 1) Unused fork closes: zero discarded/saved/used events.
        unused_fork, _ = _build_fork(tmp_path, parent)
        unused_fork.release_clients()
        assert events[after_pass:] == []

        # 2) Fork misses via fresh_required (focus_topic): zero discarded events, parent keeps entry.
        miss_fork, _ = _build_fork(tmp_path, parent)
        _stub_summaries(miss_fork, calls, "fork-inline")
        miss_fork._compress_context(
            _fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MET", focus_topic="skills",
        )
        miss_fork.release_clients()
        assert events[after_pass:] == []
        assert parent.context_compressor.prepared_compaction._entry is not None

        # 3) Fork splices: attempt telemetry marks prepared_summary=True, shared metrics records no duplicate used.
        hit_fork, _ = _build_fork(tmp_path, parent)
        _stub_summaries(hit_fork, calls, "fork-inline")
        hit_fork._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MET")
        assert (hit_fork.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
        hit_fork.release_clients()
        assert events[after_pass:] == []

        # 4) Parent splices: exactly ONE 'used' event for the pass (origin=None, never fake 'restored').
        parent._compress_context(msgs + _chat(4, tag="p"), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-MET")
        assert events[after_pass:] == [("used", None, None)]

    parent.close()


def test_pre_update_pending_and_summary_classes_fall_back_to_inline(tmp_path: Path) -> None:
    """When a running process loaded the pre-update prepared module before ``hermes update``,
    ``modes.prepared`` reuses the old ``_PendingPass`` (whose window has no ``route`` and which
    lacks ``add_waiter``/``published``) and existing ``PreparedSummary`` instances lack
    ``borrowed``. The fork must fall back cleanly to inline summarization rather than raising,
    whether the legacy pass started before or after the fork was built."""
    db = storage_handle(tmp_path)
    seed_session(db, "S-OLD", "test")
    parent = _make_agent(tmp_path, db, "S-OLD")
    msgs = _chat(30)
    identities = tuple(pc._message_identity(m) for m in msgs[:20])

    class _LegacyWindow:
        def __init__(self) -> None:
            self.session_id = "S-OLD"
            self.compress_start = 0
            self.compress_end = 20
            self.identities = identities

    window = _LegacyWindow()

    class _LegacyPendingPass:
        def __init__(self, w: _LegacyWindow, *, done: bool = False) -> None:
            self.window = w
            self.done = threading.Event()
            self.cancelled = threading.Event()
            if done:
                self.done.set()

    class _LegacyPreparedSummary:
        def __init__(self, w: _LegacyWindow) -> None:
            self.session_id = w.session_id
            self.compress_start = w.compress_start
            self.compress_end = w.compress_end
            self.identities = w.identities
            self.summary = "[legacy summary]"
            self.body = "legacy body"
            self.call_state: dict = {}
            self.telemetry: dict = {}
            self.waited = None
            self.restored = False

    calls: list[str] = []
    # 1) Legacy running pass started BEFORE the fork (window has no route; no add_waiter / published).
    parent.context_compressor.prepared_compaction._pending = _LegacyPendingPass(window, done=False)
    fork_running, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork_running, calls, "inline-running")
    fork_running._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-OLD")
    fork_running.release_clients()

    # 2) Legacy running pass started AFTER the fork (live-peek path sees a routeless window).
    parent.context_compressor.prepared_compaction._pending = None
    fork_after, _ = _build_fork(tmp_path, parent)
    parent.context_compressor.prepared_compaction._pending = _LegacyPendingPass(window, done=False)
    _stub_summaries(fork_after, calls, "inline-after")
    fork_after._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-OLD")
    fork_after.release_clients()

    # 3) Legacy finished pass (done set, no published attribute).
    parent.context_compressor.prepared_compaction._pending = _LegacyPendingPass(window, done=True)
    fork_done, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork_done, calls, "inline-done")
    fork_done._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-OLD")
    fork_done.release_clients()

    # 4) Legacy completed summary (no borrowed field).
    parent.context_compressor.prepared_compaction._pending = None
    parent.context_compressor.prepared_compaction._entry = _LegacyPreparedSummary(window)
    fork_entry, _ = _build_fork(tmp_path, parent)
    _stub_summaries(fork_entry, calls, "inline-entry")
    fork_entry._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-OLD")
    fork_entry.release_clients()

    assert calls == ["inline-running", "inline-after", "inline-done", "inline-entry"]
    parent.close()


def test_aborted_borrowed_fork_never_records_compaction_failed_metric(tmp_path: Path) -> None:
    """When a fork adopts a borrowed summary and then aborts during commit, the direct
    ``record_prepared_compaction('compaction_failed', ...)`` call in attempt telemetry must
    not fire (the parent still owns the pass's 1-to-1 lifecycle). Both attempts still report
    ``prepared_summary=True`` and their own ``commit_status``."""
    from hermes_cli.observability import shared_metrics_prepared_compaction as smpc

    db = storage_handle(tmp_path)
    seed_session(db, "S-ABRT", "test")
    parent = _make_agent(tmp_path, db, "S-ABRT")
    calls: list[str] = []
    _stub_summaries(parent, calls, "parent-inline")
    msgs = _chat(30)
    events: list[str] = []

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected finalize failure")

    with patch.object(smpc, "record_prepared_compaction", side_effect=lambda event, **_d: events.append(event)):
        t = pc.maybe_prepare(parent, msgs, origin="tool-batch")
        assert t is not None
        t.join(10.0)
        assert events == ["pass_started", "pass_completed"]

        # 1) Fork adopts borrowed summary then aborts during commit; parent later commits normally.
        fork1, _ = _build_fork(tmp_path, parent)
        _stub_summaries(fork1, calls, "fork1-inline")
        with patch.object(fork1.context_compressor, "_finalize_compressed", side_effect=_boom):
            with pytest.raises(RuntimeError, match="injected finalize failure"):
                fork1._compress_context(_fork_messages(msgs), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-ABRT")
        assert (fork1.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
        fork1.release_clients()
        assert events == ["pass_started", "pass_completed"]

        parent._compress_context(msgs + _chat(4, tag="p1"), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-ABRT")
        assert (parent.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
        assert events == ["pass_started", "pass_completed", "used"]
        assert calls == ["prepared"]

        # 2) Fresh session: BOTH fork and parent abort after adoption -> exactly ONE compaction_failed (parent only).
        events.clear()
        calls.clear()
        seed_session(db, "S-ABRT-2", "test")
        parent2 = _make_agent(tmp_path, db, "S-ABRT-2")
        _stub_summaries(parent2, calls, "parent2-inline")
        msgs2 = _chat(30, tag="m2")
        t2 = pc.maybe_prepare(parent2, msgs2, origin="tool-batch")
        assert t2 is not None
        t2.join(10.0)
        assert events == ["pass_started", "pass_completed"]

        fork2, _ = _build_fork(tmp_path, parent2)
        _stub_summaries(fork2, calls, "fork2-inline")
        with patch.object(fork2.context_compressor, "_finalize_compressed", side_effect=_boom):
            with pytest.raises(RuntimeError, match="injected finalize failure"):
                fork2._compress_context(_fork_messages(msgs2), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-ABRT-2")
        assert (fork2.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
        fork2.release_clients()
        assert events == ["pass_started", "pass_completed"]

        with patch.object(parent2.context_compressor, "_finalize_compressed", side_effect=_boom):
            with pytest.raises(RuntimeError, match="injected finalize failure"):
                parent2._compress_context(
                    msgs2 + _chat(4, tag="p2"), "SYSTEM-PROMPT-BYTES", approx_tokens=21_000, task_id="S-ABRT-2",
                )
        assert (parent2.context_compressor._last_compression_telemetry or {}).get("prepared_summary") is True
        assert events == ["pass_started", "pass_completed", "used", "compaction_failed"]
        assert calls == ["prepared"]
        parent2.close()

    parent.close()
