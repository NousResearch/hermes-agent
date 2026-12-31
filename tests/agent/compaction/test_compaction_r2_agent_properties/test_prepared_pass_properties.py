"""Zero-mock Hypothesis properties: the prepared-compaction pass, its splice and the manual ``/compress`` path."""

# == R2 agent-b: prepared compaction (``compression.prepare_ahead``, agent/compaction/modes/prepared.py) ==
#
# Replaces tests/agent/test_prepared_compaction.py (its tests; the file keeps only the helpers five other files
# import), tests/agent/test_prepared_compaction_after_stop.py and tests/agent/test_prepared_compaction_manual.py.
# Every example builds a real ``AIAgent`` routed to a loopback ``FakeLLMServer`` (``hermes_home.point_to_llm``,
# real config.yaml), its real ``ContextCompressor`` and ``PreparedCompaction``, and a private real SQLite store
# opened with ``open_persistence`` inside its own ``TemporaryDirectory``. The summary is a real aux request on the
# wire; the background pass is the real ``compaction-prepare`` thread. Nothing is patched.
#
# Stand-ins, each at a boundary:
#   * ``Summariser``, the aux responder behind the loopback server (network boundary): it numbers summary requests,
#     can hold the first one (the background pass) server-side until the test releases it, and answers per model
#     (a 404 for a broken summary model) or with a scripted error;
#   * ``_ReadingServer``, a second loopback summariser (network boundary) that streams llama-server
#     ``prompt_progress`` chunks with real delays before its answer;
#   * ``_CliHost``, the real ``CLISessionMixin`` (/undo) on a minimal CLI shell holding the real agent and its
#     history (process/host boundary: the classic CLI object itself needs a terminal);
#   * plugin hooks (``pre_tool_call``, ``transform_llm_output``) registered on the real plugin manager (plugin
#     boundary): they observe the prepared state while a tool runs and land the user's Stop at a chosen point.
# The rest are real-state reads: the compressor's sizes are set on the real instance (as the agent's own model
# probe does), real usage is fed through ``update_from_response``, and a ``sys.setprofile`` observer counts
# window-planning calls without replacing anything.
#
# Properties:
#   P1. ``compression.prepare_ahead`` reaches the compressor through the real loader: absent or truthy gives the
#       agent prepared state, false gives none; the gateway's raw user file (no defaults merged) reads absent as on.
#   P2. A pass never touches the live transcript or compressor: one summary request on the wire, the live
#       compressor's iterative summary and count unchanged, and the candidate covers exactly the window
#       ``compress()`` would plan, its body being what the summariser wrote.
#   P3. Gates: below the band (sized from the trigger, not the window), awaiting real usage, compression off, a
#       background-review fork, a Codex app-server route, server-side compaction, an armed failure cooldown and a
#       benched summary model start no pass and send nothing; a turn-end pass is skipped where the session ends
#       with the turn (cron, subagent, delegated child, one-shot) while a mid-turn pass still runs; ``auto``
#       native compaction defers only on the official Codex subscription.
#   P4. A pass runs under the caller's profile scope: the summary request carries the compression config of the
#       home the caller had bound, for every interleaving of homes.
#   P5. One summary per compaction: a completed or running candidate splices at its own boundary however much
#       the transcript grew past it and wherever the fresh plan cuts (later after growth, earlier when the tail
#       got cheaper); every row after the candidate boundary stays verbatim, in order, as the tail.
#   P6. A changed prefix never splices: a dropped message, a structured edit under the same uid, a pair dropped
#       from history without uids, a moved head and another session each make the compaction summarise inline.
#   P7. The no-LLM prune and archive stubs (tool result bodies and call arguments rewritten in place, inside the
#       window too) and the blank-echo drop keep the candidate.
#   P8. Identity survives a session-store round trip: a pass planned on the live dicts splices into the replayed
#       rows (which carry uids), and a rewound row under a new uid summarises inline.
#   P9. Without a candidate, the compaction waits for a running pass whose window fits and forwards the pass's
#       streamed progress to the compacting host's hook; one summary, written by the pass.
#   P10. The wait ends at the host's deadline (then the compaction summarises inline and the overtaken pass can
#        never publish); a host cancel ends the wait, cancels the pass as host_cancelled and its closed stream ends
#        the pass thread quietly; a session reset during the wait wakes it at once, without waiting for the pass.
#   P11. Prompt reading in the pass extends the host deadline exactly as inline, and the wait follows the live
#        deadline, outliving the one it started with.
#   P12. /undo on a kept agent: a held summary or running pass that covers cut messages is dropped (the stale
#        pass cancelled) at the next hook and a fresh pass splices; an undo that cuts only the tail keeps the
#        candidate, checked at most once per rewind and never again on later hooks.
#   P13. A failed pass backs off further passes without touching the live compressor's cooldown, its last error
#        or the durable cooldown row.
#   P14. A splice leaves the live compressor as the inline call would: the pass's main-model fallback (summary
#        model cleared, the failed model named) and its call telemetry; a later fresh compaction measures itself.
#   P15. The real turn loop: a turn that enters the band starts the pass while its tool batch runs and the turn
#        that crosses the trigger splices it (no second summary); with the flag off the compaction is inline.
#   P16. A stopped turn schedules no turn-end pass, whether the Stop lands during a tool or during the
#        finalizer's cleanup; a completed turn schedules one.
#   P17. Manual ``compress_now``: a plain ``/compress`` splices the prepared summary (or waits for the running
#        pass); ``/compress <focus>`` and ``/compress here N`` write their own.
#   P18. A candidate that would reclaim under half of what the fresh window would and leave the prompt in the
#        prepare band (an early pass, then fast growth) does not splice: the compaction summarises its fresh
#        window inline and lands under the trigger. One that reclaims as little but lands below the band splices.
#   P19. P18 prices rows as the window planner does: stale reasoning keeps a candidate worth splicing only on a
#        route that replays it, not on a strict route that never sends it.
#
# Kept legacy test (see the coordinator report): test_join_counts_only_loopback_sleep_during_silent_prefill needs
# the machine to suspend (or an injected monotonic clock inside ``_PendingPass``) to make ``CompressionClock``
# credit loopback sleep; no configuration or loopback server can produce that.

from __future__ import annotations

import contextlib
import copy
import json
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from agent.compaction.modes import prepared as pc
from hermes_cli.cli_session_mixin import CLISessionMixin
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Text, ToolCall
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_HEALTH = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
# Agent examples cost about a second each; pinned cells are @example rows, a few draws explore around them.
_SLOW = settings(max_examples=2, deadline=None, phases=_PHASES, suppress_health_check=_HEALTH)
_PINNED = settings(max_examples=1, deadline=None, phases=(Phase.explicit,), suppress_health_check=_HEALTH)
_SID = "r2b-session"
_ROW = 1200  # characters per transcript row: 30 rows sit just under a 20K-token trigger
_THRESHOLD = 20_000
_BAND = 19_500
_CHECKPOINT_PROMPT = "summarization agent creating a context checkpoint"
_TITLE_PROMPT = "You name chat sessions"
_HOLD_BACKSTOP = 12.0  # a held summary request answers by itself after this long (bounds a broken wait)


# -- the summary model behind the loopback server -----------------------------------------------------------


class Summariser:
    """The aux responder: numbers summary requests, holds the first (the background pass) on ``hold`` until the
    test releases it, and answers the rest at once. Title requests are answered and not counted."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.hold: threading.Event | None = None
        self.fail_all = False
        self.by_model: dict[str, Any] = {}
        self._lock = threading.Lock()

    def __call__(self, record: dict[str, Any]) -> Any:
        body = record["body"]
        text = json.dumps(body.get("messages"))
        if _CHECKPOINT_PROMPT not in text:
            return Text("A title" if _TITLE_PROMPT in text else "ok")
        with self._lock:
            self.requests.append(body)
            n = len(self.requests)
        scripted = self.by_model.get(str(body.get("model")))
        if scripted is not None:
            return scripted
        if self.fail_all:
            return Error(500, "summariser down")
        if n == 1 and self.hold is not None:
            self.hold.wait(_HOLD_BACKSTOP)
        return Text(f"## Goal\nContinue the work.\n## Progress\nSummary {n} written by request {n}. " + "x" * (7 * n),
                    chunk_chars=24)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self.requests)


# -- fixtures and builders ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def r2b_server() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def r2b_llm(r2b_server: FakeLLMServer, hermes_home: Any, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[FakeLLMServer, Any]]:
    """The isolated home routes the main model and the auto auxiliary route to the loopback server."""
    from agent import auxiliary_client

    r2b_server.reset()
    hermes_home.point_to_llm(r2b_server, extra_config={
        "compression": {"enabled": True, "prepare_ahead": True},
        # The loopback model's window as the summariser sees it (the compressor is sized down per agent).
        "auxiliary": {"compression": {"context_length": 128_000}},
    })
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    auxiliary_client.shutdown_cached_clients()
    yield r2b_server, hermes_home
    auxiliary_client.shutdown_cached_clients()


@contextlib.contextmanager
def _agent(srv: FakeLLMServer, *, sid: str = _SID, seed: list[dict[str, Any]] | None = None, wire: bool = True,
           **kwargs: Any) -> Iterator[tuple[Any, Any, Summariser]]:
    """A real ``AIAgent`` on the loopback server with a private real store; its compressor sized so 30 rows of
    ``_ROW`` characters sit in the prepare band."""
    from run_agent import AIAgent

    summariser = Summariser()
    srv.reset(aux=summariser)
    with tempfile.TemporaryDirectory(prefix="r2b-store-", ignore_cleanup_errors=True) as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        agent = None
        try:
            seed_session(store, sid, "cli")
            for row in seed or []:
                seed_messages(store, sid, row)
            agent = AIAgent(
                base_url=srv.base_url, api_key="sk-fake-test", provider="custom", model=MODEL_ID, quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id=sid,
                persistence=store, session_db=store, **kwargs,
            )
            agent.save_trajectories = False
            if wire:
                _size(agent.context_compressor)
            yield agent, store, summariser
        finally:
            if summariser.hold is not None:
                summariser.hold.set()
            if agent is not None:
                agent.close()
            store.close()


def _size(cc: Any) -> None:
    cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40_960, _THRESHOLD, 2_500
    cc.protect_first_n, cc.protect_last_n = 3, 5


def _usage(cc: Any, tokens: int = _BAND) -> None:
    """The host reports a real reply's usage (this also clears the post-compaction wait for real usage)."""
    cc.update_from_response({"prompt_tokens": tokens, "completion_tokens": 50, "total_tokens": tokens + 50})


def _rows(n: int, tag: str = "m", size: int = _ROW) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}{i} " + "z" * size} for i in range(n)]


def _transcript(n: int = 30, tag: str = "m", *, uids: bool = False) -> list[dict[str, Any]]:
    rows = [{"role": "system", "content": "sys"}, *_rows(n, tag)]
    return [{**row, "message_uid": f"uid-{i}"} for i, row in enumerate(rows)] if uids else rows


def _summary_text(compressed: list[dict[str, Any]]) -> str:
    rows = [m for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(rows) == 1, rows
    return str(rows[0]["content"])


def _start(agent: Any, messages: list[dict[str, Any]], *, origin: str = "tool-batch") -> threading.Thread:
    _usage(agent.context_compressor)
    thread = pc.maybe_prepare(agent, messages, origin=origin)
    assert thread is not None, "in the band with nothing held: a pass starts"
    return thread


def _start_held(agent: Any, messages: list[dict[str, Any]], summariser: Summariser, *,
                origin: str = "tool-batch") -> threading.Thread:
    """Start a pass whose summary request the server holds; returns once that request is on the wire (so the
    held request is the pass's, never a later inline one)."""
    summariser.hold = threading.Event()
    thread = _start(agent, messages, origin=origin) if origin == "tool-batch" else pc.maybe_prepare(
        agent, messages, origin=origin)
    assert thread is not None
    deadline = time.monotonic() + 15
    while summariser.count < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert summariser.count == 1, "the pass's summary request reached the server"
    return thread


def _prepared(agent: Any, messages: list[dict[str, Any]]) -> Any:
    thread = _start(agent, messages)
    thread.join(20)
    assert not thread.is_alive()
    entry = agent.context_compressor.prepared_compaction._entry
    assert entry is not None, "the finished pass published its summary"
    return entry


def _empty(state: pc.PreparedCompaction) -> bool:
    with state._lock:
        return state._entry is None and state._pending is None


@contextlib.contextmanager
def _when_waiting(state: pc.PreparedCompaction, action: Callable[[Any], Any]) -> Iterator[None]:
    """Run ``action(pending)`` on a helper thread the moment a compaction starts waiting on the running pass
    (``_await`` installs the waiting host's hooks on the pass first)."""
    stop = threading.Event()
    pending = state._pending

    def watch() -> None:
        while not stop.wait(0.01):
            if pending is not None and (pending.on_progress is not None or pending.on_reading is not None):
                action(pending)
                return

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(10)


def _compress(cc: Any, messages: list[dict[str, Any]], *, deadline: Any = None, progress: Any = None,
              **kwargs: Any) -> list[dict[str, Any]]:
    """``cc.compress`` under a host's progress and prompt-reading hooks and a backstop deadline (a broken wait
    then ends at the deadline instead of the aux timeout)."""
    from agent.auxiliary_client import aux_progress_hook, aux_stream_deadline
    from agent.local_prompt_progress import prompt_reading_hook

    backstop = time.monotonic() + 25.0
    with (aux_progress_hook(progress or (lambda: None)), prompt_reading_hook(lambda _s: None),
          aux_stream_deadline(deadline or (lambda: backstop))):
        return cc.compress(copy.deepcopy(messages), current_tokens=_THRESHOLD + 1, **kwargs)


def _release(hold: threading.Event) -> Callable[[Any], None]:
    return lambda _pending: hold.set()


# -- P1. the config flag through the real loader -------------------------------------------------------------


@_PINNED
@example(value="absent")
@example(value=True)
@example(value=False)
@example(value="no")
@example(value="yes")
@given(value=st.sampled_from(["absent", True, False, "no", "yes"]))
def test_p1_prepare_ahead_reaches_the_compressor_through_the_loader(r2b_llm, value):
    import hermes_yaml as yaml
    from agent.agent_init import _parse_compression_config
    from hermes_cli.config import DEFAULT_CONFIG

    srv, home = r2b_llm
    cfg = yaml.safe_load(home.config_path.read_text(encoding="utf-8"))
    cfg["compression"].pop("prepare_ahead", None)
    if value != "absent":
        cfg["compression"]["prepare_ahead"] = value
    home.write_config(cfg, merge=False)
    with _agent(srv, wire=False) as (agent, _store, _summariser):
        on = value in ("absent", True, "yes")
        assert (agent.context_compressor.prepared_compaction is not None) is on
        assert DEFAULT_CONFIG["compression"]["prepare_ahead"] is True
        # The gateway reads the user file with no defaults merged: an absent key is still on there.
        assert _parse_compression_config(agent, {}).prepare_ahead is True


# -- P2. a pass leaves the live transcript and compressor untouched --------------------------------------------


@_SLOW
@example(n=30, uids=False)
@example(n=34, uids=True)
@given(n=st.integers(26, 36), uids=st.booleans())
def test_p2_pass_never_touches_the_live_transcript_or_compressor(r2b_llm, n, uids):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        msgs = _transcript(n, uids=uids)
        before = copy.deepcopy(msgs)
        entry = _prepared(agent, msgs)
        assert msgs == before
        assert cc._previous_summary is None and cc.compression_count == 0
        assert cc._last_compression_telemetry is None
        assert summariser.count == 1
        _working, _pruned, start, end = cc._plan_compaction_window(msgs)
        assert (entry.compress_start, entry.compress_end) == (start, end)
        assert "Summary 1 written by request 1." in entry.body
        wire = json.dumps(summariser.requests[0]["messages"])
        assert msgs[start]["content"][:6] in wire and msgs[end - 1]["content"][:6] in wire
        assert f'"{msgs[end]["content"][:8]}' not in wire, "the tail stays out of the pass's prompt"


# -- P3. gates ----------------------------------------------------------------------------------------------

# cell -> (origin, apply(agent, cc)); every cell but the controls starts no pass.
_GATES: dict[str, tuple[str, Callable[[Any, Any], Any]]] = {
    "below-band": ("tool-batch", lambda a, cc: _usage(cc, int(_THRESHOLD * (1 - pc.PREPARE_BAND_RATIO)) - 1)),
    "small-trigger-large-window": ("tool-batch", lambda a, cc: (
        setattr(cc, "context_length", 200_000), setattr(cc, "threshold_tokens", _THRESHOLD), _usage(cc, 1_000))),
    "awaiting-usage": ("tool-batch", lambda a, cc: setattr(cc, "awaiting_real_usage_after_compression", True)),
    "disabled": ("tool-batch", lambda a, cc: setattr(a, "compression_enabled", False)),
    "fork": ("tool-batch", lambda a, cc: setattr(a, "_persist_disabled", True)),
    "app-server": ("tool-batch", lambda a, cc: setattr(a, "api_mode", "codex_app_server")),
    "native": ("tool-batch", lambda a, cc: setattr(a, "codex_responses_native_compaction", True)),
    "cooldown": ("tool-batch", lambda a, cc: setattr(cc, "_summary_failure_cooldown_until", time.monotonic() + 60)),
    "benched": ("tool-batch", lambda a, cc: setattr(cc, "_fallback_compression_streak", 2)),
    "cron": ("turn-end", lambda a, cc: setattr(a, "platform", "cron")),
    "subagent": ("turn-end", lambda a, cc: setattr(a, "platform", "subagent")),
    "delegated-child": ("turn-end", lambda a, cc: setattr(a, "_delegate_depth", 1)),
    "one-shot": ("turn-end", lambda a, cc: setattr(a, "_oneshot_session", True)),
    "codex-official-auto": ("tool-batch", lambda a, cc: _codex(a, "openai-codex", "https://chatgpt.com/backend-api/codex")),
    "control": ("tool-batch", lambda a, cc: None),
    "control-turn-end": ("turn-end", lambda a, cc: None),
}
_PLATFORM_CELLS = ("cron", "subagent", "delegated-child", "one-shot")


def _codex(agent: Any, provider: str, base_url: str) -> None:
    agent.codex_responses_native_compaction = "auto"
    agent.api_mode, agent.provider, agent.base_url, agent.model = "codex_responses", provider, base_url, "gpt-6.3-astra"


@_PINNED
@example(cell="below-band")
@example(cell="small-trigger-large-window")
@example(cell="awaiting-usage")
@example(cell="disabled")
@example(cell="fork")
@example(cell="app-server")
@example(cell="native")
@example(cell="cooldown")
@example(cell="benched")
@example(cell="cron")
@example(cell="subagent")
@example(cell="delegated-child")
@example(cell="one-shot")
@example(cell="codex-official-auto")
@example(cell="control")
@example(cell="control-turn-end")
@given(cell=st.sampled_from(sorted(_GATES)))
def test_p3_gates_start_no_pass_and_send_nothing(r2b_llm, cell):
    srv, _home = r2b_llm
    origin, apply = _GATES[cell]
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        _usage(cc)
        apply(agent, cc)
        assert cc.threshold_tokens == _THRESHOLD
        thread = pc.maybe_prepare(agent, _transcript(), origin=origin)
        if cell.startswith("control"):
            assert thread is not None
            thread.join(20)
            assert summariser.count == 1 and cc.prepared_compaction._entry is not None
            return
        assert thread is None, f"{cell}: no pass"
        assert summariser.count == 0 and _empty(cc.prepared_compaction)
        if cell in _PLATFORM_CELLS:  # the session ends with the turn, but mid-turn passes still run
            mid = pc.maybe_prepare(agent, _transcript(), origin="tool-batch")
            assert mid is not None
            mid.join(20)
            assert summariser.count == 1
        if cell == "codex-official-auto":  # the same auto setting off the subscription prepares a summary
            _codex(agent, "openai", "https://api.openai.com/v1")
            text_pass = pc.maybe_prepare(agent, _transcript(), origin="tool-batch")
            assert text_pass is not None
            text_pass.join(20)


# -- P4. the caller's profile scope rides into the pass --------------------------------------------------------


@_SLOW
@example(order=["a", "b", "a"])
@given(order=st.lists(st.sampled_from(["a", "b", "c"]), min_size=2, max_size=3))
def test_p4_pass_runs_under_the_callers_profile_scope(r2b_llm, tmp_path, order):
    import hermes_yaml as yaml
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    srv, home = r2b_llm
    base = yaml.safe_load(home.config_path.read_text(encoding="utf-8"))
    homes = {}
    for name in sorted(set(order)):
        path = tmp_path / f"profile-{name}"
        path.mkdir(exist_ok=True)
        cfg = copy.deepcopy(base)
        cfg.setdefault("auxiliary", {}).setdefault("compression", {})["extra_body"] = {"r2b_profile": name}
        (path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        homes[name] = path
    seen = []
    with _agent(srv) as (agent, _store, summariser):
        for name in order:
            agent.context_compressor.prepared_compaction.discard("next profile")
            token = set_hermes_home_override(homes[name])
            try:
                thread = _start(agent, _transcript())
            finally:
                reset_hermes_home_override(token)
            thread.join(20)
            seen.append(summariser.requests[-1].get("r2b_profile"))
    assert seen == order


# -- P5. one summary per compaction, the candidate boundary starts the tail -------------------------------------


@_SLOW
@example(running=False, grow=12, cheaper=False)
@example(running=True, grow=12, cheaper=False)
@example(running=False, grow=1, cheaper=True)
@example(running=True, grow=1, cheaper=True)
@given(running=st.booleans(), grow=st.integers(0, 14), cheaper=st.booleans())
def test_p5_candidate_splices_at_its_boundary_wherever_the_fresh_plan_cuts(r2b_llm, running, grow, cheaper):
    from agent.model_metadata import estimate_messages_tokens_rough

    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript(60)
        state = cc.prepared_compaction
        if running:
            thread = _start_held(agent, msgs, summariser)
            window = state._pending.window
        else:
            window = _prepared(agent, msgs)
        later = msgs + _rows(2 * grow, "new")
        if cheaper:  # the tail rows got cheaper since the pass planned (the no-LLM prune): the fresh plan keeps more
            later = [m if i < window.compress_end else {**m, "content": m["content"][:8]} for i, m in enumerate(later)]
        _, _, start, end = cc._plan_compaction_window(later)
        assert start == window.compress_start
        if grow == 12 and not cheaper:
            assert end > window.compress_end
            assert estimate_messages_tokens_rough(later[window.compress_end:end]) > cc.tail_token_budget
        if cheaper:
            assert end <= window.compress_end
        with _when_waiting(state, _release(summariser.hold) if running else (lambda _p: None)):
            compressed = _compress(cc, later)
        if running:
            thread.join(20)
        assert summariser.count == 1, "one summary, written by the pass"
        assert "Summary 1" in _summary_text(compressed)
        kept = later[window.compress_end:]
        tail = compressed[len(compressed) - len(kept):]
        for original, row in zip(kept, tail, strict=True):
            assert original["content"] in str(row["content"]), "rows after the candidate stay verbatim, in order"
        summary_at = [i for i, m in enumerate(compressed) if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
        assert summary_at == [len(compressed) - len(kept) - 1], "the candidate boundary starts the tail"
        assert _empty(state)


# -- P6. a changed prefix never splices -------------------------------------------------------------------------


def _drop_and_reshape(cc: Any, live: list, start: int, offset: int) -> None:
    del live[start + 1 + offset:start + 3 + offset]
    live[start + 1 + offset]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "x"}}]


def _drop_pair_and_regrow(cc: Any, live: list, start: int, offset: int) -> None:
    # Unpersisted history: no uid vouches for it; after regrowth the roles still alternate and line up.
    del live[start + 1 + offset:start + 3 + offset]
    live += _rows(2, "regrown")


_PREFIX_CHANGES: dict[str, tuple[bool, Callable[[Any, list, int, int], Any]]] = {
    "message dropped": (True, _drop_and_reshape),
    "structured edit under the same uid": (True, lambda cc, live, start, off: live[start + 2 + off].update(
        content=[{"type": "input_text", "text": "rewrite"}])),
    "pair dropped from history without uids": (False, _drop_pair_and_regrow),
    "head moved": (True, lambda cc, live, start, off: setattr(cc, "compression_count", 1)),
    "other session": (True, lambda cc, live, start, off: setattr(cc, "_session_id", "another-session")),
}


@_SLOW
@example(change="message dropped", offset=0)
@example(change="structured edit under the same uid", offset=0)
@example(change="pair dropped from history without uids", offset=0)
@example(change="head moved", offset=0)
@example(change="other session", offset=0)
@given(change=st.sampled_from(sorted(_PREFIX_CHANGES)), offset=st.integers(0, 6))
def test_p6_changed_prefix_never_splices(r2b_llm, change, offset):
    srv, _home = r2b_llm
    persisted, apply_change = _PREFIX_CHANGES[change]
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        msgs = _transcript(uids=persisted)
        entry = _prepared(agent, msgs)
        live = copy.deepcopy(msgs)
        apply_change(cc, live, entry.compress_start, min(offset, entry.compress_end - entry.compress_start - 4))
        compressed = _compress(cc, live)
        assert summariser.count == 2, f"{change}: inline summary expected"
        assert "Summary 2" in _summary_text(compressed)
        assert _empty(cc.prepared_compaction)


# -- P7. the prune and the blank-echo drop keep the candidate -----------------------------------------------------


def _tool_rounds(n: int) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(n):  # tool rounds whose result bodies and call arguments the prune rewrites
        msgs += [
            {"role": "user", "content": f"u{i} " + "q" * 400},
            {"role": "assistant", "content": f"a{i}", "tool_calls": [{
                "id": f"c{i}", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "%s"}' % ("p" * 900)},
            }]},
            {"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": f"r{i} " + "r" * 3000},
            {"role": "assistant", "content": f"done {i} " + "d" * 400},
        ]
    return msgs + [{"role": "user", "content": "latest ask"}, {"role": "user", "content": " "},
                   {"role": "assistant", "content": "working on it"}]


@_SLOW
@example(rounds=16, grow=2, stub=False)
@example(rounds=16, grow=4, stub=True)
@given(rounds=st.integers(16, 18), grow=st.integers(2, 4), stub=st.booleans())
def test_p7_prune_and_blank_echo_drop_keep_the_candidate(r2b_llm, rounds, grow, stub):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        msgs = _tool_rounds(rounds)
        working, pruned, _, _ = cc._plan_compaction_window(msgs)
        assert pruned > 0 and len(working) == len(msgs) - 1, "the prune ran and the trailing blank echo was dropped"
        entry = _prepared(agent, msgs)
        live = msgs + _rows(2 * grow, "new", 200)  # a newer user turn: the old echo is no longer trailing, so it stays
        live_working, live_pruned, start, end = cc._plan_compaction_window(live)
        assert len(live_working) == len(live) and live_pruned >= pruned
        assert start == entry.compress_start and end >= entry.compress_end
        if stub:  # archive stubs and the prune rewrite tool bodies and call arguments inside the window in place
            for i in range(entry.compress_start, entry.compress_end):
                if live[i]["role"] == "tool":
                    live[i] = {**live[i], "content": "[Tool output archived]"}
                elif live[i].get("tool_calls"):
                    live[i] = {**live[i], "tool_calls": [
                        {**tc, "function": {**tc["function"], "arguments": "{}"}} for tc in live[i]["tool_calls"]]}
        _compress(cc, live)
        assert summariser.count == 1, "the candidate still splices"


# -- P8. identity across a session-store round trip -----------------------------------------------------------------


@_SLOW
@example(n=20, on_live=True, rewind_at=None)
@example(n=20, on_live=False, rewind_at=6)
@given(n=st.integers(18, 24), on_live=st.booleans(), rewind_at=st.one_of(st.none(), st.integers(2, 8)))
def test_p8_identity_survives_a_store_round_trip_and_catches_a_rewind(r2b_llm, n, on_live, rewind_at):
    srv, _home = r2b_llm
    msgs = _transcript(n)
    msgs = [msgs[0], *[{**m, "content": m["content"][:900]} for m in msgs[1:]]]
    with _agent(srv, seed=[{"role": m["role"], "content": m["content"]} for m in msgs[1:]]) as (
            agent, store, summariser):
        cc = agent.context_compressor
        cc.tail_token_budget = 1_500
        replayed = [msgs[0], *conversation(store, _SID)]
        assert all(m.get("message_uid") for m in replayed[1:]), "the store vouches for every replayed row"
        rewound = rewind_at is not None
        # Planned on the live dicts before their first persist, or on the replayed rows (only those name the
        # rows a rewind replaces).
        entry = _prepared(agent, msgs if on_live and not rewound else replayed)
        live = copy.deepcopy(replayed)
        if rewound:
            idx = entry.compress_start + min(rewind_at, entry.compress_end - entry.compress_start - 1)
            live[idx]["message_uid"] = "a-new-row"
        _compress(cc, live)
        assert summariser.count == (2 if rewound else 1)


# -- P9. the wait forwards the running pass's progress ----------------------------------------------------------------


@_SLOW
@example(grow=0)
@given(grow=st.integers(0, 4))
def test_p9_compaction_waits_for_a_running_pass_and_forwards_its_progress(r2b_llm, grow):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript(60)
        thread = _start_held(agent, msgs, summariser)
        state = cc.prepared_compaction
        compacting = threading.current_thread()
        progress: list[threading.Thread] = []
        with _when_waiting(state, _release(summariser.hold)):
            compressed = _compress(cc, msgs + _rows(2 * grow, "late"),
                                   progress=lambda: progress.append(threading.current_thread()))
        thread.join(20)
        assert summariser.count == 1, "the pass's summary was spliced, no inline call"
        assert "Summary 1" in _summary_text(compressed)
        assert progress and compacting not in progress, "the pass's streamed progress reached the waiting host"
        assert _empty(state)


# -- P10. the wait ends at the deadline, on a host cancel, on a session boundary ------------------------------------


def _quiet_threads() -> tuple[list[Any], Callable[[], None]]:
    """Collect exceptions that reach ``threading.excepthook`` (stdlib hook, restored by the returned callable)."""
    escaped: list[Any] = []
    previous = threading.excepthook
    threading.excepthook = escaped.append
    return escaped, lambda: setattr(threading, "excepthook", previous)


@_PINNED
@example(ending="deadline")
@example(ending="host-cancel")
@example(ending="session-reset")
@given(ending=st.sampled_from(["deadline", "host-cancel", "session-reset"]))
def test_p10_wait_ends_at_the_deadline_on_a_host_cancel_or_a_session_boundary(r2b_llm, ending):
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection

    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript()
        thread = _start_held(agent, msgs, summariser)
        hold = summariser.hold
        state = cc.prepared_compaction
        pending = state._pending
        host_cancel = threading.Event()
        started = time.monotonic()
        # The host deadline: near while the compaction waits on the pass, far once the wait gave up (so the
        # inline summary that follows can run).
        deadline = lambda: started + 0.6 if not pending.cancelled.is_set() else started + 30
        actions = {"deadline": lambda _p: None, "host-cancel": lambda _p: host_cancel.set(),
                   "session-reset": lambda _p: state.discard("session reset")}
        escaped, restore = _quiet_threads()
        try:
            compressed: Any = None
            with _when_waiting(state, actions[ending]), aux_interrupt_protection(cancel_event=host_cancel):
                try:
                    compressed = _compress(cc, msgs, deadline=deadline if ending == "deadline" else None)
                except AuxiliaryExplicitCancellation:
                    assert ending == "host-cancel", "only the host's cancel ends the compaction itself"
            waited = time.monotonic() - started
            assert not hold.is_set() and waited < _HOLD_BACKSTOP - 2, "the wait ended without the pass finishing"
            assert pending.cancelled.is_set(), "the pass nobody can use is told to stop"
            assert pending.cancel_reason == {"deadline": "wait_timeout", "host-cancel": "host_cancelled",
                                             "session-reset": "session_boundary"}[ending]
            assert "Summary 1" not in str(compressed), "the overtaken pass never splices"
            if ending == "host-cancel":
                assert compressed is None, "the host cancelled the compaction: nothing is committed"
                thread.join(8)
                assert not thread.is_alive(), "the closed stream ends the cancelled pass without its answer"
            else:
                assert summariser.count == 2 and "Summary 2" in _summary_text(compressed), "summarised inline"
            hold.set()
            thread.join(20)
            assert not thread.is_alive() and escaped == [], "the cancelled pass ends quietly"
            assert _empty(state), "the overtaken pass cannot publish"
        finally:
            restore()


# -- P11. prompt reading in the pass extends the deadline the wait honours --------------------------------------------


class _ReadingServer:
    """A loopback llama-server stand-in: it reads the prompt for ``chunks`` stretches of ``every`` seconds,
    streaming a ``prompt_progress`` chunk after each, then answers the summary."""

    def __init__(self, every: float, chunks: int) -> None:
        self.every, self.chunks, self.requests = every, chunks, 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
                outer.requests += 1
                with contextlib.suppress(OSError):
                    self._stream()

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def send(payload: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                    self.wfile.flush()

                base = {"id": "r", "object": "chat.completion.chunk", "created": 0, "model": MODEL_ID}
                for k in range(1, outer.chunks + 1):
                    time.sleep(outer.every)  # health: allow HX013 -- the stand-in server's pacing is the slow prompt read under test
                    send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                          "prompt_progress": {"total": 100 * outer.chunks, "cache": 0, "processed": 100 * k,
                                              "time_ms": int(1000 * outer.every * k)}})
                send({**base, "choices": [{"index": 0, "delta": {"role": "assistant",
                      "content": "## Goal\nContinue.\n## Progress\nSummary read slowly."}, "finish_reason": None}]})
                send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@_PINNED
@example(chunks=6)
@given(chunks=st.integers(4, 7))
def test_p11_prompt_reading_in_the_pass_extends_the_deadline_the_wait_honours(r2b_llm, chunks):
    """Each progress chunk arrives before the current deadline and pushes it back by its reading time; the pass
    answers well after the deadline the wait started with."""
    from agent.auxiliary_client import aux_progress_hook, aux_stream_deadline
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.local_prompt_progress import prompt_reading_hook

    srv, _home = r2b_llm
    every, initial = 0.4, 1.0
    reading = _ReadingServer(every=every, chunks=chunks)
    try:
        route = {"compression": {"provider": "custom", "base_url": reading.base_url, "model": MODEL_ID,
                                 "api_key": "sk-fake-test"}}
        with session_auxiliary_scope(route), _agent(srv) as (agent, _store, _summariser):
            cc, msgs = agent.context_compressor, _transcript()
            thread = _start(agent, msgs)
            deadline = [time.monotonic() + initial]
            started_with = deadline[0]
            with (aux_progress_hook(lambda: None), aux_stream_deadline(lambda: deadline[0]),
                  prompt_reading_hook(lambda s: deadline.__setitem__(0, deadline[0] + s))):
                compressed = cc.compress(copy.deepcopy(msgs), current_tokens=_THRESHOLD + 1)
            finished = time.monotonic()
            thread.join(20)
            assert reading.requests == 1, "one summary, written by the pass"
            assert "Summary read slowly" in _summary_text(compressed)
            assert finished > started_with + every, "the extended wait outlived the deadline it started with"
            assert deadline[0] > started_with + every * (chunks - 1), "the pass's prompt reading moved the deadline"
    finally:
        reading.close()


# -- P12. /undo on a kept agent ------------------------------------------------------------------------------------


class _CliHost(CLISessionMixin):
    """Real ``CLISessionMixin`` methods on a minimal CLI shell: the agent is kept across the rewind, no store."""

    def __init__(self, agent: Any, history: list[dict[str, Any]]) -> None:
        self.agent, self.conversation_history, self._session_db, self.session_id = agent, history, None, _SID


def _undo_into(cli: Any, end: int) -> None:
    user_rows = [i for i, m in enumerate(cli.conversation_history) if m["role"] == "user"]
    cli.undo_last(n=sum(1 for i in user_rows if i >= end - 2), prefill=False)


@_SLOW
@example(running=False, grow=7)
@example(running=True, grow=7)
@given(running=st.booleans(), grow=st.integers(6, 9))
def test_p12_undo_into_the_window_replaces_the_held_candidate(r2b_llm, running, grow):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript(uids=True)
        state = cc.prepared_compaction
        if running:
            stale = _start_held(agent, msgs, summariser)
            stale_pending, end = state._pending, state._pending.window.compress_end
        else:
            end = _prepared(agent, msgs).compress_end
        cli = _CliHost(agent, msgs)
        _undo_into(cli, end)
        live = [*cli.conversation_history, *_rows(2 * grow, "after-undo")]
        live = [{**m, "message_uid": m.get("message_uid") or f"new-uid-{i}"} for i, m in enumerate(live)]
        fresh = _start(agent, live)  # the next hook drops the stale candidate and prepares the cut transcript
        if running:
            stale.join(8)
            assert not stale.is_alive() and stale_pending.cancelled.is_set(), "the stale pass was cancelled"
        fresh.join(20)
        passes = summariser.count
        compressed = _compress(cc, live)
        assert summariser.count == passes, "no inline summary"
        assert f"Summary {passes}" in _summary_text(compressed), "the fresh pass's summary spliced"


def _counting_plans(cc: Any) -> tuple[list[int], Callable[[], None]]:
    """Count ``_plan_compaction_window`` calls on this thread with a profiler (nothing is replaced)."""
    code = type(cc)._plan_compaction_window.__code__
    calls: list[int] = []

    def profiler(frame: Any, event: str, _arg: Any) -> None:
        if event == "call" and frame.f_code is code:
            calls.append(1)

    previous = sys.getprofile()
    sys.setprofile(profiler)
    return calls, lambda: sys.setprofile(previous)


@_SLOW
@example(hooks=2)
@given(hooks=st.integers(2, 4))
def test_p12_undo_that_cuts_only_the_tail_keeps_the_candidate_and_later_hooks_do_not_replan(r2b_llm, hooks):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript()
        first = _prepared(agent, msgs)
        _CliHost(agent, msgs).undo_last(n=1, prefill=False)
        live = msgs[:-2]
        per_hook = []
        plans, stop = _counting_plans(cc)
        try:
            for _ in range(hooks):
                before = len(plans)
                assert pc.maybe_prepare(agent, live, origin="tool-batch") is None
                per_hook.append(len(plans) - before)
        finally:
            stop()
        assert per_hook[0] <= 1 and not any(per_hook[1:]), f"one check per rewind, none on later hooks: {per_hook}"
        assert cc.prepared_compaction._entry is first and summariser.count == 1


# -- P13. a failed pass backs off without touching live failure state ---------------------------------------------------


@_PINNED
@example(retries=1)
@example(retries=3)
@given(retries=st.integers(1, 3))
def test_p13_failed_pass_backs_off_without_touching_live_failure_state(r2b_llm, retries):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, store, summariser):
        cc, msgs = agent.context_compressor, _transcript()
        summariser.fail_all = True
        _start(agent, msgs).join(20)
        sent = summariser.count
        assert sent >= 1 and cc.prepared_compaction._entry is None
        assert cc._summary_failure_cooldown_until == 0.0 and cc._last_summary_error is None
        assert store.messages.read_compression_cooldown(_SID, time.time()) is None
        for _ in range(retries):
            _usage(cc)
            assert pc.maybe_prepare(agent, msgs, origin="tool-batch") is None, "backs off"
        assert summariser.count == sent


# -- P14. a splice carries the pass's main-model fallback and call telemetry ------------------------------------------


@_PINNED
@example(broken="broken-summary")
@given(broken=st.sampled_from(["broken-summary"]))
def test_p14_splice_carries_the_passs_main_model_fallback_and_telemetry(r2b_llm, broken):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript()
        cc.summary_model = broken  # the configured summary model is broken on the server
        summariser.by_model[broken] = Error(404, f"model not found: {broken}")
        entry = _prepared(agent, msgs)
        models = [r["model"] for r in summariser.requests]
        assert models[0] == broken and models[-1] == MODEL_ID, f"both models were asked in the pass: {models}"
        assert cc._last_compression_telemetry is None and cc.summary_model == broken
        _compress(cc, msgs)
        assert cc.summary_model == "", "later compactions go straight to the main model, as inline"
        assert cc._last_aux_model_failure_model == broken
        telemetry = cc._last_compression_telemetry
        assert telemetry["prepared_summary"] is True and telemetry["fallback_used"] is True
        assert telemetry["aux_model"] and telemetry["aux_call_duration_ms"] is not None
        assert telemetry["method"] == "aux_fallback_main"
        assert telemetry["summary_output_chars"] == len(entry.body)
        # A later fresh request discards the pending body and measures its own inline result.
        pending = _prepared(agent, msgs)
        _compress(cc, msgs, fresh_summary=True)
        assert not cc._last_compression_telemetry["prepared_summary"]
        assert cc._last_compression_telemetry["summary_output_chars"] == len(cc._previous_summary)
        assert len(cc._previous_summary) != len(pending.body)


# -- P15. the real turn loop --------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _plugin_hook(name: str, callback: Callable[..., Any]) -> Iterator[None]:
    """Register ``callback`` as the only ``name`` plugin hook for the block."""
    from hermes_cli import plugins

    hooks = plugins.get_plugin_manager()._hooks
    previous = hooks.get(name)
    hooks[name] = [callback]
    try:
        yield
    finally:
        if previous is None:
            hooks.pop(name, None)
        else:
            hooks[name] = previous


def _tokens_by_turn(srv: FakeLLMServer, counts: list[int]) -> None:
    """Report ``counts[i]`` as the prompt size of the i-th main request (aux requests report 100)."""
    seen = [0]

    def tokens(body: dict[str, Any]) -> int:
        if not body.get("tools"):
            return 100
        seen[0] += 1
        return counts[min(seen[0], len(counts)) - 1]

    srv.prompt_tokens_fn = tokens


_TODO = ("todo", {"todos": [{"id": "1", "content": "keep going", "status": "in_progress"}]})


@_PINNED
@example(prepare_ahead=True)
@example(prepare_ahead=False)
@given(prepare_ahead=st.booleans())
def test_p15_turn_that_crosses_the_trigger_splices_the_summary_prepared_during_its_tools(r2b_llm, prepare_ahead):
    srv, home = r2b_llm
    home.write_config({"compression": {"prepare_ahead": prepare_ahead}})
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        assert (cc.prepared_compaction is not None) is prepare_ahead
        band_floor = int(_THRESHOLD * (1 - pc.PREPARE_BAND_RATIO))
        srv.push(ToolCall(*_TODO), ToolCall(*_TODO), Text("done"))
        _tokens_by_turn(srv, [band_floor + 1_000, _THRESHOLD + 1_000, 6_000])
        pass_during_tool: list[bool] = []
        hold = summariser.hold = threading.Event()  # the pass's summary answers only once a tool runs

        def tool_started(**_kw: Any) -> None:
            state = cc.prepared_compaction
            pass_during_tool.append(state is not None and state._pending is not None)
            hold.set()
            deadline = time.monotonic() + 15
            while state is not None and state._pending is not None and time.monotonic() < deadline:
                time.sleep(0.02)  # the pass overlaps the tool

        with _plugin_hook("pre_tool_call", tool_started):
            result = agent.run_conversation("continue", conversation_history=_rows(30))
        assert result["completed"] is True and result["final_response"] == "done"
        assert len([m for m in result["messages"] if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]) == 1
        assert pass_during_tool == [prepare_ahead, False]
        assert summariser.count == 1, "one summary call: on the pass with the flag, inline without"
        assert bool(cc._last_compression_telemetry.get("prepared_summary")) is prepare_ahead


# -- P16. a stopped turn schedules no turn-end pass ---------------------------------------------------------------------


@_PINNED
@example(stop_at="tool")
@example(stop_at="finalizer")
@example(stop_at=None)
@given(stop_at=st.sampled_from(["tool", "finalizer", None]))
def test_p16_turn_end_pass_is_scheduled_only_when_the_turn_was_not_stopped(r2b_llm, stop_at):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        srv.push(ToolCall(*_TODO), Text("done"))
        _tokens_by_turn(srv, [_BAND, _BAND])

        def tool_started(**_kw: Any) -> None:
            # The mid-turn pass (started before this tool) finishes and is set aside, so the turn end finds
            # nothing held and would start a fresh pass unless the Stop forbids it.
            state = cc.prepared_compaction
            deadline = time.monotonic() + 15
            while state._pending is not None and time.monotonic() < deadline:
                time.sleep(0.02)
            state.discard("set aside by the test")
            if stop_at == "tool":
                agent.interrupt("stop")  # the user's Stop lands while the tool runs

        def finalizer(**_kw: Any) -> None:
            if stop_at == "finalizer":
                agent.interrupt(hard_cancel=True)  # the Stop lands after the loop, while the finalizer cleans up

        with _plugin_hook("pre_tool_call", tool_started), _plugin_hook("transform_llm_output", finalizer):
            result = agent.run_conversation("continue", conversation_history=_rows(30))
        mid_turn = summariser.count
        time.sleep(0.3)  # health: allow HX013 -- negative check: a wrongly scheduled turn-end pass gets time to start
        state = cc.prepared_compaction
        with state._lock:
            pending = state._pending
        if pending is not None:
            pending.done.wait(20)
        assert bool(result.get("interrupted", False)) is (stop_at == "tool")
        turn_end = summariser.count - 1  # the first summary request is the mid-turn pass
        assert mid_turn >= 1
        assert turn_end == (1 if stop_at is None else 0), f"stop_at={stop_at}"


# -- P17. manual compress_now splices the prepared summary unless it asks for its own ---------------------------------


@_PINNED
@example(args="", running=False)
@example(args="", running=True)
@example(args="keep the codenames", running=False)
@example(args="here 1", running=False)
@given(args=st.sampled_from(["", "keep the codenames", "here 1"]), running=st.booleans())
def test_p17_plain_manual_compress_splices_the_prepared_summary(r2b_llm, args, running):
    from agent.compaction.modes.manual import compress_now, parse_compress_args
    from tests.agent.test_compaction_offload import _transcript as offload_transcript

    srv, _home = r2b_llm
    fresh = bool(args)
    with _agent(srv, sid="r2b-manual", seed=offload_transcript()[1:], wire=False) as (agent, store, summariser):
        agent._compression_feasibility_checked = True
        cc = agent.context_compressor
        history = conversation(store, "r2b-manual")
        _usage(cc, cc.threshold_tokens - 1)
        if running:
            thread = _start_held(agent, history, summariser, origin="turn-end")
        else:
            thread = pc.maybe_prepare(agent, history, origin="turn-end")
        assert thread is not None
        state = cc.prepared_compaction
        if not running:
            thread.join(20)
            assert state._entry is not None
        with _when_waiting(state, _release(summariser.hold) if running else (lambda _p: None)):
            from agent.auxiliary_client import aux_progress_hook

            with aux_progress_hook(lambda: None):
                result = compress_now(agent, history, parse_compress_args(args), system_message="")
        thread.join(20)
        assert result.committed
        summary = next(str(m["content"]) for m in result.after_messages if "## Goal" in str(m.get("content")))
        assert summariser.count == (2 if fresh else 1)
        assert ("Summary 2" if fresh else "Summary 1") in summary
        assert _empty(state)


# -- P18. an undersized candidate is summarised inline ----------------------------------------------------------


@_SLOW
@example(grow=60)
@given(grow=st.integers(50, 70))
def test_p18_undersized_candidate_is_dropped_and_the_fresh_window_summarised(r2b_llm, grow):
    from agent.model_metadata import estimate_messages_tokens_rough

    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript(26)
        entry = _prepared(agent, msgs)
        later = msgs + _rows(grow, "new")
        assert pc._no_shrink(entry, later, entry.compress_start) is None, "the summary alone would shrink its window"
        _, _, start, end = cc._plan_compaction_window(later)
        assert start == entry.compress_start and end > entry.compress_end
        compressed = _compress(cc, later)
        assert summariser.count == 2, "the candidate is dropped and the compaction writes its own summary"
        assert "Summary 2" in _summary_text(compressed)
        assert estimate_messages_tokens_rough(compressed) < _THRESHOLD
        assert _empty(cc.prepared_compaction)


@_SLOW
@example(grow=40)
@given(grow=st.integers(36, 44))
def test_p18_candidate_that_lands_below_the_band_splices_however_little_it_reclaims(r2b_llm, grow):
    from agent.model_metadata import estimate_messages_tokens_rough

    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc, msgs = agent.context_compressor, _transcript(60)
        entry = _prepared(agent, msgs)
        later = msgs + _rows(grow, "new")
        _, _, start, end = cc._plan_compaction_window(later)
        summary = estimate_messages_tokens_rough([{"role": "user", "content": entry.summary}])
        reclaimed = estimate_messages_tokens_rough(later[start:entry.compress_end]) - summary
        assert reclaimed < (estimate_messages_tokens_rough(later[start:end]) - summary) / 2
        assert _THRESHOLD - reclaimed < _THRESHOLD * (1 - pc.PREPARE_BAND_RATIO)
        compressed = _compress(cc, later)
        assert summariser.count == 1, "the ready summary is used"
        assert "Summary 1" in _summary_text(compressed)


# -- P19. stale reasoning sizes the candidate only where the route replays it -----------------------------------

_ROUTES = {
    "strict": ("custom", "gpt-oss-120b", "https://api.groq.com/openai/v1"),
    "replays": ("openrouter", "deepseek/deepseek-r1", "https://openrouter.ai/api/v1"),
}


@_PINNED
@example(route="strict")
@example(route="replays")
@given(route=st.sampled_from(sorted(_ROUTES)))
def test_p19_stale_reasoning_sizes_the_candidate_as_the_planner_prices_it(r2b_llm, route):
    srv, _home = r2b_llm
    with _agent(srv) as (agent, _store, summariser):
        cc = agent.context_compressor
        msgs = [{**m, "reasoning_content": "r" * 12_000} if m["role"] == "assistant" else m for m in _transcript(26)]
        entry = _prepared(agent, msgs)
        later = msgs + _rows(24, "new")
        # Only the splice decision runs on this route: nothing is sent to it.
        cc.provider, cc.model, cc.base_url = _ROUTES[route]
        cc.api_mode = "chat_completions"
        _, _, start, end = cc._plan_compaction_window(later)
        assert start == entry.compress_start and end > entry.compress_end
        taken = cc._take_prepared_summary(
            later, start, end, fresh=False, provider_context=False, prompt_tokens=60_000, unpruned=later,
        )
        assert (taken is not None) == (route == "replays")
        assert summariser.count == 1
