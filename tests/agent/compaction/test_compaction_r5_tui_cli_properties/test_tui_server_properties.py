"""TUI / Desktop server compaction owners (busy claim, cache-edge reaper, status re-tagging, compute-host
compress acks), driven through the real ``tui_gateway.server`` registry with generated inputs.

What runs for real (no ``unittest.mock``, no patched production function, no source reading):

* the session registry (``server._init_session`` / ``_close_session_by_id``), the RPC table
  (``server._methods`` / ``server.handle_request``) and the event stream: every emitted event is read off a
  real ``StdioTransport`` bound as the session's ``transport`` (the frame ``write_json`` routes to that
  session), never a replaced ``_emit``;
* a manual ``session.compress`` on a real ``AIAgent`` whose summary and replies come from a loopback
  ``FakeLLMServer``: the busy claim, Stop, the 4009 refusals, the busy-input demotion and the queued drain
  through the real ``_run_prompt_submit``;
* ``_session_compression_in_flight`` against a real profile ``state.db`` (held lock row, and a store whose
  lock table page is corrupt);
* the cache-edge owners: ``_cache_expiry_tick`` offloading through the real
  ``agent.compaction.stubs.offload_cold_history`` on a real ``ContextCompressor`` bound to a real store,
  ``_compact_then_close`` and ``_enforce_session_cap`` with the cap read from a real ``config.yaml``
  (``max_live_sessions``) and reapability decided by the real predicate (a detached transport);
* ``_agent_status_update`` / ``_status_update`` with the real presentation gate (the agent's notification
  config snapshot) and the real compaction-progress marks;
* the compute-host compress routes (``session.compress``, ``slash.exec``, ``command.dispatch``) with turn
  isolation read from ``dashboard.turn_isolation``, the waiter/late-ack handoff of a real ``HostSupervisor``,
  the late-ack adopter and the outcome notice.

Stand-ins, each at a boundary the property does not judge:

* ``Summarizer`` / ``Edge`` (imported from the prior-art lifecycle suite): the agent's ``_compress_context``
  is the summarizer (LLM) boundary and ``claim_edge`` answers the generated cache-edge action.
* ``FakeLLMServer``: the provider, on loopback.
* ``HostChild``: ``HostSupervisor._send_frame`` / ``start`` on one instance are the compute-host child
  process, installed in the server's module-level supervisor slot. A *silent* child raises ``queue.Empty``
  from the send, which is what the waiter's own ``get`` raises once the whole wait budget (>= 120 s of wall
  clock) passed with no reply; a *raced* child delivers its ack and then lets the budget run out, the
  interleaving where the ack lands between the timeout and the waiter retiring its queue.
* ``Offloader``: a ``Summarizer`` carrying a seeded cache-clock event (the provider cache's recorded window,
  cold or warm) and an optional hook on its ``compression_enabled`` read, the first thing the prune reads
  after the owner's snapshot: a concurrent history edit landing mid-prune.
* Late-control registrations older than the 30-minute TTL are seeded into ``_late_control_handlers`` with an
  aged monotonic stamp instead of waiting half an hour.
* ``_Rewording``: a plugin context engine's automatic-status hook.

Legacy behaviours replaced: tests/tui_gateway/test_busy_compression_demotion.py (fail-open in-flight check,
queued drain forced to queue, the manual-compress busy flow), test_cache_expiry_compactor.py (offload,
compact-then-close, cap excess and disable, edit during offload, reaper close behind busy slots),
test_compaction_status.py (progress re-tag, warnings keep lifecycle, manual compacting text) and
test_compute_host_late_compress_ack.py (TTL and cap, pending + late adoption, late error, slash route, ack
racing the timeout, outcome notice mapping).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, assume, example, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.prompt_cache_clock import CacheEvent, _route_key
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from session_rules.turns import is_compaction_summary_message
from tests.agent.compaction.test_tui_cli_compaction_lifecycle_properties import (
    SUMMARY, Summarizer, _config_home, _drain, _live_sessions,
)
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_seed import seed_session
from tui_gateway import host_supervisor as hs
from tui_gateway import server
from tui_gateway.transport import StdioTransport

_PHASES = [Phase.explicit, Phase.reuse, Phase.generate]
_HC = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]


def _slow(n: int) -> settings:
    return settings(max_examples=n, deadline=None, phases=_PHASES, suppress_health_check=_HC)


class Wire:
    """The client end of a session's event stream: a real ``StdioTransport`` writing into a buffer."""

    def __init__(self) -> None:
        self.buf = io.StringIO()
        self.transport = StdioTransport(lambda: self.buf, threading.Lock())

    def events(self, kind: str | None = None) -> list[tuple[str, Any]]:
        frames = [json.loads(line) for line in self.buf.getvalue().splitlines()]
        return [(f["params"]["type"], f["params"].get("payload")) for f in frames
                if f.get("method") == "event" and kind in (None, f["params"]["type"])]

    def payloads(self, kind: str) -> list[Any]:
        return [payload for _kind, payload in self.events(kind)]


def _until(pred, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline, "timed out waiting for the server"
        time.sleep(0.02)


def _rows(exchanges: int, chars: int = 40) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for i in range(exchanges):
        rows += [{"role": "user", "content": f"question {i} " + "q" * chars},
                 {"role": "assistant", "content": f"answer {i} " + "a" * chars}]
    return rows


# ── compaction status re-tagging ───────────────────────────────────────────────────────────────────

class _Rewording:
    def get_automatic_compaction_status_message(self, *, phase, default_message, **context):
        return f"LCM is folding older turns ({phase})"


_N = st.integers(min_value=1, max_value=5_000_000)


@st.composite
def _progress_line(draw):
    from agent.compaction import conversation_compression as cc
    from agent.context_engine import automatic_compaction_status_message

    defaults = {
        "pre_api": lambda: cc.PRE_API_COMPRESSION_STATUS_TEMPLATE.format(tokens=draw(_N)),
        "preflight": lambda: cc.PREFLIGHT_COMPRESSION_STATUS_TEMPLATE.format(tokens=draw(_N), threshold=draw(_N)),
        "idle": lambda: cc.IDLE_COMPACTION_STATUS_TEMPLATE.format(idle_seconds=draw(_N), tokens=draw(_N)),
        "compress": lambda: cc.COMPACTION_STATUS,
    }
    raw = {"raw": cc.COMPACTION_STATUS, "heartbeat": cc.COMPACTION_HEARTBEAT_STATUS}
    phase = draw(st.sampled_from([*raw, *defaults]))
    if phase in raw:
        return raw[phase]
    engine = draw(st.sampled_from([object(), _Rewording()]))
    return automatic_compaction_status_message(engine, phase=phase, default_message=defaults[phase]())


@st.composite
def _warning_line(draw):
    from agent.compaction import conversation_compression as cc
    from gateway.warning_notifications import DiagnosticText

    builders = [
        lambda: ("⚠ Configured auxiliary compression provider 'nous' is unavailable, so older messages in long "
                 "chats will be cut without a summary. Sign in to that provider again, or change "
                 "auxiliary.compression in your config."),
        lambda: f"⚠️  Session compressed {draw(_N)} times — accuracy may degrade. Consider /new to start fresh.",
        lambda: cc.COMPRESSION_REFUSED_WOULD_GROW_WARNING,
        lambda: cc.CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE.format(
            tokens=draw(_N), threshold=draw(_N), reason=f"cooldown:{draw(_N)}"),
        lambda: DiagnosticText(cc.COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE.format(before=draw(_N), after=draw(_N))),
        lambda: DiagnosticText(cc.COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE.format(
            new_ctx=draw(_N), old_ctx=draw(_N))),
    ]
    return draw(st.sampled_from(builders))()


@settings(max_examples=15, deadline=None)
@given(lines=st.lists(st.one_of(_progress_line().map(lambda t: ("p", t)), _warning_line().map(lambda t: ("w", t))),
                      min_size=1, max_size=8),
       suppress=st.booleans(), manual=st.integers(min_value=0, max_value=100_000))
def test_only_marked_progress_lines_are_retagged_compacting(lines, suppress, manual):
    """A lifecycle line its producer marked as compaction progress (any template, any engine wording) reaches
    the client as ``compacting`` with its text intact; a warning that only mentions compression keeps
    ``lifecycle`` (or is dropped when the agent's notification snapshot suppresses warnings). A manual
    compaction's own ``compacting`` edge keeps its kind and spinner text."""
    from agent.compaction.ui.display import manual_compacting_status

    agent = Summarizer(f"status-{uuid.uuid4().hex[:8]}")
    agent._notification_config = {"display": {"suppress_warning_notifications": suppress}}
    wire = Wire()
    with _live_sessions((agent, [], None)) as [(sid, session)]:
        session["transport"] = wire.transport
        for _tag, line in lines:
            server._agent_status_update(sid, "lifecycle", line)
        status = manual_compacting_status(manual, timestamp=0.0)
        server._status_update(sid, status["kind"], status["text"])
        got = wire.payloads("status.update")
    progress = [{"kind": "compacting", "text": str(line)} for tag, line in lines if tag == "p"]
    assert [p for p in got[:-1] if p["kind"] == "compacting"] == progress
    warned = [p for p in got[:-1] if p["kind"] != "compacting"]
    assert all(p["kind"] == "lifecycle" for p in warned)
    if not suppress:
        assert warned == [{"kind": "lifecycle", "text": str(line)} for tag, line in lines if tag == "w"]
    assert got[-1] == {"kind": "compacting", "text": f"⠋ compressing {manual} messages…"}


# ── compression in flight: the store check fails open ──────────────────────────────────────────────

def _corrupt_table(db: Path, table: str) -> None:
    """Overwrite *table*'s root b-tree page: the store still opens, every read of that table fails."""
    with contextlib.closing(sqlite3.connect(db)) as con:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        (root,) = con.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (table,)).fetchone()
        (size,) = con.execute("PRAGMA page_size").fetchone()
    with open(db, "r+b") as fh:
        fh.seek((root - 1) * size)
        fh.write(b"\xff" * size)


@_slow(4)
@given(holder=st.sampled_from(["pid=1", "pid=77:tid=3", "remote-compressor"]), broken=st.booleans())
@example(holder="pid=1", broken=True)
def test_in_flight_check_reads_the_profile_store_and_fails_open_when_it_breaks(holder, broken):
    """A held lock row in the session's own profile store demotes busy input; a store whose lock table
    cannot be read fails OPEN (no demotion): compression protection is best-effort, unlike ownership."""
    with tempfile.TemporaryDirectory(prefix="hyp-r5b-profile-") as home:
        key = f"k-{uuid.uuid4().hex[:10]}"
        store = open_persistence(profile_scope(home=Path(home)), eager=True)
        try:
            seed_session(store, key, "tui")
            assert store.coordination.try_acquire_compression_lock(session_id=key, holder=holder)
        finally:
            store.close()
        if broken:
            _corrupt_table(Path(home, "state.db"), "compression_locks")
        session = {"agent": None, "session_key": key, "profile_home": home}
        assert server._session_compression_in_flight(session) is (not broken)


# ── a manual /compress holds the session busy ──────────────────────────────────────────────────────

_SUMMARY_REPLY = "## Goal\nKeep answering numbered questions.\n## Progress\nEarlier ones answered."


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def llm_home(llm, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return llm


@_slow(2)
@given(mode=st.sampled_from(["interrupt", "steer", "queue"]), exchanges=st.integers(min_value=8, max_value=11),
       text=st.text(alphabet="abcdefgh ", min_size=1, max_size=20).map(str.strip).filter(bool))
@example(mode="interrupt", exchanges=8, text="question")
def test_a_prompt_sent_during_manual_compress_queues_and_its_reply_lands_after_the_summary(llm_home, mode,
                                                                                         exchanges, text):
    """While ``session.compress`` waits on its summary the session stays busy: Stop neither releases the
    claim nor interrupts the agent, a second /compress, ``tools.configure`` and the slash core answer busy
    naming /compress (never Stop), ``--aggressive`` is answered without claiming, and a prompt in any busy
    mode queues. It drains after the compaction commits, so its reply follows the summary; Desktop sees the
    busy edge open and close."""
    import agent.compaction.modes.manual as ccm

    llm = llm_home
    gate, entered = threading.Event(), threading.Event()

    def summarize(_request):
        entered.set()
        assert gate.wait(30)
        return Text(_SUMMARY_REPLY)

    llm.reset(aux=summarize, default_text="REPLY")
    home = Path(os.environ["HERMES_HOME"])
    write_hermes_home(home, llm.base_url)
    key = f"busy-{uuid.uuid4().hex[:10]}"
    store = open_persistence(profile_scope(home=home))
    seed_session(store, key, "tui")
    agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    session_id=key, persistence=store)
    history = _rows(exchanges, chars=1_500)
    wire, out = Wire(), {}
    try:
        with _live_sessions((agent, history, None)) as [(sid, session)]:
            session["transport"] = wire.transport
            rpc = threading.Thread(target=lambda: out.update(
                first=server._methods["session.compress"]("r1", {"session_id": sid})))
            rpc.start()
            try:
                assert entered.wait(20)
                server._interrupt_session_turn(sid, session)  # Stop
                assert session["running"] is True and session.get("_manual_compress_active")
                assert not agent._interrupt_requested
                for refused in (server._methods["session.compress"]("r3", {"session_id": sid})["error"],
                                server._methods["tools.configure"]("r4", {"session_id": sid})["error"]):
                    assert refused["code"] == 4009
                    assert "/compress" in refused["message"] and "Stop" not in refused["message"]
                with pytest.raises(server.CompressionBusy):
                    server._compress_live_with_feedback(sid, session, agent, "", snapshot_kwargs=True)
                aggressive = server._compress_live_with_feedback(sid, session, agent, "--aggressive",
                                                                 snapshot_kwargs=True)
                assert aggressive == ccm.AGGRESSIVE_UNSUPPORTED and session["running"] is True
                assert len(llm.aux_requests()) == 1 and llm.main_requests() == []
                with _config_home({"display": {"busy_input_mode": mode}}):
                    resp = server._handle_busy_submit("r2", sid, session, text, None)
                assert resp["result"]["status"] == "queued"
            finally:
                gate.set()
                rpc.join(30)
            first = out["first"]["result"]
            assert first["status"] == "compressed" and not first["summary"]["noop"]
            _until(lambda: not session["running"] and session["history"][-1].get("content") == "REPLY")
            after = session["history"]
            assert any(is_compaction_summary_message(m) for m in after[:-2])  # the summary precedes the reply
            assert after[-2] == {**after[-2], "role": "user", "content": text}
            [turn] = llm.main_requests()  # the drained turn was sent on the compacted history
            assert len(turn["messages"]) < len(history)
            infos = wire.payloads("session.info")
            assert infos[0]["running"] is True and infos[-1]["running"] is False
    finally:
        store.close()


# ── cache-edge owners: offload, release compaction, the session cap ────────────────────────────────

_ROUTE = ("anthropic", "https://api.anthropic.com", "claude-test")


class Offloader(Summarizer):
    """A ``Summarizer`` over a real ``ContextCompressor`` bound to a real store, with a seeded cache window."""

    during_prune = None

    def __init__(self, session_id: str, store: Any, *, cold: bool) -> None:
        super().__init__(session_id, action="offload")
        compressor = ContextCompressor(model=_ROUTE[2], quiet_mode=True, protect_first_n=0, protect_last_n=4,
                                       config_context_length=200_000)
        compressor.bind_session_state(session_db=store, session_id=session_id, persistence=store)
        self.context_compressor = compressor
        self.provider, self.base_url, self.model = _ROUTE
        route, now = _route_key(*_ROUTE), time.time()
        end = now - 300 if cold else now + 300
        self._prompt_cache_clock = CacheEvent(
            route=route, destination=route, route_class="anthropic_native", requested_ttl="5m", sent_at=end - 300,
            read_tokens=100, write_tokens=0, tier="5m", confidence="proven", reason="response",
            guaranteed_until=None if cold else end, estimated_until=end, session_id=session_id)
        self._prompt_cache_compression_mark, self._prompt_cache_clock_restored = 0, True

    @property
    def compression_enabled(self) -> bool:
        hook, self.during_prune = self.during_prune, None
        if hook is not None:
            hook()
        return self._enabled

    @compression_enabled.setter
    def compression_enabled(self, value: bool) -> None:
        self._enabled = value


def _tool_rounds(sizes: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{"role": "user", "content": "inspect the repo"}]
    for i, size in enumerate(sizes):
        cid = f"call_{i}"
        rows += [{"role": "assistant", "content": "", "tool_calls": [
                     {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": '{"cmd":"ls"}'}}]},
                 {"role": "tool", "tool_call_id": cid, "content": chr(65 + i % 26) * size if size else "ok"}]
    return [*rows, {"role": "user", "content": "thanks"}, {"role": "assistant", "content": "done"}]


def _archived(stub: str) -> str:
    return Path(stub.rsplit("full result: ", 1)[1].strip().replace("~", str(Path.home()), 1)).read_text("utf-8")


@_slow(6)
@given(sizes=st.lists(st.sampled_from([0, 0, 2_000, 24_000]), min_size=3, max_size=9), cold=st.booleans(),
       edit=st.booleans())
@example(sizes=[24_000] * 5 + [0] * 3, cold=True, edit=False)  # commits
@example(sizes=[24_000] * 5 + [0] * 3, cold=True, edit=True)  # an edit mid-prune wins
@example(sizes=[24_000] * 5 + [0] * 3, cold=False, edit=False)  # still warm: untouched
@example(sizes=[2_000, 0, 0], cold=True, edit=False)  # nothing worth offloading
def test_offload_ticker_stubs_old_tool_output_through_the_real_cold_prune(sizes, cold, edit):
    """A chat whose edge answers ``offload`` is never summarised: the real cold prune replaces old tool output
    with stubs naming byte-exact archives (row count kept), under the next ``history_version``, only when
    the cache is cold and something was worth it. A history edit landing during the prune wins over the
    stale result, and the busy claim is always released."""
    with tempfile.TemporaryDirectory(prefix="hyp-r5b-store-") as root, _config_home({}):
        key = f"off-{uuid.uuid4().hex[:10]}"
        store = open_persistence(profile_scope(home=Path(root)), eager=True)
        try:
            seed_session(store, key, "tui")
            agent = Offloader(key, store, cold=cold)
            history = _tool_rounds(sizes)
            with _live_sessions((agent, history, None)) as [(_sid, session)]:
                edited = [{"role": "user", "content": "edited meanwhile"}]

                def edit_now():
                    with session["history_lock"]:
                        session["history"], session["history_version"] = edited, session["history_version"] + 1

                agent.during_prune = edit_now if edit else None
                version = session["history_version"]
                _drain(server._cache_expiry_tick())
                assert agent.calls == [] and agent._prompt_cache_warmer.claims == [False]
                assert session["running"] is False
                if edit:
                    assert session["history"] is edited and session["history_version"] == version + 1
                    return
                after, changed = session["history"], session["history_version"] != version
                assert session["history_version"] in (version, version + 1)
                assert changed is (after != history)
                if not cold:
                    assert not changed
                if cold and sum(s >= 24_000 for s in sizes[:-2]) >= 4:
                    assert changed
                assert len(after) == len(history)
                for old, new in zip(history, after):
                    if old != new:
                        assert old["role"] == "tool" and _archived(new["content"]) == old["content"]
        finally:
            store.close()


def _detached(live) -> None:
    for i, (_sid, session) in enumerate(live):
        session["transport"] = server._detached_ws_transport  # the client left: reapable
        session["last_active"] = float(i)


@_slow(6)
@given(queued=st.booleans(), action=st.sampled_from(["compact", "compact", None]))
@example(queued=True, action="compact")
def test_a_reaper_release_compacts_a_due_chat_before_closing_it(queued, action):
    """The idle reaper's close of a chat whose edge is due at release claims it as a release, compacts it with
    the ``cache_expiry`` trigger and closes it afterwards through the real funnel. A chat whose ticker job is
    still queued behind busy workers is closed after that job, which keeps its own (non-release) claim."""
    agent = Summarizer(f"rel-{uuid.uuid4().hex[:10]}", action=action)
    with _live_sessions((agent, _rows(3), None)) as live:
        _detached(live)
        [(sid, session)] = live
        gate = threading.Event()
        held = [server._cache_expiry_submit(gate.wait, 10) for _ in range(server._CACHE_EXPIRY_CONCURRENCY)] \
            if queued else []
        ticked: list = []
        try:
            ticked = server._cache_expiry_tick() if queued else []
            release = server._compact_then_close(sid, session, end_reason="idle_timeout")
            assert sid in server._sessions and agent.calls == []  # nothing closed or compacted yet
        finally:
            gate.set()
        _drain([*held, *ticked, *([release] if release is not None else [])])
        if action is None:
            assert release is None and agent._prompt_cache_warmer.claims == ([False, True] if queued else [True])
            assert sid in server._sessions and session["history"] == _rows(3)
            return
        assert release is not None and sid not in server._sessions
        assert [c["trigger"] for c in agent.calls] == ["cache_expiry"] and session["history"][0] == SUMMARY
        assert agent._prompt_cache_warmer.claims == ([False] if queued else [True])


@_slow(6)
@given(reapable=st.integers(min_value=2, max_value=4), busy=st.integers(min_value=0, max_value=2),
       excess=st.integers(min_value=1, max_value=2), disable=st.booleans())
@example(reapable=3, busy=0, excess=1, disable=False)
@example(reapable=3, busy=0, excess=1, disable=True)
@example(reapable=3, busy=1, excess=2, disable=False)
def test_the_session_cap_defers_only_the_excess_and_a_disabled_cap_keeps_the_chat(reapable, busy, excess,
                                                                                  disable):
    """Over the ``max_live_sessions`` cap, the oldest reapable chats due at release are compacted first and a
    deferred close counts as gone, so exactly the excess is claimed (busy chats never) and nothing more is
    closed while the slow summaries run. Each closes after its summary while the cap still needs it; a cap
    disabled meanwhile closes none of them."""
    total = reapable + busy
    assume(excess <= reapable and total - excess >= 1)
    base = len(server._sessions)
    gate = threading.Event()
    agents = [Summarizer(f"cap-{i}-{uuid.uuid4().hex[:8]}", action="compact", gate=gate) for i in range(total)]
    with _config_home({"max_live_sessions": base + total - excess}), \
            _live_sessions(*[(a, _rows(3), None) for a in agents]) as live:
        _detached(live)
        for _sid, session in live[:busy]:  # the oldest chats are mid-turn: never eligible
            session["running"] = True
        deferred = list(range(busy, busy + excess))
        try:
            server._enforce_session_cap()
            for i in deferred:
                assert agents[i].started.wait(timeout=10)
            assert [bool(a._prompt_cache_warmer.claims) for a in agents] == [i in deferred for i in range(total)]
            assert all(sid in server._sessions for sid, _s in live)
            if disable:
                with _config_home({"max_live_sessions": 0}):
                    pass
        finally:
            gate.set()
        _until(lambda: all(agents[i].finished.is_set() for i in deferred) and not server._cache_expiry_releasing
               and (disable or all(live[i][0] not in server._sessions for i in deferred)))
        closed = [i for i, (sid, _s) in enumerate(live) if sid not in server._sessions]
        assert closed == ([] if disable else deferred)
        assert all(live[i][1]["history"][0] == SUMMARY for i in deferred)


# ── compute host: compress acks ────────────────────────────────────────────────────────────────────

class HostChild:
    """The compute-host child behind one ``HostSupervisor`` (see the module docstring for the modes)."""

    def __init__(self, mode: str, ack: dict | None = None) -> None:
        self.sup = hs.HostSupervisor(argv=[sys.executable, "-c", ""], autostart=False)
        self.sup._send_frame, self.sup.start = self._receive, lambda: None
        self.mode, self.ack, self.sent = mode, ack or {}, []

    def _receive(self, frame: dict) -> None:
        self.sent.append(frame)
        if self.mode in ("answers", "raced"):
            self.sup._handle_host_frame({**self.ack, "request_id": frame["request_id"]})
        if self.mode in ("silent", "raced"):
            raise queue.Empty

    def answer(self, frame: dict) -> None:
        self.sup._handle_host_frame({**frame, "request_id": self.sent[0]["request_id"]})


@contextlib.contextmanager
def _compute_host(child: HostChild, history_version: int = 3):
    """A live session owned by the compute host (``dashboard.turn_isolation``) with *child* installed."""
    previous = server._compute_host_supervisor
    server._compute_host_supervisor = child.sup
    agent = Summarizer(f"old-key-{uuid.uuid4().hex[:8]}")
    wire = Wire()
    try:
        with _config_home({"dashboard": {"turn_isolation": True}}), _live_sessions((agent, [], None)) as live:
            [(sid, session)] = live
            session.update(_compute_host_active=True, transport=wire.transport, history_version=history_version)
            yield sid, session, wire
    finally:
        server._compute_host_supervisor = previous


_FAILED = "⚠ Compression failed. No messages were dropped. Run /compress to retry."
_TOKENS = st.one_of(st.integers(min_value=0, max_value=2_000_000), st.booleans(), st.none())
_RESULTS = st.one_of(
    st.none(), st.just("not a dict"),
    st.fixed_dictionaries({"status": st.sampled_from(["compressed", "aborted"])}, optional={
        "before_tokens": _TOKENS, "after_tokens": _TOKENS, "removed": st.integers(0, 50),
        "summary": st.fixed_dictionaries({}, optional={
            "aborted": st.booleans(), "noop": st.booleans(), "commit_failed": st.booleans()})}))


def _expected_edge(result: Any) -> dict[str, str]:
    """The terminal ``status.update`` a host compress result must close with (the legacy outcome table)."""
    result = result if isinstance(result, dict) else {}
    summary = result.get("summary") or {}
    if summary.get("commit_failed") is True:
        return {"kind": "compacted", "outcome": "failed", "text": "⚠ Compression failed (could not save history). "
                "No messages were dropped. Run /compress to retry."}
    if result.get("status") == "aborted" or summary.get("aborted") is True:
        return {"kind": "compacted", "text": "Compression skipped (aborted): no messages were removed.",
                "outcome": "skipped"}
    if summary.get("noop") is True:
        return {"kind": "compacted", "text": "Compression skipped: no messages were removed.", "outcome": "skipped"}
    before, after = result.get("before_tokens"), result.get("after_tokens")
    if all(isinstance(v, int) and not isinstance(v, bool) for v in (before, after)):
        return {"kind": "compacted", "text": f"Compressed: ~{before:,} → ~{after:,} tokens", "outcome": "compacted"}
    return {"kind": "compacted", "text": "Compressed.", "outcome": "compacted"}


@given(result=_RESULTS)
@example(result={"status": "compressed", "before_tokens": 9000, "after_tokens": 1200})
@example(result={"status": "aborted", "summary": {"aborted": True}})
@example(result={"status": "compressed", "summary": {"noop": True}})
@example(result=None)
def test_a_host_compress_result_maps_to_its_outcome_notice(result):
    from agent.compaction.ui.display import manual_compaction_done_status

    assert manual_compaction_done_status(server._host_compress_outcome(result), timestamp=0.0) == \
        _expected_edge(result)


_ROUTES = {
    "session.compress": ("session.compress", {}),
    "slash.exec": ("slash.compress", {"command": "/compress"}),
    "command.dispatch": ("slash.compress", {"name": "compress", "arg": ""}),
}


def _pending_text(route: str, resp: dict) -> str:
    result = resp["result"]
    if route == "session.compress":
        assert result["status"] == "pending" and result["turn_isolation"] is True
        return result["message"]
    return result["output"]


@_slow(10)
@given(route=st.sampled_from(sorted(_ROUTES)), late=st.sampled_from(["control.ack", "control.error"]),
       result=_RESULTS, version=st.integers(min_value=4, max_value=99), count=st.integers(min_value=1, max_value=40))
@example(route="session.compress", late="control.ack", result={"status": "compressed", "removed": 12}, version=9,
         count=2)
@example(route="session.compress", late="control.error", result=None, version=9, count=2)
@example(route="slash.exec", late="control.ack", result=None, version=9, count=2)
def test_a_compress_the_host_outlasts_answers_pending_and_adopts_the_late_ack(route, late, result, version, count):
    """The waiter gives up without an error: the RPC answers that compression continues in the background,
    nothing is adopted and the transcript claim stays held. The host's late ``control.ack`` then lands the
    rotated key, history version, message count and info mirror, and closes the edge with the result's
    notice; a late ``control.error`` adopts nothing and closes it as a failure. Either way the claim is
    released."""
    route_name, params = _ROUTES[route]
    child = HostChild("silent")
    with _compute_host(child) as (sid, session, wire):
        old_key = session["session_key"]
        resp = server.handle_request({"id": "1", "method": route, "params": {"session_id": sid, **params}})
        assert "error" not in resp, resp
        assert "compression still running in the background" in _pending_text(route, resp)
        assert [f["route_name"] for f in child.sent] == [route_name]
        assert session["session_key"] == old_key and session["history_version"] == 3
        assert session["_transcript_claims"] and wire.events() == []
        child.answer({"type": late, "sid": sid, "route_name": route_name, "message": "provider down",
                      "result": result, "session_key": "rotated-session-key", "history_version": version,
                      "message_count": count, "session_info": {"model": "host-model", "usage": {"total": 111}}})
        assert not session["_transcript_claims"]
        edges = wire.payloads("status.update")
        if late == "control.error":
            assert session["session_key"] == old_key and session["history_version"] == 3
            assert wire.events("error") == [("error", {"message": "compression failed: provider down"})]
            assert edges == [{"kind": "compacted", "text": _FAILED, "outcome": "failed"}]
            return
        assert (session["session_key"], session["history_version"]) == ("rotated-session-key", version)
        assert session["_metadata_message_count"] == count and session["_metadata_mirror"]["model"] == "host-model"
        [info] = wire.payloads("session.info")
        assert info["model"] == "host-model" and info["stored_session_id"] == "rotated-session-key"
        assert edges == [_expected_edge(result)]


@_slow(6)
@given(route=st.sampled_from(["session.compress", "slash.exec"]), version=st.integers(min_value=4, max_value=99))
def test_an_ack_racing_the_waiter_timeout_is_the_rpc_answer_and_releases_the_claim(route, version):
    """An ack landing after the wait ran out but before the waiter retired its queue is still the RPC's own
    answer: adopted at once, claim released, no late handler left behind to fire again."""
    route_name, params = _ROUTES[route]
    ack = {"type": "control.ack", "route_name": route_name, "output": "Compressed 14 → 2",
           "result": {"status": "compressed", "removed": 12}, "session_key": "rotated-session-key",
           "history_version": version, "message_count": 2}
    child = HostChild("raced", ack)
    with _compute_host(child) as (sid, session, _wire):
        resp = server.handle_request({"id": "1", "method": route, "params": {"session_id": sid, **params}})
        if route == "session.compress":
            assert resp["result"]["status"] == "compressed" and resp["result"]["turn_isolation"] is True
        else:
            assert resp["result"]["output"] == "Compressed 14 → 2"
        assert not session["_transcript_claims"] and child.sup._late_control_handlers == {}
        assert (session["session_key"], session["history_version"]) == ("rotated-session-key", version)


_TTL = hs._LATE_CONTROL_TTL_SECS


@settings(max_examples=25, deadline=None)
@given(ages=st.lists(st.one_of(st.floats(min_value=0, max_value=_TTL - 5),
                               st.floats(min_value=_TTL + 5, max_value=4 * _TTL)), max_size=12),
       fresh=st.integers(min_value=1, max_value=hs._LATE_CONTROL_MAX + 8))
def test_late_ack_registrations_expire_after_the_ttl_and_never_exceed_the_cap(ages, fresh):
    """The next registration drops every handler older than the TTL and the oldest past the cap, and each
    dropped handler still fires once, with a ``control.error`` (it may own a claim to release)."""
    sup = HostChild("silent").sup
    fired: dict[str, list[dict]] = {}
    now = time.monotonic()
    for i, age in enumerate(ages):
        sup._late_control_handlers[f"aged-{i}"] = (now - age, lambda f: fired.setdefault(f["request_id"], []).append(f))
    names = [f"new-{i}" for i in range(fresh)]
    for name in names:
        sup._register_late_control_handler(name, lambda f: fired.setdefault(f["request_id"], []).append(f))
    expired = {f"aged-{i}" for i, age in enumerate(ages) if age > _TTL}
    assert expired <= set(fired) and not expired & set(sup._late_control_handlers)
    assert len(sup._late_control_handlers) <= hs._LATE_CONTROL_MAX
    assert names[-1] in sup._late_control_handlers
    assert set(sup._late_control_handlers) | set(fired) == {*names, *(f"aged-{i}" for i in range(len(ages)))}
    assert all([f["type"] for f in frames] == ["control.error"] for frames in fired.values())
