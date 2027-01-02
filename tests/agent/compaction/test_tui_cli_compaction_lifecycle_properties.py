"""TUI / Desktop / classic-CLI compaction lifecycle, driven through the real owners with generated inputs.

What runs for real (no ``unittest.mock``, no patched production function, no source reading):

* the TUI session registry (``server._init_session`` / ``_close_session_by_id`` / ``_pop_session_by_id``),
  its busy claim (``_manual_compress_turn``), the manual-compress choke point
  (``_compress_session_history`` -> ``agent.compaction.modes.manual.compress_now``) and its three RPC
  consumers (``session.compress``, ``command.dispatch``, the ``slash.exec`` mirror);
* the cache-expiry ticker (``_cache_expiry_tick`` on its bounded worker pool) and its eligibility gates;
* the busy-input path (``_handle_busy_submit``, ``session.steer`` / ``session.redirect``) and its
  compression-in-flight demotion, against a real ``state.db`` compression-lock row;
* the live compression hot reload (``_sync_agent_compression_with_config``) reading a real ``config.yaml``
  bound through ``set_hermes_home_override``, onto a real ``ContextCompressor``;
* the compute-host late-ack registry of a real ``HostSupervisor`` and the late compress-ack adopter;
* the classic CLI's ``/compress`` and ``/compress here [N]`` (``HermesCLI._manual_compress``);
* the model-switch preflight warning (``merge_preflight_compression_warning``) on a real compressor.

Stand-ins, each at a boundary the property does not judge:

* ``Summarizer`` is the agent's summarizer call (``_compress_context``): the LLM boundary. It returns a
  fixed summary, can rotate the session id or report a held compression lock, and records what reached it.
  Its context engine is the shared ``HookEngine`` fixture, a real ``ContextEngine`` that observes the
  compression boundary hook.
* ``Edge`` answers ``claim_edge`` with the generated cache-edge action: the prompt-cache warmer's decision
  is this suite's input, the ticker that acts on it is the subject.
* ``HostSupervisor._send_frame`` / ``start`` are replaced on one instance: the compute-host child process.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import _queue_context_engine_compression_notification
from agent.compaction.host_defaults import CompactionHostDefaults
from agent.runtime_cwd import resolve_agent_cwd
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.fixtures.context_engine_doubles import HookEngine
from tui_gateway import server

SUMMARY = {"role": "user", "content": "[CONTEXT SUMMARY]: compacted"}
_SLOW = settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])


# ── stand-ins ──────────────────────────────────────────────────────────────────────────────────────


class Edge:
    """The warmer surface the cache-edge owners read; ``claim_edge`` answers the generated action."""

    def __init__(self, action: str | None) -> None:
        self.action, self.claims = action, []

    def claim_edge(self, *, releasing: bool = False, now: float | None = None) -> str | None:
        self.claims.append(releasing)
        return self.action


class Summarizer(CompactionHostDefaults):
    """An agent whose ``_compress_context`` is the summarizer boundary (see the module docstring)."""

    def __init__(self, session_id: str, *, action: str | None = "no-warmer", rotate_to: str | None = None,
                 lock: bool | str | None = None, flush_error: Exception | None = None,
                 enabled: bool = True, gate: threading.Event | None = None, on_call=None) -> None:
        self.session_id = session_id
        self.compression_enabled = enabled
        self._cached_system_prompt = "CACHED SYSTEM PROMPT"
        self.platform, self.tools, self.model = None, None, "m"
        self._gateway_session_key = None
        self._pending_context_engine_compression_notification = None
        self.context_compressor = HookEngine(self._boundary)
        self.rotate_to, self.lock, self.flush_error = rotate_to, lock, flush_error
        self.gate, self.on_call = gate, on_call
        self.calls: list[dict[str, Any]] = []
        self.events: list[str] = []
        self.flushes: list[tuple[list, Any]] = []
        self.started, self.finished = threading.Event(), threading.Event()
        if action != "no-warmer":
            self._prompt_cache_warmer = Edge(action)

    def _boundary(self, session_id: str, **_kwargs: Any) -> None:
        self.events.append("notify")

    def _flush_messages_to_session_db(self, messages: list, _session_id: Any = None) -> None:
        self.events.append("persist")
        self.flushes.append((list(messages), _session_id))
        if self.flush_error is not None:
            raise self.flush_error

    def _compress_context(self, messages: list, system_message: Any, **kwargs: Any):
        self.calls.append({"head": list(messages), "system_message": system_message, "cwd": resolve_agent_cwd(),
                           **kwargs})
        self.started.set()
        try:
            if self.on_call is not None:
                self.on_call()
            if self.gate is not None:
                assert self.gate.wait(timeout=10)
            if self.lock is not None:
                self._compression_skipped_due_to_lock = self.lock
                return list(messages), ""
            old = self.session_id
            if self.rotate_to:
                self.session_id = self.rotate_to
            if kwargs.get("defer_context_engine_notification"):
                _queue_context_engine_compression_notification(self, new_session_id=self.session_id,
                                                               old_session_id=old)
            return [dict(SUMMARY)], "rebuilt prompt"
        finally:
            self.finished.set()


def _history(exchanges: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for i in range(exchanges):
        rows += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return rows


def _alternates(rows: list[dict[str, Any]]) -> bool:
    roles = [m["role"] for m in rows if m["role"] in ("user", "assistant")]
    return all(a != b for a, b in itertools.pairwise(roles))


_HOME: list[Path] = []


@contextlib.contextmanager
def _config_home(cfg: dict):
    """A real ``config.yaml`` bound as this context's Hermes home (what ``server._load_cfg`` reads). One home
    per process, rewritten per example, so its ``state.db`` is created once; the read-back guards against a
    stale cached read."""
    if not _HOME:
        _HOME.append(Path(tempfile.mkdtemp(prefix="hyp-d4-home-")))
    Path(_HOME[0], "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")  # JSON is YAML
    token = set_hermes_home_override(str(_HOME[0]))
    try:
        loaded = server._load_cfg()
        assert all(loaded.get(k) == v for k, v in cfg.items()), (loaded, cfg)
        yield _HOME[0]
    finally:
        reset_hermes_home_override(token)


@contextlib.contextmanager
def _live_sessions(*agents_and_histories):
    """Register each ``(agent, history, cwd)`` through the real registry; close them through the real funnel."""
    sids = []
    try:
        for agent, history, cwd in agents_and_histories:
            sid = f"hyp-{uuid.uuid4().hex[:12]}"
            server._init_session(sid, agent.session_id, agent, list(history), cwd=cwd)
            sids.append(sid)
        yield [(sid, server._sessions[sid]) for sid in sids]
    finally:
        for sid in sids:
            if (session := server._sessions.get(sid)) is not None:
                session["running"] = False  # a generated busy flag has no turn behind it to stop
            server._close_session_by_id(sid, end_reason="test")
            with server._cache_expiry_lock:
                server._cache_expiry_in_flight.discard(sid)


def _drain(futures) -> None:
    for future in futures:
        future.result(timeout=20)


# ── classic CLI: /compress and /compress here [N] ──────────────────────────────────────────────────


def _cli(agent: Summarizer, history: list, session_id: str):
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli.conversation_history = list(history)
    cli.agent, cli.session_id, cli._pending_title, cli._app = agent, session_id, "old title", None
    return cli


_COMMANDS = st.one_of(
    st.just(("full", None, None)),
    st.sampled_from(["database schema", "auth flow", "tests"]).map(lambda f: ("focus", f, None)),
    st.integers(min_value=1, max_value=7).map(lambda n: ("here", None, n)),
)


@_SLOW
@given(exchanges=st.integers(min_value=2, max_value=8), command=_COMMANDS, enabled=st.booleans(),
       rotate=st.booleans(), lock=st.sampled_from([None, None, True, "pid=4242:tid=1"]),
       flush_fails=st.booleans())
def test_cli_manual_compress_installs_summary_and_verbatim_tail(exchanges, command, enabled, rotate, lock,
                                                                flush_fails):
    """``/compress [focus]`` summarises the whole history and ``/compress here N`` only what precedes the N-th
    last user message (that tail rides verbatim): the summary request never nests the cached system prompt,
    always forces past the failure cooldown (``compression.enabled`` gates automatic compaction only), keeps
    the composer editable, re-anchors the CLI on a rotated child session (persisted from offset 0 before the
    engine hears of the boundary, and no boundary on a failed persist), and a held compression lock changes
    nothing and says why."""
    kind, focus, keep = command
    if kind == "here":
        keep = min(keep, exchanges - 1)
    history = _history(exchanges)
    agent = Summarizer("old-session", rotate_to="child-session" if rotate else None, lock=lock, enabled=enabled,
                       flush_error=RuntimeError("child flush failed") if flush_fails else None)
    cli = _cli(agent, history, "old-session")
    observed: dict[str, Any] = {}
    agent.on_call = lambda: observed.update(running=cli._command_running, blocks=cli._command_blocks_input)
    text = {"full": "/compress", "focus": f"/compress {focus}", "here": f"/compress here {keep}"}[kind]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli._manual_compress(text)
    printed = out.getvalue()

    assert len(agent.calls) == 1
    call = agent.calls[0]
    assert call["system_message"] is None and call["force"] is True
    assert observed == {"running": True, "blocks": False}
    assert call["focus_topic"] == (focus if kind == "focus" else None)
    users = [i for i, m in enumerate(history) if m["role"] == "user"]
    cut = users[-keep] if kind == "here" else len(history)
    assert call["head"] == history[:cut]
    if lock is not None:
        assert cli.conversation_history == history and cli.session_id == "old-session"
        assert agent._compression_skipped_due_to_lock is None
        assert agent.events == [] and agent.flushes == []
        assert "No changes from compression" not in printed
        if isinstance(lock, str):
            assert "Compression already in progress" in printed and lock in printed
        else:
            assert "could not acquire" in printed and "already in progress" not in printed
        return
    after, tail = cli.conversation_history, history[cut:]
    assert after[0]["content"].startswith(SUMMARY["content"])
    if tail:  # verbatim, except that the first tail row may fold into a same-role summary at the seam
        assert after[len(after) - len(tail) + 1:] == tail[1:]
        assert tail[0]["content"] in after[len(after) - len(tail)]["content"]
    else:
        assert after == [SUMMARY]
    assert _alternates(after)
    if not rotate:
        assert cli.session_id == "old-session" and cli._pending_title == "old title"
        assert agent.flushes == [] and agent.events == ["notify"]
        return
    assert cli.session_id == "child-session" and cli._pending_title is None
    assert agent.flushes == [(after, None)]
    assert agent.events == (["persist"] if flush_fails else ["persist", "notify"])


@given(exchanges=st.integers(min_value=0, max_value=6),
       command=st.sampled_from(["/compress --preview", "/compress --aggressive", "/compress here 2 --preview"]))
def test_cli_preview_aggressive_and_short_history_never_summarise(exchanges, command):
    history = _history(exchanges)[: max(0, exchanges * 2 - (exchanges % 2))]
    agent = Summarizer("s")
    cli = _cli(agent, history, "s")
    with contextlib.redirect_stdout(io.StringIO()):
        cli._manual_compress(command)
    assert agent.calls == [] and cli.conversation_history == history


# ── the TUI manual-compress choke point and its consumers ──────────────────────────────────────────


@_SLOW
@given(length=st.integers(min_value=0, max_value=12), lock=st.sampled_from([None, None, True, "pid=99:nonce=a"]),
       raced=st.booleans(), here=st.one_of(st.none(), st.integers(min_value=1, max_value=4)))
def test_compress_session_history_choke_point(length, lock, raced, here):
    """One choke point for every manual route: short histories are left alone, a held lock raises
    ``CompressionLockHeld`` (history untouched), an edit during the summary wins over the stale result, and
    a commit installs the summary under the next ``history_version``. The summary runs under the session's
    workspace, and that binding does not outlive the call."""
    from tui_gateway.session_compression import CompressionLockHeld

    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(length)]
    with tempfile.TemporaryDirectory(prefix="hyp-d4-ws-") as workspace:
        before_cwd = resolve_agent_cwd()
        assume(Path(workspace).resolve() != Path(before_cwd).resolve())
        agent = Summarizer("sess", lock=lock)
        session = {"agent": agent, "history_lock": threading.Lock(), "history": list(history),
                   "history_version": 5, "running": False, "session_key": "sess", "cwd": workspace}
        edited = [{"role": "user", "content": "edited meanwhile"}]

        def edit():
            with session["history_lock"]:
                session["history"], session["history_version"] = edited, 6

        if raced:
            agent.on_call = edit
        arg = f"here {here}" if here else None
        try:
            removed, _usage = server._compress_session_history(session, focus_topic=arg)
        except CompressionLockHeld as held:
            assert lock is not None and length >= 4
            assert held.holder == (lock if isinstance(lock, str) else None)
            assert session["history"] == (edited if raced else history)
            assert session["history_version"] == (6 if raced else 5)
            return
        assert lock is None or length < 4
        if length < 4:
            assert agent.calls == [] and removed == 0 and session["history"] == history
            return
        assert Path(agent.calls[0]["cwd"]).resolve() == Path(workspace).resolve()
        assert Path(resolve_agent_cwd()).resolve() == Path(before_cwd).resolve()
        if raced:
            assert session["history"] == edited and session["history_version"] == 6 and removed == 0
            return
        assert session["history_version"] == 6 and session["history"][0] == SUMMARY
        assert removed == length - len(session["history"])


@settings(max_examples=12)
@given(holder=st.sampled_from(["pid=4242", "pid=5150:tid=2", "host-a/agent-7"]),
       consumer=st.sampled_from(["session.compress", "command.dispatch", "slash.mirror"]))
def test_every_manual_compress_consumer_reports_the_lock_holder(holder, consumer):
    """A held compression lock is a clean no-op with the holder named on every in-process route, never the
    misleading no-op text or a generic failure."""
    agent = Summarizer("lock-key", lock=holder)
    with _live_sessions((agent, _history(3), None)) as [(sid, session)]:
        if consumer == "session.compress":
            result = server._methods["session.compress"]("r1", {"session_id": sid})["result"]
            assert result["lock_held"] is True and result["compressed"] is False
            text = result["message"]
        elif consumer == "command.dispatch":
            reply = server._methods["command.dispatch"]("r2", {"name": "compress", "arg": "", "session_id": sid})
            assert "error" not in reply and reply["result"]["type"] == "exec"
            text = reply["result"]["output"]
        else:
            text = server._mirror_slash_side_effects(sid, session, "/compress")
        assert holder in text
        for wrong in ("No changes from compression", "compress failed", "live session sync failed"):
            assert wrong not in text
        assert session["history"] == _history(3) and session["running"] is False


@given(running=st.booleans(), closing=st.booleans(), finalized=st.booleans(), raises=st.booleans())
def test_manual_compress_claim_admits_only_an_idle_open_chat_and_always_releases(running, closing, finalized,
                                                                                  raises):
    from tui_gateway.session_compression import CompressionBusy

    session = {"agent": Summarizer("k"), "history_lock": threading.Lock(), "history": [], "history_version": 0,
               "running": running, "_closing": closing, "_finalized": finalized, "session_key": "k"}
    inside: list[tuple] = []
    try:
        with server._manual_compress_turn("claim-sid", session):
            inside.append((session["running"], session.get("_manual_compress_active")))
            if raises:
                raise ValueError("summary failed")
    except CompressionBusy as refused:
        assert running or closing or finalized
        assert inside == [] and session["running"] is running
        assert ("session closed" in str(refused)) is (not running)
        return
    except ValueError:
        assert raises
    assert not (running or closing or finalized)
    assert inside == [(True, True)]
    assert session["running"] is False and "_manual_compress_active" not in session


# ── busy input while compression is in flight ──────────────────────────────────────────────────────


class Steerable:
    """A live turn's agent that accepts corrections (records them) and hard interrupts."""

    _supports_active_turn_redirect = True

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.corrections: list[tuple[str, str]] = []
        self.interrupts = 0

    def steer(self, text: str) -> bool:
        self.corrections.append(("steer", text))
        return True

    def redirect(self, text: str) -> bool:
        self.corrections.append(("redirect", text))
        return True

    def interrupt(self, *args: Any, **kwargs: Any) -> None:
        self.interrupts += 1


@_SLOW
@given(mode=st.sampled_from(["interrupt", "steer", "queue"]), compressing=st.booleans(), queued=st.booleans(),
       text=st.text(alphabet="abcdefgh ", min_size=1, max_size=20).filter(str.strip))
def test_busy_submit_demotes_corrections_to_the_queue_while_compressing(mode, compressing, queued, text):
    """A follow-up delivered to the provider mid-compression aborts the compression, so while a manual
    compaction holds the session every busy mode queues the follow-up (drained when it finishes) and nothing
    is steered, redirected or interrupted. Without compression the configured mode applies, and a client
    queue drain (``queued``) is never a live correction."""
    agent = Steerable(f"busy-{uuid.uuid4().hex[:8]}")
    session = {"agent": agent, "session_key": agent.session_id, "history": [], "history_lock": threading.Lock(),
               "history_version": 0, "running": True, "transport": None, "attached_images": []}
    if compressing:
        session["_manual_compress_active"] = True  # what ``_manual_compress_turn`` holds for the whole compaction
    with _config_home({"display": {"busy_input_mode": mode}}):
        resp = server._handle_busy_submit("r1", "busy-sid", session, text, None, queued=queued)
    status = resp["result"]["status"]
    if compressing or queued or mode == "queue":
        assert status == "queued" and agent.corrections == []
        assert session["queued_prompt"]["text"] == text.strip() or session["queued_prompt"]["text"] == text
        if compressing or queued:
            assert agent.interrupts == 0
        return
    assert status == {"steer": "steered", "interrupt": "redirected"}[mode]
    assert agent.corrections == [({"steer": "steer", "interrupt": "redirect"}[mode], text.strip())]


@settings(max_examples=10)
@given(verb=st.sampled_from(["session.steer", "session.redirect"]),
       holder=st.sampled_from(["pid=1", "pid=77:tid=3", "remote-compressor"]))
def test_steer_and_redirect_rpcs_queue_behind_a_held_compression_lock(verb, holder):
    """The in-flight check reads the real ``state.db`` lock row: held -> the correction queues and never
    reaches the agent; released -> the same RPC reaches it again."""
    agent = Steerable(f"lock-{uuid.uuid4().hex[:10]}")
    with _live_sessions((agent, [], None)) as [(sid, session)]:
        session["running"] = True
        with server._session_db(session) as db, server._persistence_for(db) as persistence:
            assert persistence.coordination.try_acquire_compression_lock(session_id=agent.session_id, holder=holder)
        try:
            assert server._session_compression_in_flight(session) is True
            resp = server.handle_request({"id": "r1", "method": verb, "params": {"session_id": sid, "text": "f-up"}})
            assert resp["result"]["status"] == "queued" and agent.corrections == []
            assert session["queued_prompt"]["text"] == "f-up"
        finally:
            with server._session_db(session) as db, server._persistence_for(db) as persistence:
                persistence.coordination.release_compression_lock(session_id=agent.session_id, holder=holder)
        assert server._session_compression_in_flight(session) is False
        session.pop("queued_prompt", None)
        resp = server.handle_request({"id": "r2", "method": verb, "params": {"session_id": sid, "text": "again"}})
        assert agent.corrections and agent.corrections[-1][1] == "again"


# ── cache-expiry ticker ────────────────────────────────────────────────────────────────────────────

_TICK_SESSION = st.fixed_dictionaries({
    "running": st.booleans(), "closing": st.booleans(), "in_flight": st.booleans(), "compute_host": st.booleans(),
    "action": st.sampled_from(["compact", "compact", None]), "exchanges": st.integers(min_value=2, max_value=6),
})


@_SLOW
@given(specs=st.lists(_TICK_SESSION, min_size=1, max_size=5), isolation=st.booleans())
def test_cache_expiry_tick_compacts_exactly_the_eligible_due_sessions(specs, isolation):
    """A session whose turn runs, that is closing, whose job is already in flight, or whose transcript the
    compute host owns is never claimed (eligibility before the claim). Every other session's edge is claimed
    once, not as a release; a due one is compacted through the manual choke point with the automatic
    ``cache_expiry`` trigger (no ``force``) and its busy claim is released for the next prompt."""
    agents = [Summarizer(f"tick-{uuid.uuid4().hex[:10]}", action=spec["action"]) for spec in specs]
    histories = [_history(spec["exchanges"]) for spec in specs]
    with _config_home({"dashboard": {"turn_isolation": isolation}}), \
            _live_sessions(*[(a, h, None) for a, h in zip(agents, histories)]) as live:
        for (sid, session), spec in zip(live, specs):
            session["running"], session["_closing"] = spec["running"], spec["closing"]
            session["_compute_host_active"] = spec["compute_host"]
            if spec["in_flight"]:
                with server._cache_expiry_lock:
                    server._cache_expiry_in_flight.add(sid)
        _drain(server._cache_expiry_tick())
        for (sid, session), spec, agent, history in zip(live, specs, agents, histories):
            eligible = not (spec["running"] or spec["closing"] or spec["in_flight"]
                            or (isolation and spec["compute_host"]))
            assert agent._prompt_cache_warmer.claims == ([False] if eligible else [])
            if eligible and spec["action"] == "compact":
                assert [(c["trigger"], c["force"]) for c in agent.calls] == [("cache_expiry", False)]
                assert session["history"][0] == SUMMARY and session["history_version"] == 1
                assert session["running"] is False
            else:
                assert agent.calls == [] and session["history"] == history and session["history_version"] == 0
                assert session["running"] is spec["running"]
            with server._cache_expiry_lock:
                assert (sid in server._cache_expiry_in_flight) is spec["in_flight"]


@settings(max_examples=10, suppress_health_check=[HealthCheck.too_slow])
@given(others=st.integers(min_value=1, max_value=5))
def test_a_slow_summary_neither_delays_other_due_sessions_nor_runs_twice(others):
    """Each due session compacts in its own job on a pool of at most ``_CACHE_EXPIRY_CONCURRENCY`` workers: a
    summary that runs for minutes never holds another due chat behind it, and a tick while it runs never
    claims that session again, even with its busy flag missed."""
    gate = threading.Event()
    slow = Summarizer(f"slow-{uuid.uuid4().hex[:8]}", action="compact", gate=gate)
    fast = [Summarizer(f"fast-{uuid.uuid4().hex[:8]}", action="compact") for _ in range(others)]
    with _live_sessions(*[(a, _history(3), None) for a in (slow, *fast)]) as live:
        jobs = []
        try:
            jobs += server._cache_expiry_tick()
            assert slow.started.wait(timeout=10) and not slow.finished.is_set()
            assert fast[0].finished.wait(timeout=10)  # finished while the slow summary still runs
            live[0][1]["running"] = False  # even a missed busy flag: the in-flight sid is skipped
            jobs += server._cache_expiry_tick()
            workers = [t for t in threading.enumerate() if t.name.startswith("cache-expiry-")]
            assert len(workers) <= server._CACHE_EXPIRY_CONCURRENCY
        finally:
            gate.set()
            _drain(jobs)
        assert len(slow.calls) == 1 and slow._prompt_cache_warmer.claims == [False]
        assert all(len(a.calls) == 1 for a in fast)
        assert all(session["history"][0] == SUMMARY for _sid, session in live)


@settings(max_examples=10, suppress_health_check=[HealthCheck.too_slow])
@given(closed=st.lists(st.booleans(), min_size=1, max_size=5))
def test_a_job_queued_behind_busy_workers_never_compacts_a_chat_closed_meanwhile(closed):
    """A job holds its session while it waits for a worker; a close meanwhile (the real ``_pop_session_by_id``
    claim) makes the busy claim refuse it, so nothing is summarised. Open chats still compact."""
    agents = [Summarizer(f"q-{uuid.uuid4().hex[:8]}", action="compact") for _ in closed]
    gate = threading.Event()
    held = [server._cache_expiry_submit(gate.wait, 10) for _ in range(server._CACHE_EXPIRY_CONCURRENCY)]
    try:
        with _live_sessions(*[(a, _history(3), None) for a in agents]) as live:
            try:
                jobs = server._cache_expiry_tick()
                assert len(jobs) == len(closed)
                for (sid, _session), close in zip(live, closed):
                    if close:
                        server._pop_session_by_id(sid)
            finally:
                gate.set()
            _drain(held)
            _drain(jobs)
            for (sid, session), close, agent in zip(live, closed, agents):
                if close:
                    assert agent.calls == [] and session["history"] == _history(3)
                else:
                    assert len(agent.calls) == 1 and session["history"][0] == SUMMARY
                assert session["running"] is False
    finally:
        gate.set()
        _drain(held)


# ── live compression config hot reload ─────────────────────────────────────────────────────────────

_CTX = 600_000
_MODEL = "unset-test-model"


class LiveAgent:
    """The ``AIAgent`` attributes the live reload reads and writes, around a real ``ContextCompressor``."""

    def __init__(self, compressor: ContextCompressor) -> None:
        self.api_mode, self.base_url, self.model, self.provider = None, "", _MODEL, ""
        self.context_compressor = compressor
        self.compression_enabled = True
        self.compression_checkpoint_required = False
        self.compression_idle_compact_after_seconds = 0
        self.codex_responses_native_compaction = False
        self._native_compaction_rejected = False
        self.runtime_capabilities, self.capabilities = None, {}
        self.codex_responses_compact_threshold = 200_000


def _live_session(**ctor: Any) -> tuple[dict, ContextCompressor]:
    compressor = ContextCompressor(model=_MODEL, config_context_length=_CTX, quiet_mode=True, **ctor)
    return {"agent": LiveAgent(compressor), "session_key": "hot-reload"}, compressor


_OPTIONAL = {
    "threshold_tokens": st.one_of(st.none(), st.integers(min_value=40_000, max_value=400_000)),
    "threshold": st.floats(min_value=0.3, max_value=0.9),
    "tail_mode": st.sampled_from(["lean", "legacy"]),
    "target_ratio": st.floats(min_value=0.1, max_value=0.8),
    "protect_last_n": st.one_of(st.integers(min_value=0, max_value=40), st.booleans()),
    "proactive_prune_tokens": st.one_of(st.integers(min_value=0, max_value=100_000), st.booleans()),
    "proactive_prune_min_result_chars": st.integers(min_value=0, max_value=60_000),
    "proactive_prune_min_reclaim_tokens": st.one_of(st.integers(min_value=1, max_value=50_000), st.booleans()),
    "min_tail_user_messages": st.integers(min_value=0, max_value=8),
    "idle_compact_after_seconds": st.integers(min_value=-60, max_value=7_200),
    "enabled": st.booleans(),
    "checkpoint_required": st.booleans(),
    "codex_responses_native": st.booleans(),
    "codex_responses_compact_threshold": st.integers(min_value=50_000, max_value=250_000),
    "model_thresholds": st.dictionaries(st.sampled_from([_MODEL, "other-model"]),
                                        st.floats(min_value=0.3, max_value=0.95), max_size=2),
}
_COMPRESSION = st.fixed_dictionaries({}, optional=_OPTIONAL)
_CTOR = st.fixed_dictionaries({}, optional={
    "tail_mode": st.sampled_from(["lean", "legacy"]), "summary_target_ratio": st.floats(0.1, 0.8),
    "protect_last_n": st.integers(0, 30), "proactive_prune_tokens": st.integers(0, 90_000),
    "proactive_prune_min_result_chars": st.integers(0, 50_000), "min_tail_user_messages": st.integers(1, 6),
    "threshold_tokens_cap": st.integers(50_000, 300_000), "threshold_percent": st.floats(0.3, 0.9),
    "model_thresholds": st.just({_MODEL: 0.95}),
})


def _sync(session: dict, compression: dict) -> None:
    with _config_home({"model": {"context_length": _CTX}, "compression": compression}):
        server._sync_agent_compression_with_config("hot-sid", session)


def _knobs(session: dict, c: ContextCompressor) -> tuple:
    """Every knob the live reload owns: the compressor's and the agent's."""
    agent = session["agent"]
    return (c.tail_mode, c.summary_target_ratio, c.protect_last_n, c.proactive_prune_tokens,
            c.proactive_prune_min_result_chars, c.proactive_prune_min_reclaim_tokens, c.min_tail_user_messages,
            c.model_thresholds, c.threshold_percent, c.threshold_tokens_cap, c.threshold_tokens,
            agent.compression_enabled, agent.compression_checkpoint_required,
            agent.compression_idle_compact_after_seconds, agent.codex_responses_native_compaction,
            agent.codex_responses_compact_threshold)


@_SLOW
@given(ctor=_CTOR, history=st.lists(_COMPRESSION, max_size=3), final=_COMPRESSION)
def test_a_live_session_after_any_edit_history_matches_a_fresh_build(ctor, history, final):
    """Every adopted key has unset semantics: whatever the session was built with and whatever edits it saw
    before, after the next turn's sync it holds exactly what a freshly built session holds for the same
    config.yaml. A key removed from the file restores the fresh-build value, never a stale one."""
    live, live_cc = _live_session(**ctor)
    for compression in history:
        _sync(live, compression)
    _sync(live, final)
    fresh, fresh_cc = _live_session()
    _sync(fresh, final)
    assert _knobs(live, live_cc) == _knobs(fresh, fresh_cc)


@_SLOW
@given(compression=_COMPRESSION)
def test_present_keys_apply_and_absent_keys_restore_the_documented_defaults(compression):
    """The values the next turn runs with, named per key: an absent ``threshold_tokens`` restores
    DEFAULT_CONFIG's cap (an explicit ``null`` stays ratio-only), an absent idle timer is off, an absent
    ``enabled`` is on, a YAML boolean is never a prune token count, and the per-model override stops steering
    the threshold once removed."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    session, compressor = _live_session(model_thresholds={_MODEL: 0.95}, threshold_tokens_cap=123_456,
                                        tail_mode="legacy", protect_last_n=7)
    session["agent"].compression_idle_compact_after_seconds = 1_800
    session["agent"].compression_enabled = not compression.get("enabled", True)
    _sync(session, compression)
    agent = session["agent"]
    expected_cap = compression["threshold_tokens"] if "threshold_tokens" in compression \
        else DEFAULT_CONFIG["compression"]["threshold_tokens"]
    assert compressor.threshold_tokens_cap == expected_cap
    if expected_cap:
        assert compressor.threshold_tokens <= expected_cap
    assert agent.compression_idle_compact_after_seconds == max(0, compression.get("idle_compact_after_seconds", 0))
    assert agent.compression_enabled is compression.get("enabled", True)
    assert agent.compression_checkpoint_required is compression.get("checkpoint_required", False)
    if "codex_responses_native" in compression:
        assert agent.codex_responses_native_compaction is compression["codex_responses_native"]
    if "codex_responses_compact_threshold" in compression:
        assert agent.codex_responses_compact_threshold == compression["codex_responses_compact_threshold"]
    prune = compression.get("proactive_prune_tokens")
    if isinstance(prune, bool):
        assert compressor.proactive_prune_tokens == 0
    elif prune is not None:
        assert compressor.proactive_prune_tokens == prune
    reclaim = compression.get("proactive_prune_min_reclaim_tokens")
    if isinstance(reclaim, bool):
        assert compressor.proactive_prune_min_reclaim_tokens == 4_096
    if "protect_last_n" in compression:
        assert compressor.protect_last_n == max(0, int(compression["protect_last_n"]))
    if "tail_mode" in compression:
        assert compressor.tail_mode == compression["tail_mode"]
    # A present knob holds what a compressor CONSTRUCTED with that value holds (the fresh-build definition).
    if "target_ratio" in compression:
        built = ContextCompressor(model=_MODEL, config_context_length=_CTX, quiet_mode=True,
                                  summary_target_ratio=compression["target_ratio"])
        assert compressor.summary_target_ratio == built.summary_target_ratio
    if "proactive_prune_min_result_chars" in compression:
        built = ContextCompressor(model=_MODEL, config_context_length=_CTX, quiet_mode=True,
                                  proactive_prune_min_result_chars=compression["proactive_prune_min_result_chars"])
        assert compressor.proactive_prune_min_result_chars == built.proactive_prune_min_result_chars
    if "min_tail_user_messages" in compression:  # agent_init builds at least one protected user turn
        assert compressor.min_tail_user_messages == max(1, compression["min_tail_user_messages"])
    if _MODEL in compression.get("model_thresholds", {}):
        assert compressor.threshold_percent == compression["model_thresholds"][_MODEL]
    elif "threshold" in compression:
        assert compressor.threshold_percent == compression["threshold"]
    else:
        assert compressor.threshold_percent == DEFAULT_CONFIG["compression"]["threshold"]


@given(compression=_COMPRESSION, other=_COMPRESSION)
def test_an_unchanged_config_is_a_no_op_and_a_changed_one_is_adopted(compression, other):
    """The next-turn sync is keyed on the config signature: an unchanged file leaves the live compressor
    alone (a value set since then survives), a changed one is applied."""
    session, compressor = _live_session()
    _sync(session, compression)
    compressor.threshold_tokens = 1
    _sync(session, compression)
    assert compressor.threshold_tokens == 1
    cfg_a = {"model": {"context_length": _CTX}, "compression": compression}
    cfg_b = {"model": {"context_length": _CTX}, "compression": other}
    assume(server._tui_compression_config_signature(cfg_a) != server._tui_compression_config_signature(cfg_b))
    _sync(session, other)
    assert compressor.threshold_tokens != 1


# ── compute host: late compress acks ───────────────────────────────────────────────────────────────


def _supervisor():
    import sys

    from tui_gateway.host_supervisor import HostSupervisor

    sup = HostSupervisor(argv=[sys.executable, "-c", ""], autostart=False)
    sent: list[dict] = []
    sup._send_frame = sent.append  # the compute-host child process
    sup.start = lambda: None
    return sup, sent


class LateAckRegistry(RuleBasedStateMachine):
    """Every compress request whose waiter timed out is answered exactly once: by the host's late
    ``control.ack`` / ``control.error`` / bare ``error``, by eviction past the registry cap (as a
    ``control.error``), or by a host crash (as a ``control.error``). A duplicate or unknown frame fires
    nothing, and the registry never exceeds its cap."""

    def __init__(self) -> None:
        super().__init__()
        self.sup, self.sent = _supervisor()
        self.fired: dict[str, list[dict]] = {}
        self.open: list[str] = []

    def _handler(self):
        return lambda frame: self.fired.setdefault(frame["request_id"], []).append(frame)

    @rule()
    def waiter_times_out(self):
        import queue

        before = len(self.sent)
        try:
            self.sup.control("sid", route_name="session.compress", payload={"command": "/compress"}, wait=True,
                             timeout=0.001, on_late_ack=self._handler())
        except queue.Empty:
            pass
        rid = self.sent[before]["request_id"]
        self.open.append(rid)

    @rule()
    def waiter_times_out_without_a_handler(self):
        import queue

        before = dict(self.sup._late_control_handlers)
        try:
            self.sup.control("sid", route_name="session.compress", wait=True, timeout=0.001)
        except queue.Empty:
            pass
        assert self.sup._late_control_handlers.keys() == before.keys()

    @rule(n=st.integers(min_value=1, max_value=40))
    def burst_of_registrations(self, n):
        for _ in range(n):
            rid = uuid.uuid4().hex
            self.sup._register_late_control_handler(rid, self._handler())
            self.open.append(rid)

    @precondition(lambda self: self.open)
    @rule(data=st.data(), kind=st.sampled_from(["control.ack", "control.error", "error"]))
    def host_answers_late(self, data, kind):
        rid = data.draw(st.sampled_from(self.open))
        pending = rid in self.sup._late_control_handlers
        self.sup._handle_host_frame({"type": kind, "request_id": rid, "message": "late"})
        self.sup._handle_host_frame({"type": kind, "request_id": rid, "message": "duplicate"})
        assert rid not in self.sup._late_control_handlers
        if pending:  # the host's own answer, with its type, is what the handler receives
            assert [f["type"] for f in self.fired[rid]] == [kind]

    @rule()
    def unknown_ack(self):
        self.sup._handle_host_frame({"type": "control.ack", "request_id": uuid.uuid4().hex})

    @rule()
    def host_crashes(self):
        self.sup._fail_pending_turns(reason="crash", message="compute host exited with code 1")
        assert self.sup._late_control_handlers == {}

    @invariant()
    def answered_once_or_still_registered(self):
        from tui_gateway import host_supervisor as hs

        registered = set(self.sup._late_control_handlers)
        assert len(registered) <= hs._LATE_CONTROL_MAX
        assert set(self.fired) <= set(self.open)
        for rid in self.open:
            frames = self.fired.get(rid, [])
            assert len(frames) == (0 if rid in registered else 1), rid
        assert all(f["type"] in ("control.ack", "control.error", "error") for fs in self.fired.values() for f in fs)


TestLateAckRegistry = LateAckRegistry.TestCase
TestLateAckRegistry.settings = settings(max_examples=25, stateful_step_count=12, deadline=None)


@settings(max_examples=20)
@given(registered=st.booleans(), kind=st.sampled_from(["control.ack", "control.error", "error"]),
       version=st.integers(min_value=4, max_value=99), count=st.integers(min_value=1, max_value=40))
def test_a_late_compress_ack_lands_only_on_the_session_that_is_still_open(registered, kind, version, count):
    """The late ack is the only place a compute host's rotated session key, history version and message
    count reach the gateway session; a late failure changes none of it, and an ack for a chat closed
    meanwhile is dropped."""
    agent = Summarizer(f"host-{uuid.uuid4().hex[:8]}")
    with _live_sessions((agent, [], None)) as [(sid, session)]:
        session["_compute_host_active"] = True
        if not registered:
            server._pop_session_by_id(sid)
        before = (session["session_key"], session["history_version"])
        ack = {"type": kind, "sid": sid, "request_id": "r", "route_name": "session.compress",
               "message": "provider down", "result": {"status": "compressed", "removed": 3},
               "session_key": "rotated-key", "history_version": version, "message_count": count,
               "session_info": {"model": "host-model"}}
        server._adopt_late_compute_host_compress_ack(sid, session, ack, route_name="session.compress")
        if registered and kind == "control.ack":
            assert (session["session_key"], session["history_version"]) == ("rotated-key", version)
            assert session["_metadata_message_count"] == count
        else:
            assert (session["session_key"], session["history_version"]) == before


@given(ceilings=st.lists(st.integers(min_value=1, max_value=5_000), min_size=2, max_size=4))
def test_compute_host_compress_wait_covers_the_ceiling_within_the_rpc_bounds(ceilings):
    """The RPC waiter outlasts the compaction the host may still run (its total ceiling plus slack), never
    under the historical 120s floor nor over the RPC-safe cap, and a longer ceiling never waits less."""
    from agent.compaction.conversation_compression import resolve_context_compression_timeouts

    waits = []
    for ceiling in sorted(ceilings):
        cfg = {"compression": {"context_total_ceiling_seconds": ceiling}}
        wait = server._compute_host_compress_wait_seconds(cfg)
        _idle, resolved = resolve_context_compression_timeouts(cfg["compression"])
        assert wait == min(max(resolved + 30.0, 120.0), server._COMPUTE_HOST_COMPRESS_WAIT_CAP_SECS)
        waits.append(wait)
    assert waits == sorted(waits)


# ── model switch: preflight compression warning ────────────────────────────────────────────────────


@_SLOW
@given(turns=st.integers(min_value=0, max_value=60), words=st.integers(min_value=50, max_value=3_000),
       new_ctx=st.sampled_from([64_000, 128_000, 200_000, 1_000_000]), enabled=st.booleans(),
       existing=st.sampled_from([None, "", "expensive model"]))
@example(turns=40, words=3_000, new_ctx=64_000, enabled=True, existing="expensive model")  # warns, shrinking window
@example(turns=40, words=3_000, new_ctx=200_000, enabled=True, existing=None)  # warns, same window
@example(turns=40, words=3_000, new_ctx=1_000_000, enabled=True, existing="expensive model")  # fits: untouched
def test_switch_guard_merges_the_preflight_warning_into_the_existing_one(turns, words, new_ctx, enabled,
                                                                           existing):
    """A switch warns about the next message's preflight compression only when auto-compression is on and
    the session's estimated size reaches the new route's trigger; the warning keeps any earlier warning
    (joined, never replaced), names a shrinking window, and an untriggered switch leaves the message alone."""
    from hermes_cli.model_switch import ModelSwitchResult

    compressor = ContextCompressor(model="big-model", threshold_percent=0.5, protect_first_n=3, protect_last_n=20,
                                   quiet_mode=True, config_context_length=200_000)
    agent = LiveAgent(compressor)
    agent.model, agent.provider, agent.base_url, agent.api_key = "big-model", "openrouter", "", ""
    agent.compression_enabled = enabled
    agent._cached_system_prompt, agent.tools = "", None
    messages = [{"role": ("user", "assistant")[i % 2], "content": "word " * words} for i in range(turns)]
    result = ModelSwitchResult(success=True, new_model="small-model", target_provider="openrouter",
                               provider_changed=False, api_key="k", base_url="https://example.com/v1",
                               api_mode="chat_completions", provider_label="openrouter", model_info=None)
    result.warning_message = existing
    from hermes_cli.context_switch_guard import _estimate_tokens, merge_preflight_compression_warning

    estimate = _estimate_tokens(agent, messages)
    merge_preflight_compression_warning(
        result, agent=agent, messages=messages, config={"model": {
            "default": "small-model", "provider": "openrouter", "base_url": "https://example.com/v1",
            "context_length": new_ctx}})
    warned = result.warning_message != existing
    if not enabled or estimate is None:
        assert not warned
        return
    if estimate < new_ctx * 0.25:
        assert not warned  # far below any trigger the new window can carry
    if estimate >= new_ctx:
        assert warned  # past the whole window: the next message must compress first
    if not warned:
        return
    added = result.warning_message
    if existing:
        assert added.startswith(f"{existing} | ")
        added = added[len(existing) + 3:]
    assert "preflight compression" in added and f"{estimate:,}" in added
    assert ("shrinks" in added) is (new_ctx < 200_000)
