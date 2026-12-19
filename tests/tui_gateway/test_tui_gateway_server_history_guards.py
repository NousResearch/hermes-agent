"""History-mutating RPC guards while a turn is running (split from test_tui_gateway_server.py)."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

from persistence.conversation.messages import ReplaceResult
import pytest
from tui_gateway import server
import threading
import time
import types
from tests.tui_gateway import test_tui_gateway_server as _base
from tests.tui_gateway.test_tui_gateway_server_rewind_and_profile_paths import _join_turn_thread

_neuter_agent_prewarm_timer = _base._neuter_agent_prewarm_timer
_reap_leaked_notification_pollers = _base._reap_leaked_notification_pollers
_ImmediateThread = _base._ImmediateThread


def _recording_threads(threads: list):
    """A ``threading.Thread`` stand-in that records constructions into *threads*.

    Workers are captured, never run: ``start()`` is a no-op and ``is_alive()``
    reports True so callers that wait on the handle proceed. Construction order
    says nothing about which worker belongs to the method under test (see
    ``_prompt_submit_threads``), so callers select by name.
    """

    class _RecordedThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    return _RecordedThread


def _prompt_submit_threads(threads: list) -> list:
    """The prompt-submit workers among the threads a test recorded.

    ``server.threading`` is the ``threading`` module itself, so patching it
    captures every thread the process constructs while the request runs --
    including unrelated background workers. On Darwin the deleted-WAL holder
    scan starts its own thread (``hermes_state_dbfile``), and it lands first,
    so construction order says nothing about which thread belongs to the
    method under test. Identify the worker by the name ``prompt.submit`` gives
    it (``prompt-submit-<sid>``).
    """
    return [thread for thread in threads if (thread.name or "").startswith("prompt-submit-")]
_dispatch_sync = _base._dispatch_sync
_route_store = _base._route_store
_session = _base._session
_written = _base._written


def test_session_undo_rejects_while_running():
    """Fix for TUI silent-drop #1: /undo must not mutate history
    while the agent is mid-turn — would either clobber the undo or
    cause prompt.submit to silently drop the agent's response."""
    server._sessions["sid"] = _session(
        running=True,
        history=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    )
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.undo", "params": {"session_id": "sid"}}
        )
        assert resp.get("error"), "session.undo should reject while running"
        assert resp["error"]["code"] == 4009
        # History must be unchanged
        assert len(server._sessions["sid"]["history"]) == 2
    finally:
        server._sessions.pop("sid", None)


def test_undo_inspects_checkpoints_off_the_rpc_reader(monkeypatch):
    session = _session(running=False, session_key="", history=[{"role": "user", "content": "hi"}])
    monkeypatch.setitem(server._sessions, "sid", session)
    inspected = []

    def inspect_hint(*args):
        inspected.append(threading.current_thread())

    monkeypatch.setattr("tui_gateway.checkpoints.undo_rollback_hint_for", inspect_hint)
    written = Queue()
    transport = types.SimpleNamespace(write=written.put)
    req = {"id": "1", "method": "session.undo", "params": {"session_id": "sid"}}
    assert server.dispatch(req, transport) is None
    assert written.get(timeout=5)["result"]["removed"] == 1
    assert len(inspected) == 1 and inspected[0] is not threading.current_thread()


def test_queued_undo_never_removes_a_newer_turn(monkeypatch):
    session = _session(running=False, session_key="", history=[{"role": "user", "content": "first"}])
    monkeypatch.setitem(server._sessions, "sid", session)
    written = Queue()
    transport = types.SimpleNamespace(write=written.put)
    release = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(server, "_pool", pool)
        pool.submit(release.wait, 10)
        try:
            req = {"id": "1", "method": "session.undo", "params": {"session_id": "sid"}}
            assert server.dispatch(req, transport) is None
            with session["history_lock"]:
                session["history"].append({"role": "user", "content": "new"})
                session["history_version"] = session.get("history_version", 0) + 1
        finally:
            release.set()
    assert session["history"][-1]["content"] == "new"
    assert written.get_nowait()["error"]["code"] == 4009


def test_undo_rejects_close_while_waiting_for_agent(monkeypatch):
    waiting, ready = threading.Event(), threading.Event()
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    session = _session(session_key="", history=history.copy(), agent_ready=ready, agent_build_started=True)
    monkeypatch.setitem(server._sessions, "sid", session)
    wait = ready.wait

    def wait_for_build(timeout):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(ready, "wait", wait_for_build)
    written = Queue()
    params = {"session_id": "sid"}
    try:
        req = {"id": "1", "method": "session.undo", "params": params}
        assert server.dispatch(req, types.SimpleNamespace(write=written.put)) is None  # ty: ignore[missing-attribute]
        assert waiting.wait(5)
        close = {"id": "2", "method": "session.close", "params": params}
        assert server.handle_request(close)["result"]["closed"]  # ty: ignore[missing-attribute]
    finally:
        ready.set()
    reply = written.get(timeout=5)
    assert session["history"] == history
    assert reply["error"]["code"] == 4001


def test_session_undo_allowed_when_idle():
    """Regression guard: when not running, /undo still works."""
    server._sessions["sid"] = _session(
        running=False,
        session_key="",
        history=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    )
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.undo", "params": {"session_id": "sid"}}
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"
        assert resp["result"]["removed"] == 2
        assert server._sessions["sid"]["history"] == []
    finally:
        server._sessions.pop("sid", None)


def test_session_compress_rejects_while_running(monkeypatch):
    server._sessions["sid"] = _session(running=True)
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.compress", "params": {"session_id": "sid"}}
        )
        assert resp.get("error")
        assert resp["error"]["code"] == 4009
    finally:
        server._sessions.pop("sid", None)


def test_rollback_restore_rejects_full_history_while_running(monkeypatch):
    """Full-history rollback must reject; file-scoped rollback still allowed."""
    server._sessions["sid"] = _session(running=True)
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "rollback.restore",
                "params": {"session_id": "sid", "hash": "abc"},
            }
        )
        assert resp.get("error"), "full-history rollback should reject while running"
        assert resp["error"]["code"] == 4009
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_history_version_mismatch_surfaces_warning(monkeypatch):
    """Fix for TUI silent-drop #2: the defensive backstop at prompt.submit
    must attach a 'warning' to message.complete when history was
    mutated externally during the turn (instead of silently dropping
    the agent's output)."""
    # Agent bumps history_version itself mid-run to simulate an external
    # mutation slipping past the guards.
    session_ref = {"s": None}

    class _RacyAgent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            # Simulate: something external bumped history_version
            # while we were running.
            with session_ref["s"]["history_lock"]:
                session_ref["s"]["history_version"] += 1
            return {
                "final_response": "agent reply",
                "messages": [{"role": "assistant", "content": "agent reply"}],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    server._sessions["sid"] = _session(agent=_RacyAgent())
    session_ref["s"] = server._sessions["sid"]
    emits: list[tuple] = []
    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: emits.append(a))

        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "hi"},
            }
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"

        # History should NOT contain the agent's output (version mismatch)
        assert server._sessions["sid"]["history"] == []

        # message.complete must carry a 'warning' so the UI / operator
        # knows the output was not persisted.
        complete_calls = [a for a in emits if a[0] == "message.complete"]
        assert len(complete_calls) == 1
        _, _, payload = complete_calls[0]
        assert "warning" in payload, (
            "message.complete must include a 'warning' field on "
            "history_version mismatch — otherwise the UI silently "
            "shows output that was never persisted"
        )
        assert (
            "not saved" in payload["warning"].lower()
            or "changed" in payload["warning"].lower()
        )
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_merges_on_model_switch_marker(monkeypatch):
    """#76870: when a model-switch marker is the only history mutation during
    a turn, the agent's output must be merged into the current history (which
    now contains the marker) instead of being discarded.

    This test covers BOTH cases:
    - No prior marker in turn-start history (first switch in a session)
    - Prior marker existed (every subsequent switch — the original PR #77274
      fix was dead code here because _append_model_switch_marker strips the
      old marker before appending the new one, producing a net-zero length
      delta that the positional slice missed).
    """
    from tui_gateway.server import _MODEL_SWITCH_MARKER_PREFIX

    session_ref = {"s": None}

    def _make_marker(model: str) -> dict:
        return {
            "role": "user",
            "content": f"{_MODEL_SWITCH_MARKER_PREFIX}{model}.]",
            "display_kind": "model_switch",
        }

    class _MarkerAgent:
        def __init__(self, new_history_state: list):
            self._new_history_state = new_history_state

        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            # Simulate _append_model_switch_marker: strip prior markers, append new one.
            with session_ref["s"]["history_lock"]:
                hist = session_ref["s"]["history"]
                hist[:] = [h for h in hist if not _is_marker(h)]
                hist.append(_make_marker("new-model"))
                session_ref["s"]["history_version"] += 1
            # result["messages"] = conversation_history + user msg + assistant reply
            return {
                "final_response": "agent reply",
                "messages": list(conversation_history) + [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "agent reply"},
                ],
            }

    def _is_marker(entry) -> bool:
        from tui_gateway.server import _is_model_switch_marker
        return _is_model_switch_marker(entry)

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    # Test both: no prior marker, and prior marker present
    for label, prior_history in [
        ("no prior marker", [{"role": "user", "content": "hello"}]),
        ("with prior marker", [
            {"role": "user", "content": "hello"},
            _make_marker("old-model"),
            {"role": "assistant", "content": "hi there"},
        ]),
    ]:
        server._sessions["sid"] = _session(
            agent=_MarkerAgent([]),
            history=list(prior_history),
        )
        session_ref["s"] = server._sessions["sid"]
        emits: list[tuple] = []
        try:
            monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
            monkeypatch.setattr(server, "_get_usage", lambda _a: {})
            monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
            monkeypatch.setattr(server, "_emit", lambda *a: emits.append(a))

            resp = server.handle_request(
                {
                    "id": "1",
                    "method": "prompt.submit",
                    "params": {"session_id": "sid", "text": "hi"},
                }
            )
            assert resp.get("result"), f"[{label}] got error: {resp.get('error')}"

            final_history = server._sessions["sid"]["history"]

            # The agent's new messages must be present in the persisted history.
            assistant_msgs = [
                e for e in final_history
                if isinstance(e, dict) and e.get("role") == "assistant"
                and e.get("content") == "agent reply"
            ]
            assert len(assistant_msgs) == 1, (
                f"[{label}] agent output was not merged into history "
                f"(got {len(assistant_msgs)} assistant 'agent reply' messages)"
            )

            # The model-switch marker must be present.
            markers = [e for e in final_history if _is_marker(e)]
            assert len(markers) == 1, (
                f"[{label}] expected exactly 1 model-switch marker, got {len(markers)}"
            )
            assert "new-model" in markers[0]["content"]

            # No warning should be surfaced — the merge succeeded.
            complete_calls = [a for a in emits if a[0] == "message.complete"]
            assert len(complete_calls) == 1
            _, _, payload = complete_calls[0]
            assert "warning" not in payload, (
                f"[{label}] merge path should not surface a warning"
            )
        finally:
            server._sessions.pop("sid", None)


def test_prompt_submit_merges_on_personality_pivot_marker(monkeypatch):
    """A personality pivot injected mid-turn must merge like a model switch.

    `/personality` applies immediately — there is no deferred queue for it the
    way `pending_model_switch` defers a mid-turn model change — so choosing a
    personality while a turn is running bumps `history_version` from the RPC
    thread. The mid-turn reconciliation only recognized the model-switch
    marker, so the pivot read as a genuine desync and the finished turn was
    dropped from session history: the user saw the reply and it was never
    stored (#82756).
    """
    session_ref: dict[str, dict | None] = {"s": None}

    class _PivotAgent:
        def run_conversation(
            self, prompt, conversation_history=None, stream_callback=None, **_kwargs
        ):
            # Real injection point, mid-turn, exactly as the personality RPC
            # would reach it from the other thread.
            server._apply_personality_to_session(
                "sid", session_ref["s"], "Answer tersely.", "terse"
            )
            return {
                "final_response": "agent reply",
                "messages": list(conversation_history)
                + [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "agent reply"},
                ],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    server._sessions["sid"] = _session(
        agent=_PivotAgent(),
        history=[{"role": "user", "content": "hello"}],
    )
    session_ref["s"] = server._sessions["sid"]
    emits: list[tuple] = []
    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_session_info", lambda *a, **k: {})
        monkeypatch.setattr(server, "_emit", lambda *a: emits.append(a))

        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "hi"},
            }
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"

        final_history = server._sessions["sid"]["history"]

        assistant_msgs = [
            e
            for e in final_history
            if isinstance(e, dict)
            and e.get("role") == "assistant"
            and e.get("content") == "agent reply"
        ]
        assert len(assistant_msgs) == 1, (
            "the personality pivot discarded the finished turn instead of "
            f"merging it (got {len(assistant_msgs)} assistant replies)"
        )

        pivots = [
            e
            for e in final_history
            if isinstance(e, dict) and e.get("display_kind") == "personality_switch"
        ]
        assert len(pivots) == 1, f"expected exactly 1 pivot, got {len(pivots)}"

        complete_calls = [a for a in emits if a[0] == "message.complete"]
        assert len(complete_calls) == 1
        _, _, payload = complete_calls[0]
        assert "warning" not in payload, "merge path should not surface a warning"
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_sanitizes_bracketed_paste_before_agent(monkeypatch):
    """prompt.submit must sanitize corrupted user text before run_conversation."""
    captured: dict[str, str] = {}

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            captured["prompt"] = prompt
            return {
                "final_response": "ok",
                "messages": [{"role": "assistant", "content": "ok"}],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **kw):
            self._target = target

        def start(self):
            self._target()

    corrupted = "hello[" + "~[[e" * 8
    server._sessions["sid"] = _session(agent=_Agent())
    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_start_agent_build", lambda *a, **k: None)
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda *a, **k: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda *a, **k: None)

        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": corrupted},
            }
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"
        assert captured["prompt"] == "hello"
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_history_version_match_persists_normally(monkeypatch):
    """Regression guard: the backstop does not affect the happy path."""

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            return {
                "final_response": "reply",
                "messages": [{"role": "assistant", "content": "reply"}],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    server._sessions["sid"] = _session(agent=_Agent())
    emits: list[tuple] = []
    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: emits.append(a))

        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "hi"},
            }
        )
        assert resp.get("result")

        # History was written
        assert server._sessions["sid"]["history"] == [
            {"role": "assistant", "content": "reply"}
        ]
        assert server._sessions["sid"]["history_version"] == 1

        # No warning should be attached
        complete_calls = [a for a in emits if a[0] == "message.complete"]
        assert len(complete_calls) == 1
        _, _, payload = complete_calls[0]
        assert "warning" not in payload
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_snapshots_history_after_pending_model_switch(monkeypatch):
    marker = {"role": "user", "content": "[model switched]"}
    seen = {}

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, **_kwargs):
            seen["history"] = conversation_history
            return {
                "final_response": "reply",
                "messages": [
                    *(conversation_history or []),
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "reply"},
                ],
            }

    class _ImmediateThread:
        def __init__(self, target=None, **_kwargs):
            self._target = target

        def start(self):
            self._target()

    def _apply_pending(_sid, session):
        with session["history_lock"]:
            session["history"].append(marker)
            session["history_version"] += 1

    server._sessions["sid"] = _session(agent=_Agent())
    server._sessions["sid"]["pending_model_switch"] = {"raw": "new-model"}
    emits = []
    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_apply_pending_model_switch", _apply_pending)
        monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda *_a: None)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda *_a: "")
        monkeypatch.setattr(server, "_emit", lambda *a: emits.append(a))

        server.handle_request(
            {"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": "hi"}}
        )

        assert seen["history"] == [marker]
        assert server._sessions["sid"]["history"][-1] == {
            "role": "assistant", "content": "reply"
        }
        complete = [a for a in emits if a[0] == "message.complete"]
        assert "warning" not in complete[0][2]
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_can_truncate_before_user_ordinal(monkeypatch):
    """Desktop user-message edits should restart the turn from the edited user."""

    seen = {}

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            seen["prompt"] = prompt
            seen["history"] = conversation_history
            return {
                "final_response": "edited reply",
                "messages": [
                    *(conversation_history or []),
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "edited reply"},
                ],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    original_history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "first reply"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "second reply"},
    ]
    server._sessions["sid"] = _session(agent=_Agent(), history=original_history)

    class _StubDb:
        def __init__(self):
            self.replaced = []

        def read_conversation(self, *_args, **_kwargs):
            return ()

        def replace_transcript(self, session_id, messages, mode, reject_active_turn_lease=False):
            self.replaced.append((session_id, list(messages)))
            return ReplaceResult(rows=())

    stub_db = _StubDb()

    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_get_db", lambda: stub_db)
        _route_store(monkeypatch, messages=stub_db)

        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "sid",
                    "text": "edited second",
                    "truncate_before_user_ordinal": 1,
                    "confirm_truncate": True,
                },
            }
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"

        assert seen["prompt"] == "edited second"
        assert seen["history"] == original_history[:2]
        assert server._sessions["sid"]["history"] == [
            *original_history[:2],
            {"role": "user", "content": "edited second"},
            {"role": "assistant", "content": "edited reply"},
        ]
        assert server._sessions["sid"]["history_version"] == 2
        assert stub_db.replaced == [("session-key", _written(original_history[:2]))]
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_truncation_signals_busy_instead_of_queueing(monkeypatch):
    """#113942: editing a message while the turn it belongs to is still running

    must not be silently absorbed as a steered correction or a plain follow-up
    queued to run AFTER the live turn — both would drop the truncation and
    leave the original (un-edited) turn's reply intact, which reads to the
    user as "my edit was rejected". It must surface as the same "session busy"
    (4009) the desktop client's edit path already retries through (interrupt,
    then poll) until the turn actually clears.
    """
    agent = types.SimpleNamespace()  # no redirect/steer support -> would fall to queue+interrupt
    server._sessions["sid"] = _session(agent=agent, running=True)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "sid",
                    "text": "edited while thinking",
                    "truncate_before_user_ordinal": 0,
                    "confirm_truncate": True,
                    "confirm_empty_truncate": True,
                },
            }
        )

        assert resp.get("error", {}).get("code") == 4009
        # The edit must not have been silently accepted as a queued follow-up.
        assert server._sessions["sid"].get("queued_prompt") is None
        assert server._sessions["sid"]["running"] is True
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_truncation_refuses_redirect_of_live_turn():
    """The redirect-capable agent (the Desktop's normal case) is the branch that silently
    absorbed the edit: `busy_input_mode=interrupt` turned the rewind into a mid-turn
    redirect and left the un-edited transcript in place."""
    redirected = []
    agent = types.SimpleNamespace(
        _supports_active_turn_redirect=True, redirect=lambda text: redirected.append(text) or True)
    server._sessions["sid"] = _session(agent=agent, running=True, history=[{"role": "user", "content": "original"}])

    try:
        resp = server.handle_request({
            "id": "1", "method": "prompt.submit",
            "params": {"session_id": "sid", "text": "edited while thinking", "truncate_before_user_ordinal": 0,
                       "confirm_truncate": True, "confirm_empty_truncate": True}})

        assert resp.get("error", {}).get("code") == 4009
        assert redirected == []
        assert server._sessions["sid"]["history"] == [{"role": "user", "content": "original"}]
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_refuses_turn_when_truncate_persist_fails(monkeypatch):
    """If replace_messages fails during edit/regenerate truncate, do not run the turn.

    Memory-first + fail-open left session['history'] short while state.db kept
    the old tail. The agent flush then appends the new exchange on top of the
    'undone' turns — durable zombie history. Write first; on failure leave
    memory and DB unchanged and return 5008.
    """
    original_history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "first reply"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "second reply"},
    ]
    sess = _session(history=list(original_history))
    server._sessions["trunc-fail-sid"] = sess

    class _FailDb:
        def read_conversation(self, *_args, **_kwargs):
            return ()

        def replace_transcript(self, session_id, messages, mode, reject_active_turn_lease=False):
            raise OSError("disk full")

    monkeypatch.setattr(server, "_get_db", lambda: _FailDb())
    _route_store(monkeypatch, messages=_FailDb())
    monkeypatch.setattr(
        server, "_start_inflight_turn", lambda *a, **k: pytest.fail("must not start a turn")
    )
    monkeypatch.setattr(
        server, "_start_agent_build", lambda *a, **k: pytest.fail("must not start a turn")
    )

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "trunc-fail-sid",
                    "text": "edited second",
                    "truncate_before_user_ordinal": 1,
                    "confirm_truncate": True,
                },
            }
        )
        assert "error" in resp
        assert resp["error"]["code"] == 5008
        # Memory left intact — same list contents as before the refused cut.
        assert sess["history"] == original_history
        assert sess["history_version"] == 0
        assert sess.get("running") is not True
    finally:
        server._sessions.pop("trunc-fail-sid", None)


def test_prompt_submit_truncate_ordinal_skips_display_kind_rows(monkeypatch):
    """truncate_before_user_ordinal must count only real user turns.

    display_kind timeline rows (model_switch, async_delegation_complete, …)
    are role=user but no client counts them as user turns. Without the
    filter, a trailing marker shifts the ordinal so the wrong message is
    targeted for truncation.
    """

    seen = {}

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            seen["prompt"] = prompt
            seen["history"] = conversation_history
            return {
                "final_response": "reply",
                "messages": [
                    *(conversation_history or []),
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "reply"},
                ],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    original_history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "first reply"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "second reply"},
        {
            "role": "user",
            "content": "background agent finished",
            "display_kind": "async_delegation_complete",
        },
    ]
    server._sessions["sid"] = _session(agent=_Agent(), history=original_history)

    class _StubDb:
        def __init__(self):
            self.replaced = []

        def read_conversation(self, *_args, **_kwargs):
            return ()

        def replace_transcript(self, session_id, messages, mode, reject_active_turn_lease=False):
            self.replaced.append((session_id, list(messages)))
            return ReplaceResult(rows=())

    stub_db = _StubDb()

    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_get_db", lambda: stub_db)
        _route_store(monkeypatch, messages=stub_db)

        # ordinal=1 means "truncate before the 2nd-from-last real user turn"
        # which is "first". The display_kind marker must NOT shift the ordinal.
        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "sid",
                    "text": "edited first",
                    "truncate_before_user_ordinal": 1,
                    "confirm_truncate": True,
                },
            }
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"

        # With display_kind filter: user_indices = [0, 2] (indices of "first" and "second").
        # ordinal=1 → user_indices[1] = 2, truncated = history[:2] = [first, first reply].
        # Without the filter: user_indices = [0, 2, 4] (includes the marker),
        # ordinal=1 → user_indices[1] = 2, same result by luck — but ordinal=0
        # would truncate to history[:0] vs history[:0], and higher ordinals shift.
        assert seen["history"] == original_history[:2], (
            f"Expected truncation to first 2 messages, got {seen['history']}"
        )
        assert stub_db.replaced == [("session-key", _written(original_history[:2]))], (
            f"Expected DB replace with first 2 messages, got {stub_db.replaced}"
        )
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_truncate_translates_display_prefix_ordinal(monkeypatch):
    """Full-lineage Desktop ordinals must truncate the tip segment (#82462).

    After compression, session["history"] is the tip while display_history_prefix
    still holds ancestor user turns the UI shows. A client ordinal that includes
    those ancestors must map into the tip, not 4018.
    """

    seen = {}

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            seen["prompt"] = prompt
            seen["history"] = conversation_history
            return {
                "final_response": "edited reply",
                "messages": [
                    *(conversation_history or []),
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "edited reply"},
                ],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    tip_history = [
        {"role": "user", "content": "post-compress A"},
        {"role": "assistant", "content": "reply A"},
        {"role": "user", "content": "post-compress B"},
        {"role": "assistant", "content": "reply B"},
    ]
    display_prefix = [
        {"role": "user", "content": "pre-compress 1"},
        {"role": "assistant", "content": "pre reply 1"},
        {"role": "user", "content": "pre-compress 2"},
        {"role": "assistant", "content": "pre reply 2"},
    ]
    # Desktop lineage: pre1=0, pre2=1, postA=2, postB=3
    desktop_ordinal_for_post_b = 3

    server._sessions["sid"] = _session(
        agent=_Agent(),
        history=tip_history,
        display_history_prefix=display_prefix,
    )

    class _StubDb:
        def __init__(self):
            self.replaced = []

        def read_conversation(self, *_args, **_kwargs):
            # Empty durable transcript: proves this ephemeral-style session
            # may take the ordinal-only path past the durability gate.
            return ()

        def replace_transcript(self, session_id, messages, mode, reject_active_turn_lease=False):
            assert reject_active_turn_lease is True
            self.replaced.append((session_id, list(messages)))
            return ReplaceResult(rows=())

    stub_db = _StubDb()

    try:
        monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda _t, _c: "")
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_get_db", lambda: stub_db)
        _route_store(monkeypatch, messages=stub_db)

        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "sid",
                    "text": "edited post B",
                    "truncate_before_user_ordinal": desktop_ordinal_for_post_b,
                    "confirm_truncate": True,
                },
            }
        )
        assert resp.get("result"), f"got error: {resp.get('error')}"
        assert seen["prompt"] == "edited post B"
        assert seen["history"] == tip_history[:2]
        assert stub_db.replaced == [("session-key", _written(tip_history[:2]))]
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_truncate_oor_includes_structured_user_turn_count(monkeypatch):
    """4018 after compaction must carry recovery fields for Desktop (#82462)."""

    tip_history = [
        {"role": "user", "content": "post-compress A"},
        {"role": "assistant", "content": "reply A"},
    ]
    display_prefix = [
        {"role": "user", "content": "pre-compress 1"},
        {"role": "assistant", "content": "pre reply 1"},
    ]
    # Ordinal 0 points at the ancestor prefix — not editable from the tip.
    server._sessions["sid"] = _session(
        history=tip_history,
        display_history_prefix=display_prefix,
    )

    try:
        monkeypatch.setattr(
            server, "_start_inflight_turn", lambda *a, **k: pytest.fail("must not start a turn")
        )
        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "sid",
                    "text": "edit ancestor",
                    "truncate_before_user_ordinal": 0,
                    "confirm_truncate": True,
                },
            }
        )
        err = resp.get("error") or {}
        assert err.get("code") == 4018
        data = err.get("data") or {}
        assert data.get("user_turn_count") == 1
        assert data.get("ordinal") == 0
        assert data.get("segment_ordinal") == -1
        assert data.get("prefix_user_count") == 1
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_row_id_accepts_full_lineage_ordinal(monkeypatch):
    """Desktop sends rowId + a full-lineage ordinal; both must agree (#82462).

    After compression the client's visible-user ordinal counts the ancestor
    prefix turns while the gateway resolves the row id tip-relative. The
    reconcile cross-check must treat `tip_ordinal + prefix_user_count` as
    agreement, not #82756 drift — and the cut stays aimed by the row id.
    """
    from agent.context_compressor import (
        HISTORICAL_TASK_HEADING,
        SUMMARY_PREFIX,
        _SUMMARY_END_MARKER,
    )

    tip_history = [
        {"_row_id": 501, "role": "user", "content": "post-compress A"},
        {"_row_id": 502, "role": "assistant", "content": "reply A"},
        {"_row_id": 503, "role": "user", "content": "post-compress B"},
        {"_row_id": 504, "role": "assistant", "content": "reply B"},
    ]
    display_prefix = [
        {"role": "user", "content": "pre-compress 1"},
        {"role": "assistant", "content": "pre reply 1"},
        {
            # Legacy pure handoffs did not always carry display_kind=hidden.
            # They are physically user rows but not visible/user-originated
            # turns, so they must not shift the Desktop lineage ordinal.
            "role": "user",
            "content": (
                f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\nold task\n\n"
                f"{_SUMMARY_END_MARKER}"
            ),
        },
        {"role": "user", "content": "pre-compress 2"},
        {"role": "assistant", "content": "pre reply 2"},
    ]

    replaced = []

    class _FakeDB:
        def replace_messages(
            self,
            key,
            messages,
            active_only=False,
            archive_dropped=False,
            reject_active_turn_lease=False,
        ):
            assert reject_active_turn_lease is True
            replaced.append((key, list(messages)))

    sess = _session(history=list(tip_history), display_history_prefix=display_prefix)
    server._sessions["lineage-row-sid"] = sess
    monkeypatch.setattr(server, "_get_db", lambda: _FakeDB())
    monkeypatch.setattr(server, "_start_agent_build", lambda *a, **k: None)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {
                    "session_id": "lineage-row-sid",
                    "text": "edited post B",
                    # Row id resolves to tip ordinal 1; the client counted the
                    # 2 ancestor user turns, so its lineage ordinal is 3.
                    "truncate_before_row_id": 503,
                    "truncate_before_user_ordinal": 3,
                    "confirm_truncate": True,
                },
            }
        )
        assert resp.get("error") is None, f"got error: {resp.get('error')}"
        assert sess["history"] == tip_history[:2]
    finally:
        # Release the slot the first turn claimed, as _finalize_session does in
        # production. Popping alone leaks the lease, and the second session below
        # uses the same session_key -- so without this the test fences itself out
        # of its own key and never reaches the mismatch it is checking.
        # Join the turn thread first, as _teardown_popped_session does: a thread
        # that reaches admission after the release claims the slot again.
        _join_turn_thread(sess, timeout=10.0)
        server._release_active_session_slot(sess)
        server._sessions.pop("lineage-row-sid", None)

    # A genuinely stale ordinal (matches neither the tip space nor the
    # lineage space) must still refuse with the #82756 mismatch.
    sess2 = _session(history=list(tip_history), display_history_prefix=display_prefix)
    server._sessions["lineage-row-sid-2"] = sess2
    monkeypatch.setattr(
        server, "_start_agent_build", lambda *a, **k: pytest.fail("must not start a turn")
    )
    try:
        resp = server.handle_request(
            {
                "id": "2",
                "method": "prompt.submit",
                "params": {
                    "session_id": "lineage-row-sid-2",
                    "text": "edited post B",
                    "truncate_before_row_id": 503,
                    "truncate_before_user_ordinal": 2,
                    "confirm_truncate": True,
                },
            }
        )
        assert resp.get("error") is not None
        assert resp["error"]["code"] == 4030
    finally:
        server._release_active_session_slot(sess2)
        server._sessions.pop("lineage-row-sid-2", None)


def _open_request(sid, method="clarify"):
    from tui_gateway import server_requests
    req = server_requests.ServerRequest(sid, method, {})
    with server_requests._lock:
        server_requests._open[req.id] = req
    return req


def test_interrupt_only_clears_own_session_pending():
    """session.interrupt on session A withdraws A's open server→client requests (a request.cancel each)
    and must NOT touch session B's — otherwise B's clarify/sudo/secret prompt silently resolves as if
    the user cancelled it."""
    import types
    from tui_gateway import server_requests

    session_a = _session()
    session_a["agent"] = types.SimpleNamespace(interrupt=lambda: None)
    session_b = _session()
    session_b["agent"] = types.SimpleNamespace(interrupt=lambda: None)
    server._sessions["sid_a"] = session_a
    server._sessions["sid_b"] = session_b
    req_a1, req_a2, req_b = _open_request("sid_a"), _open_request("sid_a", "sudo"), _open_request("sid_b")

    try:
        resp = server.handle_request({"id": "1", "method": "session.interrupt", "params": {"session_id": "sid_a"}})
        assert resp.get("result"), f"got error: {resp.get('error')}"

        assert req_a1.event.is_set() and req_a2.event.is_set() and not req_a1.answered
        assert not req_b.event.is_set(), (
            "CRITICAL: session.interrupt on sid_a released a prompt belonging to sid_b")
        assert server_requests.open_requests("sid_a") == []
        assert [r["id"] for r in server_requests.open_requests("sid_b")] == [req_b.id]
    finally:
        server._sessions.pop("sid_a", None)
        server._sessions.pop("sid_b", None)
        server_requests.reset_for_tests()


def _wake_lease_double():
    """Owner-gated pause/resume stand-in: only the lease holder can re-arm."""
    from speech.wake_word import listener as wake_word

    state = {"lease": None, "paused": False, "resumed": []}

    def pause_listening(*, owner):
        if state["lease"] is not owner:
            return False
        state["paused"] = True
        return True

    def resume_listening(*, owner):
        if state["lease"] is not owner:
            return False
        state["paused"] = False
        state["resumed"].append(owner)
        return True

    return wake_word, state, pause_listening, resume_listening


def test_accepted_interrupt_resumes_wake_mismatch_does_not(monkeypatch):
    """An accepted interrupt re-arms the caller's paused detector; a hosted-task mismatch does not."""
    wake_word, state, pause_listening, resume_listening = _wake_lease_double()
    owner = types.SimpleNamespace(_closed=False)
    state["lease"] = owner
    session = _session(
        agent=types.SimpleNamespace(interrupt=lambda: None),
        running=True,
        _hosted_room_task={"task_id": "active"},
    )
    server._sessions["sid"] = session
    monkeypatch.setattr(wake_word, "pause_listening", pause_listening)
    monkeypatch.setattr(wake_word, "resume_listening", resume_listening)
    monkeypatch.setattr(server, "_voice_wake_owner", None)
    try:
        paused = _dispatch_sync(
            {"id": "pause", "method": "wake.pause", "params": {}}, transport=owner
        )
        mismatch = _dispatch_sync(
            {
                "id": "mismatch",
                "method": "session.interrupt",
                "params": {"session_id": "sid", "expected_hosted_task_id": "stale"},
            },
            transport=owner,
        )
        assert paused["result"]["paused"] is True
        assert mismatch["result"] == {"status": "not_interrupted", "interrupted": False}
        assert state["paused"] is True
        assert state["resumed"] == []

        accepted = _dispatch_sync(
            {"id": "ok", "method": "session.interrupt", "params": {"session_id": "sid"}},
            transport=owner,
        )
        assert accepted.get("result", {}).get("status") == "interrupted"
        assert state == {"lease": owner, "paused": False, "resumed": [owner]}
    finally:
        server._sessions.pop("sid", None)


def test_interrupt_error_after_tts_stop_still_resumes_wake(monkeypatch):
    """TTS is cut before session lookup and the compute-host call; a later error must still re-arm."""
    wake_word, state, pause_listening, resume_listening = _wake_lease_double()
    owner = types.SimpleNamespace(_closed=False)
    state["lease"] = owner
    session = _session(agent=types.SimpleNamespace(interrupt=lambda: None), running=True)
    server._sessions["sid"] = session
    monkeypatch.setattr(wake_word, "pause_listening", pause_listening)
    monkeypatch.setattr(wake_word, "resume_listening", resume_listening)
    monkeypatch.setattr(server, "_voice_wake_owner", None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _session: True)

    def _host_failed(*_args, **_kwargs):
        raise RuntimeError("host failed")

    monkeypatch.setattr(server, "_interrupt_session_turn", _host_failed)
    try:
        paused = _dispatch_sync(
            {"id": "pause", "method": "wake.pause", "params": {}}, transport=owner
        )
        missing = _dispatch_sync(
            {"id": "missing", "method": "session.interrupt", "params": {"session_id": "gone"}},
            transport=owner,
        )
        assert paused["result"]["paused"] is True
        assert missing["error"]["code"] == 4001
        assert state["paused"] is False
        assert state["resumed"] == [owner]

        _dispatch_sync({"id": "pause-2", "method": "wake.pause", "params": {}}, transport=owner)
        failed = _dispatch_sync(
            {"id": "host", "method": "session.interrupt", "params": {"session_id": "sid"}},
            transport=owner,
        )
        assert failed["result"] == {"status": "interrupted", "turn_isolation": True}
        assert state["paused"] is False
        assert state["resumed"] == [owner, owner]
    finally:
        server._sessions.pop("sid", None)


def test_interrupt_resumes_voice_wake_owner_not_a_foreign_lease(monkeypatch):
    """Interrupt resumes a voice-owned pause even when the caller differs, and leaves a foreign lease paused."""
    wake_word, state, pause_listening, resume_listening = _wake_lease_double()
    voice_owner = types.SimpleNamespace(_closed=False, role="voice")
    caller = types.SimpleNamespace(_closed=False, role="caller")
    foreign = types.SimpleNamespace(_closed=False, role="foreign")
    state["lease"] = voice_owner
    session = _session(agent=types.SimpleNamespace(interrupt=lambda: None), running=True)
    server._sessions["sid"] = session
    monkeypatch.setattr(wake_word, "pause_listening", pause_listening)
    monkeypatch.setattr(wake_word, "resume_listening", resume_listening)
    monkeypatch.setattr(server, "_voice_wake_owner", voice_owner)
    try:
        paused = _dispatch_sync(
            {"id": "pause", "method": "wake.pause", "params": {}}, transport=voice_owner
        )
        accepted = _dispatch_sync(
            {"id": "ok", "method": "session.interrupt", "params": {"session_id": "sid"}},
            transport=caller,
        )
        assert paused["result"]["paused"] is True
        assert accepted.get("result", {}).get("status") == "interrupted"
        assert state["paused"] is False
        assert any(item is voice_owner for item in state["resumed"])
        assert all(item is not caller for item in state["resumed"])

        state["lease"] = foreign
        state["paused"] = True
        state["resumed"] = []
        monkeypatch.setattr(server, "_voice_wake_owner", None)
        foreign_held = _dispatch_sync(
            {"id": "foreign", "method": "session.interrupt", "params": {"session_id": "sid"}},
            transport=caller,
        )
        assert foreign_held.get("result", {}).get("status") == "interrupted"
        assert state["paused"] is True
        assert state["resumed"] == []
    finally:
        server._sessions.pop("sid", None)


def test_run_prompt_submit_registers_turn_thread_for_interrupt(monkeypatch):
    """_run_prompt_submit must expose the actual turn thread to session.interrupt.

    prompt.submit's outer wrapper only waits for agent initialization, then
    _run_prompt_submit starts the real conversation thread. If the session keeps
    the wrapper thread handle, stop/esc sees a dead thread and never calls
    agent.interrupt() on the live turn.
    """
    calls = {"interrupted": False, "started": False}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target

        def start(self):
            calls["started"] = True

        def is_alive(self):
            return True

    agent = types.SimpleNamespace(
        interrupt=lambda: calls.__setitem__("interrupted", True),
        run_conversation=lambda *args, **kwargs: {},
    )
    session = _session(agent=agent, running=True)
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)

        server._run_prompt_submit("1", "sid", session, "hello")

        assert session.get("_run_thread") is not None
        resp = server.handle_request(
            {"id": "2", "method": "session.interrupt", "params": {"session_id": "sid"}}
        )

        assert resp.get("result"), f"got error: {resp.get('error')}"
        assert calls["interrupted"] is True
    finally:
        server._sessions.pop("sid", None)


def test_interrupt_drops_queued_prompt_for_session():
    """Explicit stop cancels a queued next turn instead of auto-draining it."""
    calls = {"interrupted": False}

    class _LiveThread:
        def is_alive(self):
            return True

    session = _session(
        agent=types.SimpleNamespace(
            interrupt=lambda: calls.__setitem__("interrupted", True)
        ),
        running=True,
        queued_prompt={"text": "next prompt", "transport": None},
        queued_prompts=[{"text": "later prompt", "image_paths": ["/tmp/later.png"], "transport": None}],
        _run_thread=_LiveThread(),
    )
    server._sessions["sid"] = session

    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.interrupt", "params": {"session_id": "sid"}}
        )

        assert resp.get("result"), f"got error: {resp.get('error')}"
        assert calls["interrupted"] is True
        assert session.get("queued_prompt") is None
        assert session.get("queued_prompts") is None
    finally:
        server._sessions.pop("sid", None)


def test_interrupt_before_agent_ready_prevents_late_turn_start(monkeypatch):
    """Stop during lazy agent startup must not start the turn after init finishes."""
    threads = []
    calls = {"run_prompt": 0}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    session = _session()
    session["agent"] = None
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda session: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda session: None)
        monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
        monkeypatch.setattr(server, "_wait_agent", lambda session, rid: None)
        monkeypatch.setattr(
            server,
            "_run_prompt_submit",
            lambda *args, **kwargs: calls.__setitem__(
                "run_prompt", calls["run_prompt"] + 1
            ),
        )

        submit = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "hello"},
            }
        )
        assert submit.get("result"), f"got error: {submit.get('error')}"
        assert session["running"] is True
        assert len(_prompt_submit_threads(threads)) == 1

        stop = server.handle_request(
            {"id": "2", "method": "session.interrupt", "params": {"session_id": "sid"}}
        )
        assert stop.get("result"), f"got error: {stop.get('error')}"

        _prompt_submit_threads(threads)[0].target()

        assert calls["run_prompt"] == 0
        assert session["running"] is False
        assert session.get("inflight_turn") is None
    finally:
        server._sessions.pop("sid", None)


def test_cancelled_turn_before_agent_ready_emits_error_event(monkeypatch):
    """A turn cancelled during lazy agent startup must surface an error event.

    Sibling of test_interrupt_before_agent_ready_prevents_late_turn_start: that
    test only asserts `_run_prompt_submit` is skipped, mocking `_emit` to a
    no-op so it cannot catch a silent drop. This test captures `_emit` and
    asserts the client receives an `error` event with a human-readable message,
    so the Desktop composer can show feedback instead of hanging on a
    `{"status":"streaming"}` reply that never produces a turn (issue #63078
    server-side half).
    """
    threads = []
    emitted = []
    calls = {"run_prompt": 0}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    session = _session()
    session["agent"] = None
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: emitted.append(args))
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda session: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda session: None)
        monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
        monkeypatch.setattr(server, "_wait_agent", lambda session, rid: None)
        monkeypatch.setattr(
            server,
            "_run_prompt_submit",
            lambda *args, **kwargs: calls.__setitem__(
                "run_prompt", calls["run_prompt"] + 1
            ),
        )

        submit = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "hello"},
            }
        )
        assert submit.get("result"), f"got error: {submit.get('error')}"
        assert session["running"] is True

        # User hits Stop while the agent is still building.
        stop = server.handle_request(
            {"id": "2", "method": "session.interrupt", "params": {"session_id": "sid"}}
        )
        assert stop.get("result"), f"got error: {stop.get('error')}"
        assert session.get("_turn_cancel_requested") is True

        # The deferred run thread now wakes up; without the emit it would bail
        # silently and the Desktop would never learn the turn was dropped.
        _prompt_submit_threads(threads)[0].target()

        assert calls["run_prompt"] == 0
        assert session["running"] is False
        assert session.get("inflight_turn") is None
        # Exactly one error event addressed to this session.
        error_events = [e for e in emitted if e and len(e) >= 2 and e[0] == "error" and e[1] == "sid"]
        assert len(error_events) == 1, f"expected one error event, got: {emitted}"
        msg = error_events[0][2].get("message", "")
        assert "cancelled" in msg.lower(), f"unexpected message: {msg}"
    finally:
        server._sessions.pop("sid", None)


def test_session_not_running_before_agent_ready_emits_error_event(monkeypatch):
    """When `running` is cleared by something other than an explicit interrupt
    (e.g. a concurrent session.create race that resets the flag), the deferred
    run thread must still emit an error event rather than disappearing silently.
    """
    threads = []
    emitted = []
    calls = {"run_prompt": 0}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    session = _session()
    session["agent"] = None
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: emitted.append(args))
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda session: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda session: None)
        monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
        monkeypatch.setattr(server, "_wait_agent", lambda session, rid: None)
        monkeypatch.setattr(
            server,
            "_run_prompt_submit",
            lambda *args, **kwargs: calls.__setitem__(
                "run_prompt", calls["run_prompt"] + 1
            ),
        )

        submit = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "hello"},
            }
        )
        assert submit.get("result"), f"got error: {submit.get('error')}"
        assert session["running"] is True

        # Simulate a concurrent path clearing `running` without setting the
        # cancel flag (the other branch of the guard).
        with session["history_lock"]:
            session["running"] = False

        _prompt_submit_threads(threads)[0].target()

        assert calls["run_prompt"] == 0
        assert session.get("inflight_turn") is None
        error_events = [e for e in emitted if e and len(e) >= 2 and e[0] == "error" and e[1] == "sid"]
        assert len(error_events) == 1, f"expected one error event, got: {emitted}"
        msg = error_events[0][2].get("message", "")
        assert msg.strip(), f"empty error message: {emitted}"
    finally:
        server._sessions.pop("sid", None)


def test_slow_agent_build_delivers_prompt_instead_of_timing_out(monkeypatch):
    """#63078 server-side half: a deferred build slower than the old 30s
    ``_wait_agent`` cliff must NOT eat the first message. The patient wait
    keeps the pending prompt attached and delivers it as soon as the
    still-running build completes."""
    threads = []
    emitted = []
    calls = {"run_prompt": 0}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    ready = threading.Event()
    session = _session(agent_ready=ready)
    session["agent"] = None
    server._sessions["sid"] = session

    # The build "completes" only after the wait loop has already gone through
    # several empty slices — i.e. well past what a single fixed-timeout wait
    # slice would tolerate.
    slices = {"n": 0}

    class _SlowReady:
        def wait(self, timeout=None):
            slices["n"] += 1
            if slices["n"] >= 3:
                ready.set()
                session["agent"] = types.SimpleNamespace()
                return True
            return False

        def is_set(self):
            return ready.is_set()

    session["agent_ready"] = _SlowReady()

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: emitted.append(args))
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda session: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda session: None)
        monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
        monkeypatch.setattr(
            server,
            "_run_prompt_submit",
            lambda *args, **kwargs: calls.__setitem__(
                "run_prompt", calls["run_prompt"] + 1
            ),
        )

        submit = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "first message"},
            }
        )
        assert submit.get("result"), f"got error: {submit.get('error')}"

        _prompt_submit_threads(threads)[0].target()

        # The message was DELIVERED, not dropped, and no error event fired.
        assert calls["run_prompt"] == 1
        error_events = [e for e in emitted if e and e[0] == "error"]
        assert not error_events, f"unexpected error events: {error_events}"
    finally:
        server._sessions.pop("sid", None)


def test_slow_agent_build_emits_keyed_progress_notice(monkeypatch):
    """Past the slow threshold the patient wait must tell the user once
    (keyed notification.show) and clear the notice when the build lands —
    a long wait is acceptable, a silent one is not."""
    threads = []
    emitted = []
    calls = {"run_prompt": 0}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    ready = threading.Event()
    session = _session(agent_ready=ready)
    session["agent"] = None
    server._sessions["sid"] = session

    slices = {"n": 0}

    class _SlowReady:
        def wait(self, timeout=None):
            slices["n"] += 1
            if slices["n"] >= 3:
                ready.set()
                session["agent"] = types.SimpleNamespace()
                return True
            return False

        def is_set(self):
            return ready.is_set()

    session["agent_ready"] = _SlowReady()

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        # Every wait slice lands past the slow threshold.
        monkeypatch.setattr(server, "_AGENT_BUILD_SLOW_NOTICE_AFTER", 0.0)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: emitted.append(args))
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda session: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda session: None)
        monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
        monkeypatch.setattr(
            server,
            "_run_prompt_submit",
            lambda *args, **kwargs: calls.__setitem__(
                "run_prompt", calls["run_prompt"] + 1
            ),
        )

        submit = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "first message"},
            }
        )
        assert submit.get("result"), f"got error: {submit.get('error')}"

        _prompt_submit_threads(threads)[0].target()

        assert calls["run_prompt"] == 1
        shows = [e for e in emitted if e and e[0] == "notification.show" and e[1] == "sid"]
        clears = [e for e in emitted if e and e[0] == "notification.clear" and e[1] == "sid"]
        # Exactly one keyed notice, replaced-in-place semantics, then cleared.
        assert len(shows) == 1, f"expected one slow-build notice, got: {shows}"
        assert shows[0][2].get("key") == server._AGENT_BUILD_SLOW_NOTICE_KEY
        assert len(clears) == 1 and clears[0][2].get("key") == server._AGENT_BUILD_SLOW_NOTICE_KEY
    finally:
        server._sessions.pop("sid", None)


def test_agent_build_failure_surfaces_error_and_drops_turn(monkeypatch):
    """When the build itself FAILS (agent_error set when ready fires), the
    prompt must not run and the failure must reach the client as a visible
    error event — never a silent drop.

    prompt.submit retries a completed failed build once (fresh provider
    resolution un-wedges sessions whose failure cause was fixed), so the
    build stub here is a faithful failing build: it sets agent_error and
    fires the session's CURRENT ready event (the retry installs a new one).
    A no-op stub would leave that event unset and hang the patient wait."""
    threads = []
    emitted = []
    calls = {"run_prompt": 0}

    class _FakeThread:
        def __init__(self, target=None, daemon=None, name=None, **_thread_options):
            self.target = target
            self.name = name
            threads.append(self)

        def start(self):
            return None

        def is_alive(self):
            return True

    ready = threading.Event()
    ready.set()  # build finished...
    session = _session(agent_ready=ready)
    session["agent"] = None
    session["agent_error"] = "No LLM provider configured"  # ...but failed
    server._sessions["sid"] = session

    def _failing_build(sid, session):
        session["agent_error"] = "No LLM provider configured"
        session["agent_ready"].set()

    try:
        monkeypatch.setattr(server.threading, "Thread", _FakeThread)
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: emitted.append(args))
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda session: None)
        monkeypatch.setattr(server, "_persist_branch_seed", lambda session: None)
        monkeypatch.setattr(server, "_start_agent_build", _failing_build)
        monkeypatch.setattr(
            server,
            "_run_prompt_submit",
            lambda *args, **kwargs: calls.__setitem__(
                "run_prompt", calls["run_prompt"] + 1
            ),
        )

        submit = server.handle_request(
            {
                "id": "1",
                "method": "prompt.submit",
                "params": {"session_id": "sid", "text": "first message"},
            }
        )
        assert submit.get("result"), f"got error: {submit.get('error')}"

        _prompt_submit_threads(threads)[0].target()

        assert calls["run_prompt"] == 0
        assert session["running"] is False
        # #71184 upgraded failure delivery from a bare "error" event to a
        # terminal message.complete frame (status=error, recoverable) so
        # failed turns are retained as replayable inflight snapshots. The
        # contract this test pins is unchanged: the build failure must reach
        # the client VISIBLY — never a silent drop.
        failure_frames = [
            e
            for e in emitted
            if e
            and e[0] in ("error", "message.complete")
            and e[1] == "sid"
            and (
                "No LLM provider configured" in str(e[2].get("message", ""))
                or "No LLM provider configured" in str(e[2].get("error", ""))
                or "No LLM provider configured" in str(e[2].get("text", ""))
            )
        ]
        assert len(failure_frames) == 1, f"expected one visible failure frame, got: {emitted}"
        frame = failure_frames[0]
        if frame[0] == "message.complete":
            assert frame[2].get("status") == "error"
    finally:
        server._sessions.pop("sid", None)


def test_dead_build_thread_fails_fast_not_full_cap(monkeypatch):
    """A build thread that died without setting agent_ready means the build
    died hard — the waiter must fail promptly with a visible error instead of
    sitting out the full wait cap on a corpse."""
    emitted = []

    class _DeadThread:
        def is_alive(self):
            return False

    ready = threading.Event()  # never set
    session = _session(agent_ready=ready)
    session["agent"] = None
    session["running"] = True
    session["_agent_build_thread"] = _DeadThread()
    session["agent_error"] = "agent init failed: boom"
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: emitted.append(args))
        # Short slices so the test is fast; the dead-thread check fires on the
        # first empty slice, far below the cap.
        monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.01)

        start = time.monotonic()
        err = server._wait_agent_for_prompt(session, "rid-1", "sid")
        elapsed = time.monotonic() - start

        assert err is not None
        assert "boom" in (err.get("error") or {}).get("message", "")
        assert elapsed < 5.0, f"dead-thread detection took {elapsed:.1f}s"
    finally:
        server._sessions.pop("sid", None)


def test_wait_agent_for_prompt_honors_cancel_mid_wait(monkeypatch):
    """A cancel arriving during the patient wait must end it promptly and
    return None (the caller's cancel branch owns the user-visible event)."""
    ready = threading.Event()  # never set
    session = _session(agent_ready=ready)
    session["agent"] = None
    session["running"] = True
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.01)

        def cancel_soon():
            time.sleep(0.05)
            with session["history_lock"]:
                session["_turn_cancel_requested"] = True

        canceller = threading.Thread(target=cancel_soon)
        canceller.start()
        start = time.monotonic()
        err = server._wait_agent_for_prompt(session, "rid-1", "sid")
        elapsed = time.monotonic() - start
        canceller.join()

        assert err is None
        assert elapsed < 5.0, f"cancel honored only after {elapsed:.1f}s"
    finally:
        server._sessions.pop("sid", None)


def test_agent_build_wait_cap_config_override(monkeypatch):
    """agent.build_wait_timeout in config.yaml overrides the default cap;
    invalid/absent values fall back to 600s."""
    monkeypatch.setattr(server, "_load_cfg", lambda: {"agent": {"build_wait_timeout": 90}})
    assert server._agent_build_wait_cap() == 90.0

    monkeypatch.setattr(server, "_load_cfg", lambda: {"agent": {}})
    default_cap = server._agent_build_wait_cap()
    assert default_cap > 0 and default_cap != 90.0

    monkeypatch.setattr(server, "_load_cfg", lambda: {"agent": {"build_wait_timeout": 0}})
    assert server._agent_build_wait_cap() == default_cap

    monkeypatch.setattr(server, "_load_cfg", lambda: {"agent": {"build_wait_timeout": "nonsense"}})
    assert server._agent_build_wait_cap() == default_cap


def test_wait_agent_for_prompt_expires_at_cap(monkeypatch):
    """A genuinely hung build (thread alive, never ready) still fails at the
    bounded cap with a message that tells the user their text was not sent."""
    class _AliveThread:
        def is_alive(self):
            return True

    ready = threading.Event()  # never set
    session = _session(agent_ready=ready)
    session["agent"] = None
    session["running"] = True
    session["_agent_build_thread"] = _AliveThread()
    server._sessions["sid"] = session

    try:
        monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.01)
        monkeypatch.setattr(server, "_agent_build_wait_cap", lambda: 0.05)

        err = server._wait_agent_for_prompt(session, "rid-1", "sid")

        assert err is not None
        message = (err.get("error") or {}).get("message", "")
        assert "timed out" in message and "was not sent" in message
    finally:
        server._sessions.pop("sid", None)


def test_clear_pending_without_sid_clears_all():
    """_clear_pending(None) is the process-exit path — every open request is withdrawn, and a response for
    a withdrawn id is dropped quietly (no error frame back to the client)."""
    from tui_gateway import server_requests
    reqs = [_open_request("sid-x"), _open_request("sid-y", "sudo")]
    try:
        server._clear_pending(None)
        assert all(r.event.is_set() and not r.answered for r in reqs)
        assert server.dispatch({"jsonrpc": "2.0", "id": reqs[0].id, "result": {"answer": "late"}}) is None
    finally:
        server_requests.reset_for_tests()
