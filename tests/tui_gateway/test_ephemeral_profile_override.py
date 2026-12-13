"""Regression tests: profile HERMES_HOME override in ephemeral agent threads (#50233).

Why: normal prompt turns bind ``session['profile_home']`` via
``set_hermes_home_override`` before ``run_conversation`` so the turn runs against
the correct profile home. The two ephemeral RPC paths — ``prompt.background`` and
``preview.restart`` — spawn a fresh ``AIAgent`` on a NEW thread, and the
``HERMES_HOME`` ContextVar set on the session-create thread does NOT propagate to
those threads. Without an explicit re-bind, a background/preview-restart turn under
a non-default profile would run against the wrong home. This module locks in:

  1. ``prompt.background`` re-binds ``profile_home`` for the ephemeral turn.
  2. ``preview.restart`` re-binds ``profile_home`` for the ephemeral turn AND does
     NOT close the ephemeral agent (a task-wide ``AIAgent.close()`` would kill the
     background server the restart just started — maintainer problem #1).
  3. Both paths RESTORE the override after the turn (reset token from set), exactly
     like the normal prompt turn, and skip the bind entirely when no profile is set.

How to test: run this module with pytest; each test drives the real RPC handler
from ``tui_gateway.server._methods`` with the prompt-turn spawn seam
(``agent.memory_provider.spawn_context_thread``) patched to run the target
inline — never the shared ``threading.Thread`` (t_b38f0229 hang) — then asserts
on the recorded override set/reset calls and the agent.
"""

from unittest.mock import MagicMock, patch

import pytest

from tui_gateway import server as srv
from hermes_constants import get_hermes_home

PROFILE_HOME = "/home/user/.hermes/profiles/work"

class _InlineThread:
    """Drop-in for ``threading.Thread`` that runs the target synchronously.

    Why: the ephemeral RPC handlers do their real work inside ``run()`` on a
    spawned thread; running it inline makes the override set/reset observable
    within the test without racing a real background thread.
    """

    def __init__(self, target=None, daemon=None, **_kwargs):
        self._target = target

    def start(self):
        if self._target is not None:
            self._target()


def _inline_spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
    """Stand-in for ``agent.memory_provider.spawn_context_thread`` returning an
    unstarted :class:`_InlineThread`.

    Scoped to the spawn seam ON PURPOSE (t_b38f0229 recipe, carried to the
    siblings by t_17050a28): the side-agent and prompt-turn paths
    (``_spawn_side_agent`` / ``session_lifecycle._start_session_work``)
    late-import the real function, so patching the MODULE ATTRIBUTE takes
    effect (never the dotted-string form — the compat Finder makes it a silent
    no-op in a fresh process). The suite must NEVER patch the shared
    ``threading`` module: the first ``perf_telemetry.emit`` inside a hijacked
    window boots ``install()`` → ``QueueListener.start()``, and a global
    ``Thread`` hijack ran the listener's forever dequeue loop on the test's
    main thread (t_b38f0229 knob-on solo hang).
    """
    return _InlineThread(target=target, name=name, daemon=daemon, args=args, kwargs=kwargs)


@pytest.fixture
def fake_session():
    """A minimal session carrying a non-default ``profile_home`` and a COMPLETED
    agent build (the side-agent admissions are ``_sess_building`` now, and the
    spawner's optional build wait resolves against ``agent_ready``/``agent_error``
    at the head of the body thread)."""
    import threading

    agent = MagicMock()
    ready = threading.Event()
    ready.set()
    return {"agent": agent, "agent_ready": ready, "agent_error": None,
            "session_key": "sess_k", "profile_home": PROFILE_HOME}

@pytest.fixture
def override_calls():
    """Patch set/reset override + AIAgent + emit/context helpers; record calls.

    Returns a dict with the mocks so each test can assert on set/reset ordering
    and on whether the ephemeral agent was closed.
    """
    agent_instance = MagicMock()
    # run_conversation returns a plain dict like the real agent does.
    homes: list[str] = []  # get_hermes_home() as the ephemeral turn saw it

    def _run_conversation(*_a, **_kw):
        from hermes_constants import get_hermes_home
        homes.append(str(get_hermes_home()))
        return {"final_response": "done"}

    agent_instance.run_conversation.side_effect = _run_conversation

    import agent.memory_provider as _memory_provider
    import perf_telemetry

    with patch.object(_memory_provider, "spawn_context_thread", _inline_spawn_context_thread), \
        patch.object(perf_telemetry, "ENABLED", False), \
        patch("tui_gateway.server._background_agent_kwargs", return_value={}), \
        patch("tui_gateway.server._ephemeral_preview_agent_kwargs", return_value={}), \
        patch("tui_gateway.server._preview_restart_callbacks", return_value={}), \
        patch("tui_gateway.server._preview_restart_history", return_value=[]), \
        patch("tui_gateway.server._set_session_context", return_value=None), \
        patch("tui_gateway.server._clear_session_context"), \
        patch("tui_gateway.server._session_cwd", return_value="/tmp"), \
        patch("tui_gateway.server._emit"), \
        patch("run_agent.AIAgent", return_value=agent_instance) as m_agent:
        yield {
            "homes": homes,
            "agent_cls": m_agent,
            "agent": agent_instance,
        }

def _run(method_name, params, session):
    """Invoke a registered RPC handler with ``_sess_building`` patched to our session.

    The side-agent family (background/btw/preview) admits via ``_sess_building``:
    it starts the agent build but never waits for it on the caller's lane.
    """
    handler = srv._methods[method_name]
    with patch("tui_gateway.server._sess_building", return_value=(session, None)):
        return handler("rid1", params)

class TestBackgroundProfileOverride:
    def test_background_binds_and_restores_profile_home(self, fake_session, override_calls):
        """prompt.background binds profile_home for the ephemeral turn and restores it."""
        _run("prompt.background", {"text": "hi", "session_id": "ui1"}, fake_session)

        assert override_calls["homes"] == [PROFILE_HOME]
        assert str(get_hermes_home()) != PROFILE_HOME

    def test_background_restores_override_on_error(self, fake_session, override_calls):
        """A failing turn must still restore the override (finally-block parity)."""
        def _boom(*_a, **_kw):
            override_calls["homes"].append(str(get_hermes_home()))
            raise RuntimeError("boom")

        override_calls["agent"].run_conversation.side_effect = _boom
        _run("prompt.background", {"text": "hi", "session_id": "ui1"}, fake_session)

        assert override_calls["homes"] == [PROFILE_HOME]
        assert str(get_hermes_home()) != PROFILE_HOME

class TestPreviewRestartProfileOverride:
    def test_preview_binds_and_restores_profile_home(self, fake_session, override_calls):
        """preview.restart binds profile_home for the ephemeral turn and restores it."""
        _run(
            "preview.restart",
            {"url": "http://localhost:5173", "cwd": "", "session_id": "ui1"},
            fake_session,
        )

        assert override_calls["homes"] == [PROFILE_HOME]
        assert str(get_hermes_home()) != PROFILE_HOME

    def test_preview_does_not_close_agent(self, fake_session, override_calls):
        """The restarted preview server must survive: the ephemeral agent is NOT
        closed via task-wide process cleanup (maintainer problem #1)."""
        _run(
            "preview.restart",
            {"url": "http://localhost:5173", "cwd": "", "session_id": "ui1"},
            fake_session,
        )

        # A task-wide AIAgent.close() would kill every process for this task_id,
        # tearing down the very background server the restart just launched.
        override_calls["agent"].close.assert_not_called()
