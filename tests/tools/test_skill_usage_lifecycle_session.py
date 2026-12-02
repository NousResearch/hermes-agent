"""The ``on_skill_lifecycle`` hook must carry the session the host is running.

Memory providers that attribute skill activity to a conversation can only file an event when a
session id arrives with it.  Several emitters have no session at the call site — skill
auto-load (``agent.skill_commands``), the cron prompt build (``cron.scheduler_prompt``) and the
``installed`` emit from the Skills Hub and the ``set_state`` archived/stale/restored emits used
by the curator (``agent.curator``) and bundled sync — so the hook fired with ``session_id=""``
and those events were unattributable by construction: four of the seven emit sites in this
module.  The fix sits in the emitter rather than at each call site, so a future emitter cannot
reintroduce the gap.  The emitter now falls back to the session the host binds per
turn in ``gateway.session_context``, read *without* the ``os.environ`` fallback so a caller
outside a turn can never borrow another session's id.
"""

import contextvars
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "skills").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    import tools.skill_usage as mod

    importlib.reload(mod)
    return home


@pytest.fixture
def captured_hooks(monkeypatch):
    calls: list[dict] = []
    from hermes_cli import lifecycle

    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kwargs: calls.append(kwargs))
    return calls


def test_sessionless_emit_inherits_the_ambient_session(skills_home, captured_hooks):
    """A caller with no session in scope still reports the session of THIS turn."""
    from gateway.session_context import scoped_current_session_id
    import tools.skill_usage as mod

    with scoped_current_session_id("sess-ambient"):
        mod.bump_use("demo-skill", task_id="task-1")

    assert captured_hooks, "on_skill_lifecycle never fired"
    assert captured_hooks[-1]["session_id"] == "sess-ambient"
    assert captured_hooks[-1]["task_id"] == "task-1"


def test_emit_without_any_kwargs_inherits_the_ambient_session(skills_home, captured_hooks):
    """The ``installed`` emit passes no identity at all and still lands attributed."""
    from gateway.session_context import scoped_current_session_id
    import tools.skill_usage as mod

    with scoped_current_session_id("sess-ambient"):
        mod._emit_skill_lifecycle("demo-skill", "installed")

    assert captured_hooks[-1]["session_id"] == "sess-ambient"
    assert captured_hooks[-1]["task_id"] == ""


def test_curator_state_change_inherits_the_ambient_session(skills_home, captured_hooks):
    """``set_state`` is the curator / bundled-sync path: it emits with a ``record`` and no identity
    kwargs at all — the shape that silently lost every archived/stale/restored event."""
    from gateway.session_context import scoped_current_session_id
    import tools.skill_usage as mod

    mod.record_created("demo-skill", agent_created=True)   # only curation-eligible skills change state
    captured_hooks.clear()
    with scoped_current_session_id("sess-ambient"):
        mod.set_state("demo-skill", mod.STATE_ARCHIVED)

    assert captured_hooks, "set_state never fired on_skill_lifecycle"
    assert captured_hooks[-1]["action"] == "archived"
    assert captured_hooks[-1]["session_id"] == "sess-ambient"


def test_explicit_session_id_beats_the_ambient_session(skills_home, captured_hooks):
    """A caller that knows the session it worked for stays authoritative."""
    from gateway.session_context import scoped_current_session_id
    import tools.skill_usage as mod

    with scoped_current_session_id("sess-ambient"):
        mod.bump_use("demo-skill", task_id="task-1", session_id="sess-explicit")

    assert captured_hooks[-1]["session_id"] == "sess-explicit"


def test_no_session_outside_a_turn_never_borrows_the_process_env(skills_home, captured_hooks,
                                                                 monkeypatch):
    """Outside a bound turn the hook goes out session-less: the ambient ContextVar is unset,
    and a stale ``os.environ`` value belonging to the process (or another session) is not used."""
    monkeypatch.setenv("HERMES_SESSION_ID", "sess-stale-process-value")
    import tools.skill_usage as mod

    contextvars.Context().run(mod._emit_skill_lifecycle, "demo-skill", "loaded")

    assert captured_hooks[-1]["session_id"] == ""
