"""C22 tests: supervisor-side title fixes (evaluator titles; cycle-end child titles)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli.mission import archive as archive_mod
from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import Supervisor, child_title_prefix, mission_slug
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, TitleSource

POLL = 0.01
_real_sleep = time.sleep
SLUG = "missions-view"


class _Proc:
    def __init__(self, rc: int = 0, out: str = "") -> None:
        self._rc = rc
        self.pid = 2147483000
        self.returncode = rc
        self.stdout = None

    def poll(self) -> int:
        return self._rc

    def wait(self, timeout: float | None = None) -> int:
        return self._rc

    def send_signal(self, sig: int) -> None:
        pass

    def kill(self) -> None:
        pass

    def terminate(self) -> None:
        pass


class _Runner:
    def __init__(self, out: str = "") -> None:
        self.out = out
        self.envs: list[dict] = []

    def spawn(self, argv, env=None, stdout=None):
        self.envs.append(dict(env or {}))
        if stdout is not None and self.out:
            stdout.write(self.out)
            stdout.flush()
        return _Proc(0, self.out)


@pytest.fixture
def store_handle(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "executor-profile"
    home.mkdir(parents=True, exist_ok=True)
    handle = open_persistence(profile_scope(home=home), eager=True)
    monkeypatch.setattr(archive_mod, "open_profile_sessions", lambda _profile: handle.sessions)
    monkeypatch.setattr(archive_mod, "open_profile_persistence", lambda _profile: handle)
    yield handle
    try:
        handle.close()
    except Exception:
        pass


def _mission(tmp_path, slug=SLUG):
    store = MissionStore.init(slug, root=tmp_path / "missions")
    store.goal.write_text(
        "# Goal: test goal\n\n## Constraints\n- x\n\n## Acceptance criteria\n- y\n\n## Done means\n- z\n",
        encoding="utf-8",
    )
    return store


def _sup(tmp_path, runner=None):
    store = _mission(tmp_path)
    return Supervisor(store, runner=runner or _Runner(), poll_interval=POLL, notifier=lambda _t: None)


def _log(store) -> str:
    return (store.run / "supervisor.log").read_text(encoding="utf-8-sig")


# ---------------------------------------------------------------- evaluator titles (2a)


def test_capture_titles_an_untitled_evaluator_row(tmp_path, store_handle):
    store_handle.sessions.create(NewSession(session_id="ev-1", source="oneshot"))
    sup = _sup(tmp_path)
    sup.state["evaluator_profile"] = "mission-evaluator"
    sup._capture_evaluator_session_id("noise\nsession_id: ev-1\n", 7)
    record = store_handle.sessions.get("ev-1")
    assert record.title == f"mission {SLUG} — evaluator d0007"
    assert record.title_source is TitleSource.USER
    assert record.display_name is None
    assert "evaluator-title | d0007: mission missions-view — evaluator d0007" in _log(sup.store)
    assert sup.state["evaluator_sessions"] == ["ev-1"]


def test_existing_evaluator_title_is_never_overwritten(tmp_path, store_handle):
    store_handle.sessions.create(NewSession(session_id="ev-2", source="oneshot"))
    store_handle.sessions.set_title("ev-2", "Operator title")
    sup = _sup(tmp_path)
    sup.state["evaluator_profile"] = "mission-evaluator"
    sup._capture_evaluator_session_id("session_id: ev-2\n", 3)
    assert store_handle.sessions.get("ev-2").title == "Operator title"


def test_evaluator_title_is_idempotent_and_covers_retry_attempts(tmp_path, store_handle):
    store_handle.sessions.create(NewSession(session_id="ev-3", source="oneshot"))
    store_handle.sessions.create(NewSession(session_id="ev-4", source="oneshot"))
    sup = _sup(tmp_path)
    sup.state["evaluator_profile"] = "mission-evaluator"
    sup._capture_evaluator_session_id("session_id: ev-3\n", 9, 1)  # attempt 1
    sup._capture_evaluator_session_id("session_id: ev-4\n", 9, 2)  # retry attempt, same directive
    assert store_handle.sessions.get("ev-3").title == f"mission {SLUG} — evaluator d0009"
    assert store_handle.sessions.get("ev-4").title == f"mission {SLUG} — evaluator d0009 (ev-4)"
    log_before = _log(sup.store)
    sup._capture_evaluator_session_id("session_id: ev-3\n", 9, 1)  # again: no second write
    assert _log(sup.store) == log_before


def test_evaluator_title_error_is_logged_and_non_fatal(tmp_path, monkeypatch):
    sup = _sup(tmp_path)
    sup.state["evaluator_profile"] = "mission-evaluator"
    monkeypatch.setattr(
        archive_mod, "open_profile_sessions", lambda _p: (_ for _ in ()).throw(RuntimeError("no store"))
    )
    sup._capture_evaluator_session_id("session_id: ev-x\n", 4)  # must not raise
    assert "evaluator-title-error | d0004: RuntimeError: no store" in _log(sup.store)
    assert sup.state["evaluator_sessions"] == ["ev-x"]


# ---------------------------------------------------------------- child titles at cycle end (2b)


def _child(store_handle, sid, parent="exec-1", brief=None, end=True, title=None):
    store_handle.sessions.create(NewSession(session_id=sid, source="subagent", parent_session_id=parent))
    if brief is not None:
        store_handle.messages.append(sid, NewMessage(role="user", content=brief))
    if end:
        store_handle.sessions.end(sid, "completed")
    if title:
        store_handle.sessions.set_title(sid, title)


def test_cycle_end_titles_completed_untitled_children_then_archives(tmp_path, store_handle):
    store_handle.sessions.create(NewSession(session_id="exec-1", source="oneshot"))
    _child(store_handle, "kid-1", brief="Audit the router table\nand report the slow paths")
    _child(store_handle, "kid-2", brief=None)  # no brief text: stays untitled
    _child(store_handle, "kid-3", brief="Still running brief", end=False)  # in-flight: untouched
    _child(store_handle, "kid-4", brief="Some other brief", title="Operator child title")
    sup = _sup(tmp_path)
    sup.state["profile"] = "default"
    sup.state["executor_session"] = "exec-1"

    sup._archive_cycle_children()

    k1 = store_handle.sessions.get("kid-1")
    assert k1.title == f"mission {SLUG} — Audit the router table"
    assert k1.title_source is TitleSource.USER
    assert k1.display_name is None
    assert k1.archived is True
    k2 = store_handle.sessions.get("kid-2")
    assert k2.title is None and k2.archived is True
    k3 = store_handle.sessions.get("kid-3")
    assert k3.title is None and k3.archived is False
    k4 = store_handle.sessions.get("kid-4")
    assert k4.title == "Operator child title" and k4.archived is True
    log = _log(sup.store)
    assert "child-title | kid-1: mission missions-view — Audit the router table" in log
    assert "child-title-skip | kid-2: no brief text" in log


def test_cycle_end_child_title_collision_gets_session_id_suffix(tmp_path, store_handle):
    store_handle.sessions.create(NewSession(session_id="exec-1", source="oneshot"))
    _child(store_handle, "aaaa11", brief="Shared brief")
    _child(store_handle, "bbbb22", brief="Shared brief")
    sup = _sup(tmp_path)
    sup.state["profile"] = "default"
    sup.state["executor_session"] = "exec-1"
    sup._archive_cycle_children()
    base = f"mission {SLUG} — Shared brief"
    t_a = store_handle.sessions.get("aaaa11").title
    t_b = store_handle.sessions.get("bbbb22").title
    assert {t_a, t_b} == {base, f"{base} (aaaa11)"} or {t_a, t_b} == {base, f"{base} (bbbb22)"}


def test_cycle_end_is_idempotent_on_a_second_run(tmp_path, store_handle):
    store_handle.sessions.create(NewSession(session_id="exec-1", source="oneshot"))
    _child(store_handle, "kid-1", brief="Audit the router table")
    sup = _sup(tmp_path)
    sup.state["profile"] = "default"
    sup.state["executor_session"] = "exec-1"
    sup._archive_cycle_children()
    title_after_first = store_handle.sessions.get("kid-1").title
    sup._archive_cycle_children()
    assert store_handle.sessions.get("kid-1").title == title_after_first


def test_child_title_helpers_share_the_c19_head_cut_rule():
    from hermes_cli.mission.supervisor import brief_first_line, child_title_candidates

    assert brief_first_line("\n  First   line\t of brief \nsecond") == "First line of brief"
    assert brief_first_line(None) == ""
    prefix = child_title_prefix(mission_slug(f"/x/2026-12-19_0309_{SLUG}"))
    cands = child_title_candidates(prefix, "x" * 150, "abc123def", 100)
    assert len(cands[0]) == 100 and cands[0].startswith(f"mission {SLUG} — xxx")
    assert cands[1].endswith(" (abc123)") and len(cands[1]) <= 100
