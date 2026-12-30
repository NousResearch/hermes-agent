"""C19 H1b: the supervisor exports HERMES_CHILD_TITLE_PREFIX on executor and evaluator spawns."""
from __future__ import annotations

import time
from pathlib import Path

from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import Supervisor, child_title_prefix, mission_slug

POLL = 0.01
_real_sleep = time.sleep
SLUG_DIR = "2026-12-19_0309_missions-view"
PREFIX = "mission missions-view — "


class _Proc:
    def __init__(self, rc: int, out: str = "") -> None:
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


class _CaptureRunner:
    """Records the env of every spawn; answers rc=1 with no settlement report."""

    def __init__(self) -> None:
        self.envs: list[dict] = []
        self.argv: list[list[str]] = []

    def spawn(self, argv, env=None, stdout=None):
        self.envs.append(dict(env or {}))
        self.argv.append(list(argv))
        return _Proc(1)


def _mission(tmp_path, slug):
    store = MissionStore.init(slug, root=tmp_path / "missions")
    store.goal.write_text(
        "# Goal: test goal\\n\\n## Constraints\\n- x\\n\\n## Acceptance criteria\\n- y\\n\\n## Done means\\n- z\\n",
        encoding="utf-8",
    )
    return store


def _fast_sleep(monkeypatch):
    from hermes_cli.mission import supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda _s: _real_sleep(0.002))


def test_child_title_prefix_value_matches_the_slug_rule():
    assert child_title_prefix("missions-view") == PREFIX
    assert child_title_prefix(mission_slug(f"/x/{SLUG_DIR}")) == PREFIX


def test_executor_spawn_exports_the_prefix_env(tmp_path, monkeypatch):
    _fast_sleep(monkeypatch)
    store = _mission(tmp_path, "missions-view")
    runner = _CaptureRunner()
    sup = Supervisor(store, runner=runner, poll_interval=POLL, notifier=lambda _t: None)
    sup.state["profile"] = "default"
    sup.executor_cycle()
    assert runner.envs, "the executor spawn must have happened"
    assert runner.envs[0].get("HERMES_CHILD_TITLE_PREFIX") == PREFIX


def test_evaluator_spawn_exports_the_prefix_env(tmp_path, monkeypatch):
    _fast_sleep(monkeypatch)
    store = _mission(tmp_path, "missions-view")
    runner = _CaptureRunner()
    sup = Supervisor(store, runner=runner, poll_interval=POLL, notifier=lambda _t: None)
    sup.state["profile"] = "default"
    sup.evaluate("BOOTSTRAP")
    assert runner.envs, "the evaluator spawn must have happened"
    assert runner.envs[0].get("HERMES_CHILD_TITLE_PREFIX") == PREFIX
