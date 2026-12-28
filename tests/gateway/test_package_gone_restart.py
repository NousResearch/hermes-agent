"""#168592: a gateway whose app package was deleted restarts from the new one, and only then."""

import asyncio
import shutil

import pytest

from gateway.package_gone_restart import package_gone_watcher


class _Runner:
    _running, _draining, _restart_requested = True, False, False

    def __init__(self):
        self.requests = []

    def request_restart(self, **plan):
        self._restart_requested = True
        self.requests.append(plan)


@pytest.mark.parametrize(("deleted", "newer_package", "restarts"),
                         [(True, True, 1), (False, True, 0), (True, False, 0)])
def test_only_a_deleted_package_with_a_runnable_replacement_restarts(tmp_path, deleted, newer_package, restarts):
    root = tmp_path / "Hermes_1.0.0"
    (root / "hermes_cli").mkdir(parents=True)
    for name in ("hermes_bootstrap.py", "hermes_cli/main.py"):
        (root / name).write_text("", encoding="utf-8")
    if deleted:
        shutil.rmtree(root)
    runner = _Runner()
    asyncio.run(package_gone_watcher(runner, root, poll_s=0, can_relaunch=lambda: newer_package, max_polls=5))
    assert runner.requests == [{"detached": True, "via_service": False}] * restarts


def test_a_declared_supervisor_gets_the_restart_instead_of_a_second_copy(tmp_path, monkeypatch):
    from gateway.restart import EXTERNAL_GATEWAY_SUPERVISOR_ENV
    monkeypatch.setenv(EXTERNAL_GATEWAY_SUPERVISOR_ENV, "1")
    runner = _Runner()
    asyncio.run(package_gone_watcher(runner, tmp_path / "gone", poll_s=0, can_relaunch=lambda: True, max_polls=3))
    assert runner.requests == [{"detached": False, "via_service": True}]
