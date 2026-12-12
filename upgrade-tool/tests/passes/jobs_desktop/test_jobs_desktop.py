"""An offline migration must not issue Desktop pause RPCs."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import Datum, detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.jobs_desktop import BINDING, VARIANTS
from hermes_upgrade.passes.machine import Machine

KEY = "cron/jobs.json"
STAMP = "2026-03-15T12:00:00+00:00"
MACHINE = Machine(
    "linux",
    POSIX,
    lambda: datetime.fromisoformat(STAMP),
    UTC,
    lambda: "",
    1,
    "test",
    lambda path: "",
    (3, 53),
    True,
    True,
)
PROMPT = 'You are running the scheduled routine "hi"'


def execute(root, target, machine=MACHINE, *, level=None):
    report = Mock(spec=api.Reporter)
    name = "jobs-desktop"
    reg = Registry(plan.PLANS, plan.PASSES, {name: replace(BINDING, machine=machine)}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, reg.steps(target))
    installation = discover(root)
    evidence = detect(installation)
    if level:
        evidence = replace(evidence, data=(Datum("root", KEY, "known", level, None, ()),))
    result = run(installation, [migration], reporter=report, evidence=evidence)
    return [c.kwargs["skipped"] for c in report.step_finished.call_args_list], result.owed


def legacy(job_id, **kwargs):
    return {
        "id": job_id,
        "name": " [BoT:a_b-9] Test ",
        "prompt": PROMPT,
        "enabled": True,
        "skills": [" a ", "a"],
        **kwargs,
    }


def seed(root, rows):
    path = root / KEY
    (path.parent / "output").mkdir(parents=True)
    path.write_text(json.dumps({"jobs": rows, "updated_at": "old"}), encoding="utf-8")
    return path


@pytest.mark.parametrize("target", ["0.20.3", "0.22.0", "1.0.2"])
@pytest.mark.parametrize("with_desktop_state", [False, True])
def test_active_legacy_jobs_await_live_desktop_request(tmp_path, target, with_desktop_state):
    assert "jobs-desktop" in registry.coverage()[target].implemented_passes
    profile = tmp_path / "profiles/fixture"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}", encoding="utf-8")
    paths = []
    for home in (tmp_path, profile):
        paths.append(seed(home, [legacy("a", state="scheduled", pending_slot={"slot": STAMP})]))
        if with_desktop_state:
            ui_state = home / "ui-preferences.json"
            ui_state.write_text(
                '{"hermes-bots":{"activeBotName":"fixture","pane":"routines"}}', encoding="utf-8"
            )
            paths.append(ui_state)
    before = [(path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) for path in paths]
    for _ in range(2):
        skipped, owed = execute(tmp_path, target)
        assert [(path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) for path in paths] == before
        assert skipped == [True, True] and not owed
