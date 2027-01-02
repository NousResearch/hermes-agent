"""A fan-out's limits come from the user's config.yaml. When that file exists but cannot be read and nothing of it
was recovered, the limits are unknown: a new fan-out is refused and starts nothing, instead of running under the
defaults as if the user had never chosen. Real files and the real config reader; only the child run is synthetic."""

from __future__ import annotations

import json
import threading

import pytest

import agent.subagents.spawn as dt
from agent.subagents import config as dcfg
from hermes_cli import config as config_module
from tests.agent.subagents.test_delegate_batch_limits import _CREDS, _Child, _entry, _parent, _tasks

SAVED = "delegation:\n  max_concurrent_children: 2\n"  # below the default, so a list of 3 is refused
BROKEN = "delegation: [unclosed\n  max_concurrent_children: 2\n"


def _cold():
    """A fresh process: nothing read yet."""
    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._LAST_EXPANDED_CONFIG_BY_PATH.clear()


def _broken_after_good_read(path, *, restart):
    path.write_text(SAVED, encoding="utf-8")
    config_module.load_config()  # a good read: leaves the in-process copy and backups/config/*.good.*
    path.write_text(BROKEN, encoding="utf-8")
    if restart:
        _cold()  # restart: only the backup survives


_STATES = {
    "absent": lambda path: path.unlink(missing_ok=True),
    "saved": lambda path: path.write_text(SAVED, encoding="utf-8"),
    "broken-cold-no-good-copy": lambda path: path.write_text(BROKEN, encoding="utf-8"),
    "broken-after-good-copy": lambda path: _broken_after_good_read(path, restart=True),
    "broken-warm": lambda path: _broken_after_good_read(path, restart=False),
}


def _state(state):
    path = config_module.get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _cold()
    _STATES[state](path)


def _fanout(monkeypatch):
    lock, running, peak, started, all_in = threading.Lock(), [0], [0], [], threading.Event()

    def run(task_index, **kw):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            started.append(task_index)
            if running[0] == 3:
                all_in.set()
        all_in.wait(0.5)  # bounded gate: every child the width admits is inside before any finishes
        with lock:
            running[0] -= 1
        return _entry(task_index)

    built = []
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: built.append(kw["task_index"]) or _Child(kw["task_index"]))
    monkeypatch.setattr(dt, "_run_single_child", run)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: _CREDS)
    result = json.loads(dt.delegate_task(tasks=_tasks(3), parent_agent=_parent()))
    return result, built, started, peak[0]


def test_an_unreadable_config_with_no_good_copy_refuses_the_fanout_and_starts_nothing(monkeypatch):
    _state("broken-cold-no-good-copy")
    result, built, started, _peak = _fanout(monkeypatch)
    assert "results" not in result
    assert "could not be read" in result["error"] and "max_concurrent_children" in result["error"]
    assert built == [] and started == []


def test_a_failing_config_read_refuses_the_fanout_too(monkeypatch):
    def unreadable():
        raise OSError("EMFILE: too many open files")
    monkeypatch.setattr(config_module, "load_config_readonly", unreadable)
    result, built, started, _peak = _fanout(monkeypatch)
    assert "could not be read" in result.get("error", "") and built == [] and started == []


@pytest.mark.parametrize("state, width", [("absent", 3), ("saved", 2), ("broken-after-good-copy", 2),
                                          ("broken-warm", 2)])
def test_absent_saved_and_recovered_limits_still_apply(monkeypatch, state, width):
    """A missing file is the defaults by choice; a broken file with a last-known-good copy keeps the saved choice."""
    _state(state)
    result, _built, started, peak = _fanout(monkeypatch)
    if width < 3:
        assert f"max_concurrent_children is {width}" in result["error"] and started == []
    else:
        assert "error" not in result, result
        assert sorted(started) == [0, 1, 2] and peak == 3


def test_other_delegation_knobs_keep_their_defaults_on_an_unreadable_config():
    _state("broken-cold-no-good-copy")
    section = dcfg._load_config()
    assert dict(section) == config_module.DEFAULT_CONFIG["delegation"]
    assert dcfg._get_max_concurrent_children(section) == dcfg._DEFAULT_MAX_CONCURRENT_CHILDREN
