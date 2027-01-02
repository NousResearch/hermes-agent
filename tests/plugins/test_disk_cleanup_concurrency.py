"""Concurrent tracked.json writers must neither crash (fixed .tmp collisions on Windows) nor lose entries."""
import importlib.util
import json
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

_PLUGIN = Path(__file__).resolve().parents[2] / "plugins" / "disk-cleanup" / "disk_cleanup.py"


def _load(monkeypatch, home):
    monkeypatch.setenv("HERMES_HOME", str(home))
    spec = importlib.util.spec_from_file_location("disk_cleanup_concurrency_under_test", _PLUGIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def home(tmp_path):
    h = tmp_path / ".hermes"
    h.mkdir()
    return h


def _files(home, prefix, n):
    out = []
    for i in range(n):
        f = home / f"{prefix}_{i}.txt"
        f.write_text("x", encoding="utf-8")
        out.append(f)
    return out


def test_threads_tracking_concurrently_lose_nothing(monkeypatch, home):
    dc = _load(monkeypatch, home)
    files = _files(home, "thr", 80)
    errors = []
    barrier = threading.Barrier(8)

    def worker(chunk):
        barrier.wait()
        for f in chunk:
            try:
                dc.track(str(f), "temp", silent=True)
            except Exception as exc:  # the pre-fix failure mode: Errno 13 / WinError 2 on the shared .tmp
                errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(files[i::8],)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    tracked = {i["path"] for i in dc.load_tracked()}
    assert tracked == {str(f.resolve()) for f in files}
    assert not list((home / "disk-cleanup").glob("*.json.tmp")), "no stray temp files left behind"


_CHILD = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("dc", sys.argv[1]); dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)
bad = 0
for p in sys.argv[2:]:
    try:
        dc.track(p, "temp", silent=True)
    except Exception as exc:
        bad += 1; print("ERR", repr(exc), flush=True)
sys.exit(1 if bad else 0)
"""


def test_processes_tracking_concurrently_lose_nothing(monkeypatch, home):
    dc = _load(monkeypatch, home)
    files = _files(home, "proc", 60)
    env = dict(os.environ, HERMES_HOME=str(home),
               PYTHONPATH=os.pathsep.join([str(_PLUGIN.parents[2])] + sys.path))
    procs = [subprocess.Popen([sys.executable, "-c", _CHILD, str(_PLUGIN)] + [str(f) for f in files[i::4]],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for i in range(4)]
    outs = [(p.wait(timeout=120), p.stdout.read()) for p in procs]
    assert all(rc == 0 for rc, _ in outs), outs
    assert {i["path"] for i in dc.load_tracked()} == {str(f.resolve()) for f in files}


def test_quick_keeps_entries_tracked_while_it_runs(monkeypatch, home):
    dc = _load(monkeypatch, home)
    old = home / "old_tmp.txt"
    old.write_text("x", encoding="utf-8")
    stamp = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    dc.save_tracked([{"path": str(old.resolve()), "category": "temp", "timestamp": stamp, "size": 1}])
    late = home / "late_tmp.txt"
    late.write_text("x", encoding="utf-8")
    real_sweep = dc._sweep_empty_dirs

    def sweep_and_track(root):  # another writer tracks a file mid-cleanup
        dc.track(str(late), "temp", silent=True)
        return real_sweep(root)

    monkeypatch.setattr(dc, "_sweep_empty_dirs", sweep_and_track)
    dc.quick()
    paths = {i["path"] for i in dc.load_tracked()}
    assert str(late.resolve()) in paths, "entry tracked during quick() must survive its save"
    assert str(old.resolve()) not in paths and not old.exists()


def test_saved_file_is_valid_json_with_backup(monkeypatch, home):
    dc = _load(monkeypatch, home)
    dc.save_tracked([{"path": "a", "category": "temp", "timestamp": "t", "size": 1}])
    dc.save_tracked([{"path": "b", "category": "temp", "timestamp": "t", "size": 2}])
    d = home / "disk-cleanup"
    assert json.loads((d / "tracked.json").read_text(encoding="utf-8"))[0]["path"] == "b"
    assert json.loads((d / "tracked.json.bak").read_text(encoding="utf-8"))[0]["path"] == "a"
