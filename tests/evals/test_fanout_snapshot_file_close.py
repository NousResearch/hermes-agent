"""The Linux snapshot releases /proc status before counting descriptors."""

import builtins
import os

import pytest


@pytest.mark.platforms("linux")
def test_snapshot_closes_status_file(tmp_path, monkeypatch):
    from evals import fanout_resource_bench as bench

    pid = os.getpid()
    handles = []
    counted_fds = False
    real_open = builtins.open
    real_listdir = os.listdir

    def tracked_open(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if path == f"/proc/{pid}/status":
            handles.append(handle)
        return handle

    def tracked_listdir(path="."):
        nonlocal counted_fds
        if path == f"/proc/{pid}/fd":
            assert handles
            assert all(handle.closed for handle in handles)
            counted_fds = True
        return real_listdir(path)

    monkeypatch.setattr(bench, "open", tracked_open, raising=False)
    monkeypatch.setattr(bench.os, "listdir", tracked_listdir)
    result = bench._snap(pid, str(tmp_path / "missing.db"))

    assert counted_fds
    assert all(handle.closed for handle in handles)
    assert result["threads"] > 0
    assert result["fds"] >= 0
