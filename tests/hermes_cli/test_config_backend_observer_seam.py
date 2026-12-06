"""The observer seam in ``hermes_cli.config_backend``: values, not the operational backend.

``observer_capability`` decides the observer source from a CAPTURED env view (no bootstrap, no
backend import); ``read_layer_bytes`` is a bounded, uncached, unparsed read that reports whether the
file stayed the same across the read; ``PublishesObserverLayers`` is the structural capability a
writer-owned backend offers to a host that attaches a publisher.
"""
from __future__ import annotations

import os

from hermes_cli import config_backend
from hermes_cli.config_backend import (
    FileBackend, LayerBytes, PublishesObserverLayers, observer_capability, read_layer_bytes)
from tests.hermes_cli.config_observer.effects import EffectTrap


def test_capability_from_a_captured_view_without_bootstrap(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("bootstrap or backend selection ran")

    monkeypatch.setattr(config_backend, "_ensure_bootstrap_env", refuse)
    monkeypatch.setattr(config_backend, "_backend_for", refuse)
    monkeypatch.setenv(config_backend.BACKEND_ENV, "remote")  # the process env is NOT the input
    assert observer_capability({}).kind == "file" and observer_capability({}).reads_files
    remote = observer_capability({config_backend.BACKEND_ENV: " Remote "})
    assert (remote.kind, remote.reads_files, remote.known) == ("remote", False, True)
    assert observer_capability({config_backend.BACKEND_ENV: "../evil"}).known is False


def test_read_layer_bytes_absent_present_and_truncated(tmp_path):
    path = tmp_path / "config.yaml"
    assert read_layer_bytes(path, max_bytes=10) == LayerBytes(present=False, data=b"", version=(), stable=True,
                                                              truncated=False)
    path.write_bytes(b"a: 1\n")
    with EffectTrap() as trap:
        layer = read_layer_bytes(path, max_bytes=5)
    assert trap.events == []
    assert (layer.present, layer.data, layer.stable, layer.truncated) == (True, b"a: 1\n", True, False)
    assert layer.version and read_layer_bytes(path, max_bytes=4).truncated is True


def test_read_layer_bytes_reports_a_file_that_changed_during_the_read(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_bytes(b"a: 1\n")
    real_stat = os.stat
    calls = {"n": 0}

    def shifting_stat(target, *args, **kwargs):
        st = real_stat(target, *args, **kwargs)
        if os.fspath(target) == os.fspath(path):
            calls["n"] += 1
            if calls["n"] == 2:
                return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                       st.st_size + 1, st.st_atime, st.st_mtime, st.st_ctime))
        return st

    monkeypatch.setattr(config_backend.os, "stat", shifting_stat)
    assert read_layer_bytes(path, max_bytes=100).stable is False


def test_the_file_backend_publishes_nothing():
    assert not isinstance(FileBackend(), PublishesObserverLayers)  # the observer reads its files itself
