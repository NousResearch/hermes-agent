"""Managed launch preserves direct I/O across engine command-line versions."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from hermes_cli.local_runtime import supervisor
from hermes_cli.local_runtime.engines import llamacpp


@pytest.fixture(autouse=True)
def _clear_help_cache():
    """The ``--help`` probe memoises per binary path; reset it around each case."""
    llamacpp.DefaultRouterStrategy.clear_help_cache()
    yield
    llamacpp.DefaultRouterStrategy.clear_help_cache()


@pytest.mark.parametrize("help_text, expected", [
    ("-lm, --load-mode MODE\n  dio: use DirectIO if available", ["--load-mode", "dio"]),
    ("-dio, --direct-io  use DirectIO if available", ["-dio"]),
])
def test_spawn_selects_supported_direct_io_option(tmp_path, monkeypatch, help_text, expected):
    monkeypatch.setattr(supervisor, "runtimes_root", lambda: tmp_path / "runtime")
    executable = tmp_path / "engine" / "llama-server"
    probes = []

    def run(argv, **kwargs):
        probes.append(argv)
        return subprocess.CompletedProcess(argv, 0, help_text, "")

    monkeypatch.setattr(llamacpp.subprocess, "run", run)
    commands = []
    monkeypatch.setattr(supervisor, "spawn_server", lambda argv, **kwargs: (
        commands.append(argv) or SimpleNamespace(pid=123, poll=lambda: 0), None,
    ))
    sup = supervisor.LlamaServerSupervisor(executable, tmp_path / "models", port=19001)
    monkeypatch.setattr(sup, "_write_state", lambda: None)
    try:
        sup._spawn()
        index = commands[0].index(expected[0])
        assert commands[0][index:index + len(expected)] == expected
        if expected[0] == "--load-mode":
            assert "-dio" not in commands[0]
        assert probes == [[str(executable), "--help"]]
    finally:
        sup.stop()


def test_direct_io_probe_is_reused_for_the_same_engine(tmp_path, monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "--load-mode MODE", "")

    monkeypatch.setattr(llamacpp.subprocess, "run", run)
    executable = tmp_path / "llama-server"
    assert llamacpp._direct_io_args(executable) == ("--load-mode", "dio")
    assert llamacpp._direct_io_args(executable) == ("--load-mode", "dio")
    assert len(calls) == 1


def test_failed_engine_probe_can_be_retried(tmp_path, monkeypatch):
    executable = tmp_path / "llama-server"

    def fail(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 15)

    monkeypatch.setattr(llamacpp.subprocess, "run", fail)
    with pytest.raises(subprocess.TimeoutExpired):
        llamacpp._direct_io_args(executable)
    monkeypatch.setattr(llamacpp.subprocess, "run", lambda argv, **kwargs:
                        subprocess.CompletedProcess(argv, 0, "--load-mode MODE", ""))
    assert llamacpp._direct_io_args(executable) == ("--load-mode", "dio")


def test_engine_without_direct_io_uses_its_supported_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp.subprocess, "run", lambda argv, **kwargs:
                        subprocess.CompletedProcess(argv, 0, "--model FILE", ""))
    assert llamacpp._direct_io_args(tmp_path / "llama-server") == ()
