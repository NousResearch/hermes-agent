"""Shared fixtures for the process-registry test package (t_1d91de9b).

The autouse fixtures are package-wide on purpose: they pin the systemd-scope
probe cache and keep the spawn-path payload probe out of the real Hermes
home (t_f96e9788). Narrowing their scope to one module re-opens the
ambient-gateway leak that fix closed.
"""

import pytest

from tools.process_registry import ProcessRegistry

@pytest.fixture()
def registry(monkeypatch):
    """A fresh ProcessRegistry. Fake Popen pids never reach the owner-death supervisor: a live pgid would start it."""
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    return ProcessRegistry()


@pytest.fixture(autouse=True)
def _reset_systemd_scope_cache():
    """Reset the cached ``systemd-run --user --scope`` availability flag
    before each test so a probe run on a real systemd host (where
    ``INVOCATION_ID`` is set) doesn't leak into tests that mock
    ``subprocess.Popen``. Tests that exercise the probe directly reset the
    cache themselves."""
    import tools.process_registry as _pr

    original = _pr._SYSTEMD_SCOPE_AVAILABLE
    _pr._SYSTEMD_SCOPE_AVAILABLE = False
    yield
    _pr._SYSTEMD_SCOPE_AVAILABLE = original


@pytest.fixture(autouse=True)
def _hermetic_payload_probe(tmp_path, monkeypatch):
    """Keep the spawn-path payload/store probes out of the real Hermes home
    (t_f96e9788; the PYTHONPATH axis is t_fe06c6ec).

    Every ``spawn_local`` sanitizes the child env, and the PATH step asks pm
    for the sealed-payload manifest BESIDE the project root
    (``<root>/../manifest.json``, ``_resolve_hermes_bin_dir``) and — when
    PYTHONPATH is set at all — for a runtime venv, via
    ``local_pythonpath._validated_runtime_venv``. From a checkout inside
    ``~/.hermes`` (kanban worktrees, gateway-hosted sessions; CI has neither)
    that sibling lives in the guarded home, so home_io_guard turns the
    probe's tolerated OSError miss into a fatal AssertionError. Pin the
    project root to a tempdir on BOTH ``project_root_str`` bindings: the
    from-import copy on ``tools.environments.local`` and
    ``hermes_cli._startup_fast`` itself, which the venv probe re-imports per
    call. The probe then misses as on a neutral checkout, falls through to
    ``which hermes``, and the bin-dir sentinel keeps ambient caches from
    leaking. ``HERMES_RUNTIME_DIR`` plus the ``pm.paths.store_root``
    attribute pin pm's ``__file__``-based store (env alone dies under
    ``patch.dict(..., clear=True)``).
    """
    from hermes_cli import _startup_fast
    import pm.paths as _pm_paths
    import tools.environments.local as _local_env

    fake_root = tmp_path / "payload-probe-root"
    fake_root.mkdir()
    fake_runtime = tmp_path / "runtime-store"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(fake_runtime))
    monkeypatch.setattr(_pm_paths, "store_root", lambda: fake_runtime)
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(fake_root))
    monkeypatch.setattr(_local_env, "project_root_str", lambda: str(fake_root))
    monkeypatch.setattr(_local_env, "_HERMES_BIN_DIR", _local_env._SENTINEL)
    monkeypatch.setattr(_local_env, "_HERMES_BIN_DIR_IS_PAYLOAD", False)
