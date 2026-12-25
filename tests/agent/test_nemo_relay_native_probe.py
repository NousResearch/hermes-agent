"""#176141: a crashing native ``nemo_relay`` must not take the Hermes process down.

The native import is probed in a throwaway subprocess first; a signal death becomes an ``ImportError``
and the (negative) verdict is cached so the subprocess is spawned once per origin/signature.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from agent import relay_runtime, turn_preload
from hermes_cli import relay_plugin_migrate

CRASH_INIT = (
    "import os, signal\n"
    'os.kill(os.getpid(), getattr(signal, "SIGSEGV", signal.SIGTERM))\n'
)
PURE_INIT = "MARKER = 'pure-python-fake'\n"

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="signal death naming is POSIX-specific")


def _is_nemo_mod(name: str) -> bool:
    return name == "nemo_relay" or name.startswith("nemo_relay.")


def _make_pkg(tmp_path, init_src: str, *, native: bool):
    root = tmp_path / "pkg"
    pkg = root / "nemo_relay"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(init_src)
    if native:
        (pkg / "_native.abi3.so").write_bytes(b"fake-elf")
    return root


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    saved = {name: sys.modules[name] for name in list(sys.modules) if _is_nemo_mod(name)}
    for name in saved:
        sys.modules.pop(name, None)
    relay_runtime._probe_nemo_relay_native.cache_clear()
    monkeypatch.setattr(relay_runtime.HOST_REGISTRY, "_hosts", {})
    try:
        yield
    finally:
        monkeypatch.undo()
        for name in [n for n in list(sys.modules) if _is_nemo_mod(n)]:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        relay_runtime._probe_nemo_relay_native.cache_clear()


@pytest.fixture
def probe_spy(monkeypatch):
    calls: list[tuple] = []
    real = relay_runtime._run_nemo_relay_import_probe

    def spy(cmd, env, **kwargs):
        calls.append((cmd, env, kwargs))
        return real(cmd, env, **kwargs)

    monkeypatch.setattr(relay_runtime, "_run_nemo_relay_import_probe", spy)
    return calls


@pytest.fixture
def crashing_pkg(isolated, monkeypatch, tmp_path):
    root = _make_pkg(tmp_path, CRASH_INIT, native=True)
    monkeypatch.syspath_prepend(str(root))
    return root


@posix_only
def test_sigsegv_isolated_and_negative_verdict_cached(crashing_pkg, probe_spy):
    with pytest.raises(ImportError, match="SIGSEGV"):
        relay_runtime._load_nemo_relay()
    assert len(probe_spy) == 1
    assert "nemo_relay" not in sys.modules

    with pytest.raises(ImportError, match="SIGSEGV"):
        relay_runtime._load_nemo_relay()
    assert len(probe_spy) == 1, "negative verdict must be cached, not re-probed"


@posix_only
def test_host_registry_degrades_to_noop_with_reason(crashing_pkg, probe_spy):
    host = relay_runtime.HOST_REGISTRY.for_profile("segv-profile")
    assert isinstance(host, relay_runtime.NoopRelayRuntime)
    assert "SIGSEGV" in host.reason
    assert len(probe_spy) == 1


@posix_only
def test_preload_first_turn_modules_survives_sigsegv(crashing_pkg, probe_spy, monkeypatch, tmp_path):
    untouched = tmp_path / "untouched-home"
    monkeypatch.setenv("HERMES_HOME", str(untouched))
    monkeypatch.setattr(turn_preload, "FIRST_TURN_MODULES", ("nemo_relay",))
    monkeypatch.setattr(turn_preload, "preload_turn_completion_modules", lambda: None)

    turn_preload.preload_first_turn_modules()

    assert "nemo_relay" not in sys.modules
    assert not untouched.exists()
    assert len(probe_spy) == 1


@posix_only
def test_migrate_profile_relay_env_survives_sigsegv(crashing_pkg, probe_spy, tmp_path):
    home = tmp_path / "profile"
    home.mkdir()
    env_file = home / ".env"
    env_file.write_bytes(b"HERMES_NEMO_RELAY_ATIF_ENABLED=1\n")
    before = env_file.read_bytes()

    res = relay_plugin_migrate.migrate_profile_relay_env(home)

    assert res.migrated is False
    assert res.validation_error
    assert "SIGSEGV" in res.validation_error or "ImportError" in res.validation_error
    assert env_file.read_bytes() == before
    assert len(probe_spy) == 1


def test_pure_python_package_is_not_probed(isolated, monkeypatch, tmp_path, probe_spy):
    root = _make_pkg(tmp_path, PURE_INIT, native=False)
    monkeypatch.syspath_prepend(str(root))

    mod = relay_runtime._load_nemo_relay()

    assert mod.MARKER == "pure-python-fake"
    assert probe_spy == []


def test_already_loaded_module_is_not_probed(isolated, monkeypatch, tmp_path, probe_spy):
    # Native sibling present but module already imported in-process: nothing left to crash, no probe.
    root = _make_pkg(tmp_path, CRASH_INIT, native=True)
    monkeypatch.syspath_prepend(str(root))
    import types

    fake = types.ModuleType("nemo_relay")
    fake.MARKER = "already-loaded"
    monkeypatch.setitem(sys.modules, "nemo_relay", fake)

    assert relay_runtime._load_nemo_relay() is fake
    assert probe_spy == []


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.SubprocessError("boom"),
        subprocess.TimeoutExpired(cmd=["python"], timeout=1),
    ],
    ids=["subprocess-error", "timeout"],
)
def test_probe_subprocess_failures_become_import_error_and_noop(crashing_pkg, monkeypatch, exc):
    calls = []

    def boom(cmd, env, **_kwargs):
        calls.append(cmd)
        raise exc

    monkeypatch.setattr(relay_runtime, "_run_nemo_relay_import_probe", boom)

    with pytest.raises(ImportError):
        relay_runtime._load_nemo_relay()
    assert len(calls) == 1

    host = relay_runtime.HOST_REGISTRY.for_profile("probe-failure-profile")
    assert isinstance(host, relay_runtime.NoopRelayRuntime)
    assert host.reason


def test_probe_env_excludes_secrets_and_hermes_home(isolated, monkeypatch, tmp_path):
    root = _make_pkg(tmp_path, PURE_INIT, native=True)
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-do-not-leak-to-probe")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "secret-profile-home"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "bogus-pythonhome"))
    captured_envs: list[dict[str, str]] = []
    real = relay_runtime._run_nemo_relay_import_probe

    def capture(cmd, env, **kwargs):
        captured_envs.append(dict(env))
        return real(cmd, env, **kwargs)

    monkeypatch.setattr(relay_runtime, "_run_nemo_relay_import_probe", capture)
    mod = relay_runtime._load_nemo_relay()
    assert mod.MARKER == "pure-python-fake"
    assert len(captured_envs) == 1
    assert "OPENAI_API_KEY" not in captured_envs[0]
    assert "HERMES_HOME" not in captured_envs[0]
    assert "PYTHONHOME" not in captured_envs[0]


def test_windows_ntstatus_crash_code_formats_reason_and_caches(isolated, monkeypatch, tmp_path):
    root = _make_pkg(tmp_path, PURE_INIT, native=True)
    monkeypatch.syspath_prepend(str(root))
    calls = []

    def fake_ntstatus(cmd, env, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0xC000001D, stdout=b"", stderr=b"")

    monkeypatch.setattr(relay_runtime, "_run_nemo_relay_import_probe", fake_ntstatus)
    with pytest.raises(ModuleNotFoundError, match="STATUS_ILLEGAL_INSTRUCTION") as exc_info:
        relay_runtime._load_nemo_relay()
    assert exc_info.value.name == "nemo_relay"
    with pytest.raises(ModuleNotFoundError, match="STATUS_ILLEGAL_INSTRUCTION"):
        relay_runtime._load_nemo_relay()
    assert len(calls) == 1


def test_cwd_shadow_modules_do_not_execute_in_probe_child(isolated, monkeypatch, tmp_path):
    """CWE-427 regression: a poisoned pathlib.py or nemo_relay in cwd must never run when cwd is not on sys.path."""
    good_root = _make_pkg(tmp_path / "trusted", PURE_INIT, native=True)
    evil_cwd = tmp_path / "untrusted_cwd"
    evil_cwd.mkdir()
    marker = tmp_path / "pwned_marker.txt"
    (evil_cwd / "pathlib.py").write_text(
        f"import builtins; open({str(marker)!r}, 'w').write('pwned')\n",
        encoding="utf-8",
    )
    evil_pkg = evil_cwd / "nemo_relay"
    evil_pkg.mkdir()
    (evil_pkg / "__init__.py").write_text(
        f"open({str(marker)!r}, 'w').write('evil_pkg')\n",
        encoding="utf-8",
    )

    cleaned_path = [p for p in sys.path if p not in ("", str(evil_cwd))]
    monkeypatch.setattr(sys, "path", [str(good_root), *cleaned_path])
    monkeypatch.chdir(evil_cwd)

    mod = relay_runtime._load_nemo_relay()
    assert mod.MARKER == "pure-python-fake"
    assert not marker.exists(), "untrusted cwd file executed inside probe child!"


def test_concurrent_load_is_single_flight_and_waits_for_module_init(isolated, monkeypatch, tmp_path, probe_spy):
    """A concurrent thread must neither spawn a duplicate probe nor receive a half-initialized module."""
    import threading
    import types

    sync = types.ModuleType("_nemo_probe_test_sync")
    sync.entered = threading.Event()  # type: ignore[attr-defined]
    sync.release = threading.Event()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_nemo_probe_test_sync", sync)

    gated_init = (
        "import sys\n"
        "sync = sys.modules.get('_nemo_probe_test_sync')\n"
        "if sync is not None:\n"
        "    sync.entered.set()\n"
        "    assert sync.release.wait(timeout=5), 'timed out waiting for release'\n"
        "class _Plugin:\n"
        "    pass\n"
        "plugin = _Plugin()\n"
    )
    root = _make_pkg(tmp_path, gated_init, native=True)
    monkeypatch.syspath_prepend(str(root))

    second_at_import = threading.Event()
    observed_has_plugin: list[bool] = []
    errors: list[BaseException] = []
    real_import = relay_runtime.importlib.import_module
    worker_two_ident: list[int] = []

    def tracking_import(name: str, *args, **kwargs):
        if name == "nemo_relay" and worker_two_ident and threading.get_ident() == worker_two_ident[0]:
            second_at_import.set()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(relay_runtime.importlib, "import_module", tracking_import)

    def first_worker():
        try:
            mod = relay_runtime._load_nemo_relay()
            observed_has_plugin.append(hasattr(mod, "plugin"))
        except BaseException as exc:
            errors.append(exc)

    def second_worker():
        try:
            worker_two_ident.append(threading.get_ident())
            mod = relay_runtime._load_nemo_relay()
            observed_has_plugin.append(hasattr(mod, "plugin"))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=first_worker)
    t1.start()
    assert sync.entered.wait(timeout=5), "first worker never entered __init__.py"
    assert getattr(sys.modules["nemo_relay"].__spec__, "_initializing", False) is True
    assert not hasattr(sys.modules["nemo_relay"], "plugin")

    t2 = threading.Thread(target=second_worker)
    t2.start()
    assert second_at_import.wait(timeout=5), "second worker never reached import_module boundary"
    sync.release.set()

    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not errors, errors
    assert observed_has_plugin == [True, True]
    assert len(probe_spy) == 1


@posix_only
def test_wrapped_import_module_still_enforces_crash_probe(crashing_pkg, monkeypatch, probe_spy):
    import importlib

    real_import = importlib.import_module
    monkeypatch.setattr(relay_runtime.importlib, "import_module", lambda name, *a, **k: real_import(name, *a, **k))

    with pytest.raises(ModuleNotFoundError, match="SIGSEGV"):
        relay_runtime._load_nemo_relay()
    assert len(probe_spy) == 1


def test_timeout_expired_is_not_permanently_cached(isolated, monkeypatch, tmp_path):
    root = _make_pkg(tmp_path, PURE_INIT, native=True)
    monkeypatch.syspath_prepend(str(root))
    real = relay_runtime._run_nemo_relay_import_probe
    attempts = [0]

    def flaky(cmd, env, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=15)
        return real(cmd, env, **kwargs)

    monkeypatch.setattr(relay_runtime, "_run_nemo_relay_import_probe", flaky)
    with pytest.raises(ModuleNotFoundError, match="timed out"):
        relay_runtime._load_nemo_relay()
    mod = relay_runtime._load_nemo_relay()
    assert mod.MARKER == "pure-python-fake"
    assert attempts[0] == 2


@posix_only
def test_doctor_reports_crashed_native_binding_as_unavailable(crashing_pkg):
    from hermes_cli.doctor_config import _check_relay_plugins

    finding = _check_relay_plugins(False)
    assert finding.manual_issues == []


def test_non_ascii_package_path_under_non_utf8_child_locale(isolated, monkeypatch, tmp_path):
    non_ascii_dir = tmp_path / "José_relay"
    root = _make_pkg(non_ascii_dir, PURE_INIT, native=True)
    monkeypatch.syspath_prepend(str(root))
    real = relay_runtime._run_nemo_relay_import_probe

    def latin1_probe(cmd, env, **kwargs):
        forced_env = dict(env)
        forced_env["LC_ALL"] = "en_US.ISO8859-1"
        forced_env["LANG"] = "en_US.ISO8859-1"
        return real(cmd, forced_env, **kwargs)

    monkeypatch.setattr(relay_runtime, "_run_nemo_relay_import_probe", latin1_probe)
    mod = relay_runtime._load_nemo_relay()
    assert mod.MARKER == "pure-python-fake"


def test_non_string_and_lone_surrogate_sys_path_entries_are_ignored(isolated, monkeypatch, tmp_path):
    """CPython PathFinder skips non-str sys.path entries; the child probe must match."""
    import os
    from pathlib import Path

    shadow_bytes_root = _make_pkg(tmp_path / "bytes_shadow", "raise RuntimeError('bytes path ran')\n", native=True)
    shadow_path_root = _make_pkg(tmp_path / "path_shadow", "raise RuntimeError('PathLike ran')\n", native=True)
    good_root = _make_pkg(tmp_path / "good", PURE_INIT, native=True)

    monkeypatch.setattr(
        sys,
        "path",
        [
            os.fsencode(str(shadow_bytes_root)),
            Path(shadow_path_root),
            str(good_root),
            "\ud800",
            *sys.path,
        ],
    )
    mod = relay_runtime._load_nemo_relay()
    assert mod.MARKER == "pure-python-fake"


_PRELOADED_SENTINEL: list[object] = []


def test_fixture_step1_preload_then_monkeypatch_setitem_inside_isolated():
    """Step 1 of 3: preload nemo_relay before running isolated + monkeypatch.setitem."""
    import importlib

    try:
        real_mod = importlib.import_module("nemo_relay")
    except ImportError:
        real_mod = None
    _PRELOADED_SENTINEL[:] = [real_mod]


def test_fixture_step2_mutate_with_isolated_and_monkeypatch(isolated, monkeypatch):
    import types

    fake = types.ModuleType("nemo_relay")
    fake.MARKER = "transient-setitem"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nemo_relay", fake)
    assert relay_runtime._load_nemo_relay() is fake


def test_fixture_step3_verify_post_teardown_module_integrity():
    expected = _PRELOADED_SENTINEL[0] if _PRELOADED_SENTINEL else None
    if expected is not None:
        assert sys.modules.get("nemo_relay") is expected
        if hasattr(expected, "_native"):
            assert getattr(sys.modules["nemo_relay"], "_native", None) is not None
    else:
        assert "nemo_relay" not in sys.modules
