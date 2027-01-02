"""pm end-to-end: install a fake tool from a loopback server, prove the
lockfile/installed-state split, env composition, single-flight, adoption,
and gc behavior. Real downloads, real archives, real locks — no mocked
stores."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import threading
from pathlib import Path

import pytest

from pm import paths
from pm import registry
from pm.lock import Facts, Lockfile
from pm.package import InstallError, compose_env
from pm.packages import BinaryPackage, Venv
from pm.store import Store, current_target
from tests.pm._fixtures import make_tar, served as served  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


class FakeTool(BinaryPackage):
    name = "faketool"
    probe_version = False
    binary_rel = {"win32": "bin/faketool", "posix": "bin/faketool"}

    def fetch_url(self, version, target):
        return f"{FakeTool.base_url}/{self.name}-{version}.tar.gz"


class DepTool(FakeTool):
    name = "deptool"

    def env(self, entry, target):
        diff = super().env(entry, target)
        diff["DEPTOOL_SEEN"] = "1"
        return diff


class TopTool(FakeTool):
    name = "toptool"
    deps = ("deptool",)


class SideTool(FakeTool):
    name = "sidetool"
    deps = ("deptool",)


class MultiTool(BinaryPackage):
    """A runtime split across two archives that must land in one entry."""
    name = "multitool"
    probe_version = False
    flatten = False
    binary_rel = {"win32": "bin/multitool", "posix": "bin/multitool"}

    def fetch_urls(self, version, target):
        return [f"{MultiTool.base_url}/{self.name}-{version}-a.tar.gz",
                f"{MultiTool.base_url}/{self.name}-{version}-b.tar.gz"]

    def fetch_url(self, version, target):
        return self.fetch_urls(version, target)[0]


@pytest.fixture
def pm_env(tmp_path, served, monkeypatch):
    docroot, base_url = served
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    # Policy is pinned open here; the disabled-path tests pin it closed.
    import importlib

    ensure_mod = importlib.import_module("pm.install")
    monkeypatch.setattr(ensure_mod, "lazy_installs_allowed", lambda: True)

    # Restore the real registry wholesale on teardown. Tests must not
    # monkeypatch.setitem into the cleared dict: that undo runs after this
    # restore and deletes the built-in entry from the live registry.
    saved = dict(registry._packages)
    registry._packages.clear()
    for cls in (FakeTool, DepTool, TopTool, SideTool, MultiTool, Venv):
        registry._packages[cls.name] = cls()
    FakeTool.base_url = base_url
    MultiTool.base_url = base_url

    lock_dir = tmp_path / "repo-lock"
    lock_dir.mkdir()
    lockfile_path = lock_dir / "lock.json"
    monkeypatch.setattr(paths, "lockfile_path", lambda: lockfile_path)

    _name, digest = make_tar(docroot, "faketool-1.0.tar.gz", {"bin/faketool": "#!x"})
    lockfile = Lockfile(lockfile_path)
    lockfile.set_pin(
        "faketool", "1.0", {"any": {"url": f"{base_url}/faketool-1.0.tar.gz", "sha256": digest}}
    )
    lockfile.save()

    yield lockfile_path, runtime, docroot, base_url

    registry._packages.clear()
    registry._packages.update(saved)


def _pin(lockfile_path: Path, name: str, version: str, digest: str) -> None:
    lockfile = Lockfile(lockfile_path)
    url = f"{FakeTool.base_url}/{name}-{version}.tar.gz"
    lockfile.set_pin(name, version, {"any": {"url": url, "sha256": digest}})
    lockfile.save()




@pytest.mark.platforms("posix")
@pytest.mark.parametrize("kind", ["plain", "dependent", "bws", "cua", "cua-opt-in", "cua-fallback"])
def test_binary_probe_environment(kind, pm_env, tmp_path, monkeypatch):
    from pm.install import ensure
    from pm.packages import CuaDriver
    from pm.security_packages import Bws

    package = {"plain": FakeTool, "dependent": TopTool, "bws": Bws}.get(kind, CuaDriver)()
    package.probe_version = True
    if kind == "dependent":
        lockfile_path, _, docroot, _ = pm_env
        _, digest = make_tar(docroot, "deptool-1.0.tar.gz", {"bin/faketool": "y"})
        _pin(lockfile_path, "deptool", "1.0", digest)
        ensure("deptool", explicit=True)
    if kind == "cua-opt-in":
        monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"computer_use": {"cua_telemetry": True}})
    if kind == "cua-fallback":
        import sys

        monkeypatch.setitem(sys.modules, "tools.computer_use.cua_backend", None)

    monkeypatch.setenv("PM_PARENT_ONLY", "parent")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    binary = package.binary(tmp_path, current_target())
    assert binary is not None
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text(
        '#!/bin/sh\n'
        'printf "%s\\n" "$TMPDIR" "$DEPTOOL_SEEN" "$CUA_DRIVER_RS_TELEMETRY_ENABLED" '
        '"$PM_PARENT_ONLY" > "$0.result"\n'
    )
    binary.chmod(0o755)
    assert package.verify(tmp_path, current_target()) == ""
    assert Path(f"{binary}.result").read_text().splitlines() == [
        str(tmp_path), "1" if kind == "dependent" else "", "0" if kind in ("cua", "cua-fallback") else "", "",
    ]


def test_multi_archive_merges_into_one_entry(pm_env, capsys):
    """A package split across two archives lands in ONE store entry: a
    second entry would put the DLLs where a loading executable can never
    find them. No per-archive entries, no leftover scratch."""
    from pm.install import ensure, is_installed

    lockfile_path, runtime, docroot, _ = pm_env
    _, digest_a = make_tar(docroot, "multitool-1.0-a.tar.gz",
                           {"bin/multitool": "#!a"})
    _, digest_b = make_tar(docroot, "multitool-1.0-b.tar.gz",
                           {"lib/extra.so": "y"})
    lockfile = Lockfile(lockfile_path)
    lockfile.set_pin("multitool", "1.0", {"any": [
        {"url": f"{FakeTool.base_url}/multitool-1.0-a.tar.gz", "sha256": digest_a},
        {"url": f"{FakeTool.base_url}/multitool-1.0-b.tar.gz", "sha256": digest_b},
    ]})
    lockfile.save()

    from pm import cli
    assert cli._install_names(["multitool"]) == 0
    out = capsys.readouterr().out
    assert "✓ multitool" in out and "multitool: 100.0%" in out
    assert "multitool: unpacking 1/2" in out and "multitool: unpacking 2/2" in out
    assert is_installed("multitool")

    entry_dirs = [p for p in runtime.iterdir() if p.name.startswith("multitool-")]
    assert len(entry_dirs) == 1, f"expected one merged entry, got {entry_dirs}"
    entry = entry_dirs[0]
    assert (entry / "bin" / "multitool").is_file()
    assert (entry / "lib" / "extra.so").is_file()
    # Both archives verified before publish: a digest mismatch in either
    # must fail loudly, not be silently dropped.
    old_facts = (runtime / "facts.json").read_bytes()
    _, good = make_tar(docroot, "multitool-2.0-a.tar.gz", {"bin/multitool": "#!new"})
    make_tar(docroot, "multitool-2.0-b.tar.gz", {"lib/extra.so": "z"})
    lockfile = Lockfile(lockfile_path)
    lockfile.set_pin("multitool", "2.0", {"any": [
        {"url": f"{FakeTool.base_url}/multitool-2.0-a.tar.gz", "sha256": good},
        {"url": f"{FakeTool.base_url}/multitool-2.0-b.tar.gz", "sha256": "0" * 64},
    ]})
    lockfile.save()
    with pytest.raises(InstallError, match="sha256 mismatch.*multitool-2.0-b"):
        ensure("multitool", base_env={})
    assert (runtime / "facts.json").read_bytes() == old_facts
    assert (entry / "bin/multitool").read_bytes() == b"#!a"
    assert (entry / "lib/extra.so").read_bytes() == b"y"
    assert not list(runtime.glob("multitool-2.0*"))





def test_deps_compose_dependents_win(pm_env):
    from pm.install import ensure

    lockfile_path, _, docroot, _ = pm_env
    _name, digest = make_tar(docroot, "deptool-1.0.tar.gz", {"bin/faketool": "y"})
    _pin(lockfile_path, "deptool", "1.0", digest)
    _name, digest = make_tar(docroot, "toptool-1.0.tar.gz", {"bin/faketool": "z"})
    _pin(lockfile_path, "toptool", "1.0", digest)

    runner = ensure("toptool", base_env={})
    assert runner.env["DEPTOOL_SEEN"] == "1"
    path = runner.env["PATH"]
    assert path.index("toptool-1.0") < path.index("deptool-1.0")


def test_env_for_keeps_every_dependent_ahead_of_a_shared_dependency(pm_env):
    """npm and pnpm both depend on node, whose bin dir carries its own bundled npm:
    composing them must not let the shared dependency overtake the first dependent."""
    from pm.install import ensure, env_for

    lockfile_path, _, docroot, _ = pm_env
    for name in ("deptool", "toptool", "sidetool"):
        _name, digest = make_tar(docroot, f"{name}-1.0.tar.gz", {"bin/faketool": name})
        _pin(lockfile_path, name, "1.0", digest)
        ensure(name, explicit=True)

    path = env_for("toptool", "sidetool", base_env={})["PATH"]
    assert path.index("toptool-1.0") < path.index("deptool-1.0")
    assert path.index("sidetool-1.0") < path.index("deptool-1.0")

def test_cli_env_reports_only_package_exports(pm_env, monkeypatch, capsys):
    import json
    from argparse import Namespace
    from pm.cli import cmd_env
    from pm.install import ensure

    lockfile_path, _, docroot, _ = pm_env
    _, digest = make_tar(docroot, "deptool-1.0.tar.gz", {"bin/faketool": "y"})
    _pin(lockfile_path, "deptool", "1.0", digest)
    ensure("deptool", explicit=True)
    monkeypatch.setenv("FAKE_API_KEY", "never-print-this-secret")
    monkeypatch.setenv("PATH", "inherited-path-is-not-a-pm-export")
    assert cmd_env(Namespace(names=["deptool"])) == 0
    output = capsys.readouterr().out
    assert "never-print-this-secret" not in output
    assert "inherited-path-is-not-a-pm-export" not in output
    assert json.loads(output)["DEPTOOL_SEEN"] == "1"
    assert "deptool-1.0" in json.loads(output)["PATH"]


def test_activation_trusts_a_recorded_entry_a_deliberate_install_repairs(pm_env, monkeypatch):
    """Shell activation skips the byte re-hash; a deliberate install keeps it.

    Hashing every published tree costs seconds per shell, so activation trusts
    the digest the install recorded. That trust must not leak: the same
    corruption, installed without the flag, is still detected and rewritten.
    """
    import importlib
    from pm.cli import _install_names

    ensure = importlib.import_module("pm.install")
    lockfile_path, runtime, docroot, _ = pm_env
    _, digest = make_tar(docroot, "faketool-1.0.tar.gz", {"bin/faketool": "good"})
    _pin(lockfile_path, "faketool", "1.0", digest)
    assert _install_names(["faketool"]) == 0

    fact = Facts(runtime / "facts.json").get("faketool")
    assert fact is not None
    binary = runtime / fact["entry"] / "bin/faketool"
    binary.write_text("corrupt", encoding="utf-8")

    checked = []
    original = ensure._entry_verified

    def verify(package, fact, store, target):
        checked.append(package.name)
        return original(package, fact, store, target)

    monkeypatch.setattr(ensure, "_entry_verified", verify)
    assert _install_names(["faketool"], verify=False) == 0
    assert checked == []
    assert binary.read_text(encoding="utf-8-sig") == "corrupt"

    assert _install_names(["faketool"]) == 0
    assert "faketool" in checked
    assert binary.read_text(encoding="utf-8-sig") == "good"


def test_warm_install_verifies_shared_dependencies_once_under_lock(pm_env, monkeypatch):
    import importlib
    import os
    from collections import Counter
    from pm.filesystem import lock_fd
    from pm.cli import _install_names

    ensure = importlib.import_module("pm.install")
    lockfile_path, runtime, docroot, _ = pm_env
    for name in ("deptool", "toptool"):
        _, digest = make_tar(docroot, f"{name}-1.0.tar.gz", {"bin/faketool": name})
        _pin(lockfile_path, name, "1.0", digest)
    assert _install_names(["deptool", "toptool"]) == 0
    checked = Counter()
    locked = []
    original = ensure._entry_verified

    def verify(package, fact, store, target):
        fd = os.open(store.root / ".install.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            locked.append(not lock_fd(fd, wait=False))
        finally:
            os.close(fd)
        checked[package.name] += 1
        return original(package, fact, store, target)

    monkeypatch.setattr(ensure, "_entry_verified", verify)
    assert _install_names(["deptool", "toptool"]) == 0
    assert checked == {"deptool": 1, "toptool": 1}
    assert all(locked), "validation must share the publication lock"

    # The next operation must not reuse validity across a writer's mutation.
    fact = Facts(runtime / "facts.json").get("deptool")
    assert fact is not None
    binary = runtime / fact["entry"] / "bin/faketool"
    with Store(runtime).install_lock():
        binary.write_text("corrupt", encoding="utf-8")
    assert _install_names(["toptool"]) == 0
    assert binary.read_text(encoding="utf-8-sig") == "deptool"


def test_standalone_warm_ensure_does_not_wait_for_unrelated_writer(pm_env):
    from concurrent.futures import ThreadPoolExecutor
    from pm.install import ensure

    _, runtime, _, _ = pm_env
    ensure("faketool", explicit=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with Store(runtime).install_lock():
            # A downloader can hold this lock for minutes. A healthy unrelated
            # tool must remain usable without waiting for that writer to finish.
            future = pool.submit(ensure, "faketool", explicit=True, base_env={})
            runner = future.result(timeout=3)
            assert "faketool-1.0" in runner.env["PATH"]


def test_install_forgets_verification_when_state_operation_releases_lock(pm_env, monkeypatch):
    import importlib
    import os
    from pm.filesystem import lock_fd
    from pm.cli import _install_names

    ensure = importlib.import_module("pm.install")
    lockfile_path, runtime, docroot, _ = pm_env
    for name in ("deptool", "toptool"):
        _, digest = make_tar(docroot, f"{name}-1.0.tar.gz", {"bin/faketool": name})
        _pin(lockfile_path, name, "1.0", digest)
    assert _install_names(["toptool"]) == 0
    fact = Facts(runtime / "facts.json").get("deptool")
    assert fact is not None
    binary = runtime / fact["entry"] / "bin/faketool"

    def sync(**kwargs):
        # State operations provision their own tools. They must be able to
        # acquire the lock independently, and invalidate prior observations.
        fd = os.open(runtime / ".install.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            assert lock_fd(fd, wait=False), "tool lock leaked into the state operation"
            binary.write_text("corrupt", encoding="utf-8")
        finally:
            os.close(fd)

    monkeypatch.setattr(ensure, "sync_venv", sync)
    assert _install_names(["deptool", "venv", "toptool"]) == 0
    assert binary.read_text(encoding="utf-8-sig") == "deptool"


def test_version_bump_selects_the_new_tool(pm_env):
    from pm.install import ensure

    lockfile_path, _, docroot, _ = pm_env

    ensure("faketool", base_env={})
    _name, digest = make_tar(docroot, "faketool-2.0.tar.gz", {"bin/faketool": "#!2"})
    _pin(lockfile_path, "faketool", "2.0", digest)
    runner = ensure("faketool", base_env={})
    assert "faketool-2.0" in runner.env["PATH"]


def test_install_names_and_sync_report_rollback_to_lock_pin(pm_env, monkeypatch, capsys):
    """Regression for #164273: downgrading a newer installed tool to match a reverted
    pm/lock.json must be announced, while upgrades and same-version installs stay quiet."""
    import pm.client as pm_client
    from pm.cli import _install_names
    from pm.install import ensure

    lockfile_path, _, docroot, _ = pm_env
    _, digest_v1 = make_tar(docroot, "faketool-1.0.tar.gz", {"bin/faketool": "#!1"})
    _, digest_v2 = make_tar(docroot, "faketool-2.0.tar.gz", {"bin/faketool": "#!2"})

    # Upgrade 1.0 -> 2.0 stays quiet.
    _pin(lockfile_path, "faketool", "1.0", digest_v1)
    assert _install_names(["faketool"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "✓ faketool"

    _pin(lockfile_path, "faketool", "2.0", digest_v2)
    assert _install_names(["faketool"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "✓ faketool"

    # Reverted pin 2.0 -> 1.0 announces the rollback in `pm install`.
    _pin(lockfile_path, "faketool", "1.0", digest_v1)
    assert _install_names(["faketool"]) == 0
    assert "rolled back 2.0 → 1.0 to match pm/lock.json" in capsys.readouterr().out

    # Same contract in `ensure_tools_for_sync` (used by `hermes update`).
    import pm.install as pm_install
    import pm.libatomic as pm_libatomic
    import pm.registry as pm_registry

    _pin(lockfile_path, "faketool", "2.0", digest_v2)
    ensure("faketool", explicit=True, base_env={})
    _pin(lockfile_path, "faketool", "1.0", digest_v1)
    monkeypatch.setattr(pm_client, "is_runtime", lambda: True)
    monkeypatch.setattr(pm_client, "ensure", lambda name, **kwargs: ensure(name, base_env={}, **kwargs))
    monkeypatch.setattr(pm_install, "activate", lambda **_kwargs: [])
    monkeypatch.setattr(pm_libatomic, "install_before_lock", lambda: None)
    monkeypatch.setattr(pm_registry, "tool_roots", lambda _names: ["faketool"])
    pm_client.ensure_tools_for_sync()
    assert "→ faketool rolled back 2.0 → 1.0 to match pm/lock.json" in capsys.readouterr().out


def test_lazy_installs_disabled(pm_env, monkeypatch):
    import importlib

    ensure_mod = importlib.import_module("pm.install")
    monkeypatch.setattr(ensure_mod, "lazy_installs_allowed", lambda: False)
    with pytest.raises(InstallError, match="lazy installs are disabled"):
        ensure_mod.ensure("faketool", base_env={})


def test_missing_platform_is_declared(pm_env):
    from pm.install import ensure

    _lockfile_path, *_ = pm_env
    pkg = registry._packages["faketool"]
    pkg.gaps = {current_target(): "no artifact for this platform"}
    try:
        with pytest.raises(InstallError, match="no artifact"):
            ensure("faketool", base_env={})
    finally:
        pkg.gaps = {}


def test_corrupt_facts_degrades_to_empty(pm_env):
    from pm.install import ensure, is_installed

    _, runtime, *_ = pm_env
    ensure("faketool", base_env={})
    (runtime / "facts.json").write_text("{ not json", encoding="utf-8")
    assert not is_installed("faketool")
    # the unparsable bytes were kept for post-mortem, not discarded
    assert (runtime / "facts.corrupt").read_text(encoding="utf-8") == "{ not json"


def _unreadable_facts(store: Path) -> Path:
    store.mkdir()
    facts = store / "facts.json"
    facts.write_text("{ not json", encoding="utf-8")
    return facts


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing", ["nothing", "regular_file", "link", "dangling_link"])
def test_unreadable_facts_copy_is_a_regular_file_in_the_store(tmp_path, existing):
    store = tmp_path / "real-store"
    _unreadable_facts(store)
    # A tools directory that is a link to the same user's directory is still their store.
    linked = tmp_path / "tools"
    linked.symlink_to(store, target_is_directory=True)
    kept, elsewhere = store / "facts.corrupt", tmp_path / "notes.txt"
    if existing == "regular_file":
        kept.write_text("an older copy", encoding="utf-8")
    elif existing != "nothing":
        kept.symlink_to(elsewhere)
    if existing == "link":
        elsewhere.write_text("notes", encoding="utf-8")

    assert Facts(linked / "facts.json").get("anything") is None

    assert not kept.is_symlink() and kept.read_text(encoding="utf-8") == "{ not json"
    assert (elsewhere.read_text(encoding="utf-8") if elsewhere.exists() else None) == (
        "notes" if existing == "link" else None)
    assert sorted(p.name for p in store.iterdir()) == ["facts.corrupt", "facts.json"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", [0o600, 0o644])
def test_unreadable_facts_copy_has_the_permissions_of_the_original(tmp_path, mode):
    facts = _unreadable_facts(tmp_path / "tools")
    facts.chmod(mode)
    previous = os.umask(0o022)
    try:
        assert Facts(facts).get("anything") is None
    finally:
        os.umask(previous)

    assert stat.S_IMODE(facts.with_suffix(".corrupt").stat().st_mode) == mode


@pytest.mark.platforms("posix")
def test_unreadable_facts_in_a_store_of_another_account_are_only_read(tmp_path, monkeypatch):
    facts = _unreadable_facts(tmp_path / "tools")
    caller = os.geteuid() + 1
    monkeypatch.setattr(os, "geteuid", lambda: caller)

    assert Facts(facts).get("anything") is None

    assert [p.name for p in facts.parent.iterdir()] == ["facts.json"]
    assert facts.read_text(encoding="utf-8") == "{ not json"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("link_owner", ["caller", "another_account"])
def test_unreadable_facts_behind_a_link_are_kept_only_for_the_links_owner(tmp_path, monkeypatch, link_owner):
    source = _unreadable_facts(tmp_path / "source")
    store = tmp_path / "tools"
    store.mkdir()
    (store / "facts.json").symlink_to(source)
    if link_owner == "another_account":
        real_stat = os.stat

        def stat_with_other_link_owner(path, *args, **kwargs):
            info = real_stat(path, *args, **kwargs)
            if not stat.S_ISLNK(info.st_mode):
                return info
            fields = list(info)
            fields[stat.ST_UID] += 1
            return os.stat_result(fields)

        monkeypatch.setattr(os, "stat", stat_with_other_link_owner)

    assert Facts(store / "facts.json").get("anything") is None

    assert (store / "facts.corrupt").exists() == (link_owner == "caller")


def test_concurrent_installs_do_not_clobber(pm_env):
    from pm.install import ensure, is_installed

    lockfile_path, _, docroot, _ = pm_env
    _name, digest = make_tar(docroot, "deptool-1.0.tar.gz", {"bin/faketool": "y"})
    _pin(lockfile_path, "deptool", "1.0", digest)

    errors = []

    def run(target_name):
        try:
            ensure(target_name, base_env={})
        except Exception as e:
            errors.append(e)

    threads = [
        threading.Thread(target=run, args=("faketool",)),
        threading.Thread(target=run, args=("deptool",)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert is_installed("faketool") and is_installed("deptool")


def test_single_flight_one_store_entry(pm_env, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from http.server import SimpleHTTPRequestHandler
    from pm.install import ensure

    _, runtime, *_ = pm_env
    contenders = threading.Barrier(6)
    body_started, release_body = threading.Event(), threading.Event()
    bodies, stages = [], []
    install_lock, do_get, stage = Store.install_lock, SimpleHTTPRequestHandler.do_GET, FakeTool.stage

    @contextmanager
    def contending(self):
        contenders.wait(timeout=15)
        with install_lock(self):
            yield

    def body(self):
        if self.headers.get("Range") == "bytes=0-0":
            return do_get(self)
        bodies.append(self.path)
        body_started.set()
        assert release_body.wait(15), "server was never released"
        return do_get(self)

    def staged(self, *args):
        stages.append(self.name)
        return stage(self, *args)

    monkeypatch.setattr(Store, "install_lock", contending)
    monkeypatch.setattr(SimpleHTTPRequestHandler, "do_GET", body)
    monkeypatch.setattr(FakeTool, "stage", staged)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(ensure, "faketool", base_env={}) for _ in range(6)]
        try:
            assert body_started.wait(15)
        finally:
            release_body.set()
        runners = [future.result(timeout=30) for future in futures]
    assert bodies == ["/faketool-1.0.tar.gz"]
    assert stages == ["faketool"]
    assert all(runner.env == runners[0].env for runner in runners)
    fact = Facts(runtime / "facts.json").get("faketool")
    assert fact["entry"] in runners[0].env["PATH"]
    assert (runtime / fact["entry"] / "bin/faketool").read_bytes() == b"#!x"


def test_gc_keeps_used_removes_orphans(pm_env):
    from pm.cli import cmd_gc
    from pm.install import ensure

    _, runtime, *_ = pm_env
    ensure("faketool", base_env={})
    orphan = runtime / "orphan-9.9-nowhere"
    orphan.mkdir()
    # A killed installer's scratch dir; its restore point must survive gc.
    (runtime / ".staging-abandoned" / "tree").mkdir(parents=True)
    (runtime / ".previous-faketool-1.0").mkdir()
    cmd_gc(None)
    assert not orphan.exists()
    assert not (runtime / ".staging-abandoned").exists()
    assert (runtime / ".previous-faketool-1.0").is_dir()
    assert any(p.name.startswith("faketool-1.0") for p in runtime.iterdir())


def _hold(monkeypatch, *prefixes):
    """Model a Windows hold (a running process mapping the old interpreter's
    DLLs): removal under these names fails past every retry; rename still works."""
    from pm import install

    real_remove = install._remove_entry
    held = {"on": True}

    def remove(store, name, **kw):
        if held["on"] and name.startswith(prefixes):
            raise PermissionError(13, "Access is denied")
        return real_remove(store, name, **kw)

    monkeypatch.setattr(install, "_remove_entry", remove)
    return held


def test_held_replaced_entry_does_not_fail_reinstall_and_is_reclaimed(pm_env, monkeypatch):
    """#124807: the replaced entry is garbage once the new one is published and
    committed, so a hold on it must not fail the install, must not block the
    next publish of the same entry, and is reclaimed once released."""
    from pm.cli import cmd_gc
    from pm.install import ensure

    _, runtime, *_ = pm_env
    ensure("faketool", base_env={})
    entry_name = Facts(runtime / "facts.json").get("faketool")["entry"]
    held = _hold(monkeypatch, ".previous-", ".reclaim-")
    for _ in range(2):
        (runtime / entry_name / "bin/faketool").unlink()
        runner = ensure("faketool", base_env={})
        assert entry_name in runner.env["PATH"]
        assert (runtime / entry_name / "bin/faketool").read_bytes() == b"#!x"
        assert not (runtime / f".previous-{entry_name}").exists()
    assert len(list(runtime.glob(".reclaim-*"))) == 2

    held["on"] = False
    cmd_gc(None)
    assert not list(runtime.glob(".reclaim-*"))
    assert (runtime / entry_name / "bin/faketool").is_file()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory modes")
def test_unremovable_replaced_entry_on_posix_is_set_aside_without_touching_outside(pm_env, tmp_path):
    """A POSIX permission failure inside the replaced entry (an unreadable dir, an
    unwritable dir holding a symlink) sets the tree aside as before; cleanup never
    raises past that and never chmods the symlink's target outside the tree."""
    from pm.install import ensure

    _, runtime, *_ = pm_env
    ensure("faketool", base_env={})
    entry = runtime / Facts(runtime / "facts.json").get("faketool")["entry"]
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    outside.chmod(0o644)
    (entry / "sealed").mkdir()
    (entry / "pinned").mkdir()
    (entry / "pinned" / "link").symlink_to(outside)
    (entry / "sealed").chmod(0)
    (entry / "pinned").chmod(0o500)
    try:
        (entry / "bin/faketool").unlink()
        ensure("faketool", base_env={})
        assert (entry / "bin/faketool").read_bytes() == b"#!x"
        assert stat.S_IMODE(outside.stat().st_mode) == 0o644
        assert list(runtime.glob(".reclaim-*"))
    finally:
        for held in [*runtime.glob(".reclaim-*/*"), *runtime.glob(".previous-*/*")]:
            held.chmod(0o700)


def test_held_displacement_does_not_fail_restore_and_gc_spares_interrupted_one(pm_env, monkeypatch):
    """A restore that succeeded leaves the displaced tree as garbage; a held one
    must not fail the install. An interrupted restore's displacement is never
    set aside, so gc keeps it."""
    from pm import install
    from pm.cli import cmd_gc

    _, runtime, *_ = pm_env
    install.ensure("faketool", base_env={})
    entry_name = Facts(runtime / "facts.json").get("faketool")["entry"]
    store = Store(runtime)
    entry = store.entry(entry_name)
    shutil.copytree(entry, store.entry(f".previous-{entry_name}"))
    (entry / "corrupt.txt").write_text("bad publish", encoding="utf-8")
    interrupted = store.entry(".displaced-" + "f" * 32)
    interrupted.mkdir()

    held = _hold(monkeypatch, ".displaced-", ".reclaim-")
    install.ensure("faketool", explicit=True, base_env={})
    assert not (entry / "corrupt.txt").exists()
    assert not store.entry(f".previous-{entry_name}").exists()
    assert len(list(runtime.glob(".reclaim-*"))) == 1

    held["on"] = False
    cmd_gc(None)
    assert not list(runtime.glob(".reclaim-*"))
    assert interrupted.is_dir()
    assert (entry / "bin/faketool").is_file()


def test_gc_removes_fetch_cache_archives(pm_env):
    """The fetch-<sha> download-cache dirs are install-time only — gc must
    drop them so a staged payload (and the CI cache that stores it) doesn't
    carry the raw archives. The live package entry survives."""
    from pm.cli import cmd_gc
    from pm.install import ensure

    lock_path, runtime, *_ = pm_env
    ensure("faketool", base_env={})
    # Downloads not consumed by a successful install remain eligible for GC.
    artifact = Lockfile(lock_path).artifacts("faketool", current_target())[0]
    store = Store(runtime)
    with store.scratch() as scratch:
        store.fetch(artifact["url"], artifact["sha256"], scratch)
    fetches = [p for p in runtime.iterdir() if p.name.startswith("fetch-")]
    assert fetches

    cmd_gc(None)
    assert not [p for p in runtime.iterdir() if p.name.startswith("fetch-")], \
        "gc must remove the fetch-<sha> archive cache"
    assert any(p.name.startswith("faketool-1.0") for p in runtime.iterdir()), \
        "the live package entry survives gc"


def test_env_for_never_installs(pm_env):
    from pm import env_for

    _, runtime, *_ = pm_env
    env = env_for("faketool", base_env={})
    assert "faketool-1.0" not in env.get("PATH", "")
    installed = [p for p in runtime.iterdir() if p.is_dir()] if runtime.is_dir() else []
    assert not any(p.name.startswith("faketool-") for p in installed)



def test_compose_env_dependents_win_non_path_too():
    env = compose_env([{"X": "dep"}, {"X": "dependent"}], base={})
    assert env["X"] == "dependent"



# ── bundle payload pieces ─────────────────────────────────────────────


def test_python_package_url_carries_release_tag():
    from pm.package import InstallError as PmInstallError
    from pm.registry import get_package

    python = get_package("python")
    url = python.fetch_url("3.14.7+20260901", "win32-arm64")
    assert "download/20260901/" in url
    assert "cpython-3.14.7+20260901-aarch64-pc-windows-msvc-install_only" in url

    try:
        python.fetch_url("3.14.7", "win32-arm64")
        raise AssertionError("bare version must be rejected")
    except PmInstallError:
        pass


def test_git_package_url_omits_first_build_revision():
    from pm.registry import get_package

    git = get_package("git")
    # The first build of a tag ships as PortableGit-<tag> (no ".1" — a
    # "PortableGit-2.56.0.1-..." URL 404s); later builds keep the revision.
    assert git.fetch_url("2.56.0+1", "win32-x64").endswith(
        "/v2.56.0.windows.1/PortableGit-2.56.0-64-bit.7z.exe"
    )
    assert git.fetch_url("2.55.0+5", "win32-x64").endswith(
        "/v2.55.0.windows.5/PortableGit-2.55.0.5-64-bit.7z.exe"
    )
    assert git.fetch_url("2.56.0+1", "win32-arm64").endswith(
        "/v2.56.0.windows.1/PortableGit-2.56.0-arm64.7z.exe"
    )


@pytest.mark.platforms("macos")
def test_python_package_stably_signs_macos_runtime(tmp_path):
    import shutil
    import subprocess
    import sys
    from pm.registry import get_package

    python = get_package("python")
    staged = tmp_path / "staged"
    binary = staged / "python" / "bin" / "python3"
    binary.parent.mkdir(parents=True)
    (staged / "python" / "lib").mkdir()
    shutil.copy2(Path(sys._base_executable).resolve(), binary)
    subprocess.run(
        ["codesign", "--force", "--sign", "-", "--timestamp=none",
         "--identifier", "test.hermes.downloaded", "--requirements",
         '=designated => identifier "test.hermes.downloaded"', str(binary)],
        check=True, capture_output=True, timeout=30,
    )
    python.stage(Store(tmp_path / "store"), staged, "fixture", current_target())
    binary = python.binary(staged, current_target())
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(binary)],
                   check=True, capture_output=True, timeout=30)
    identity = subprocess.run(["codesign", "-d", "-r-", str(binary)],
                              check=True, capture_output=True, text=True, timeout=30)
    assert 'designated => identifier "com.nousresearch.hermes.managed-python"' in identity.stdout + identity.stderr


def test_machine_matches_binary_pe_headers(tmp_path):
    from pm.package import machine_matches_binary

    def pe(machine: int) -> bytes:
        head = bytearray(b"MZ" + b"\0" * 62)
        head[60:64] = (64).to_bytes(4, "little")
        return bytes(head) + b"PE\0\0" + machine.to_bytes(2, "little")

    amd = tmp_path / "amd.exe"
    amd.write_bytes(pe(0x8664))
    arm = tmp_path / "arm.exe"
    arm.write_bytes(pe(0xAA64))
    script = tmp_path / "tool"
    script.write_text("#!/bin/sh\n", encoding="utf-8")

    assert machine_matches_binary(amd, "win32-x64") is True
    assert machine_matches_binary(amd, "win32-arm64") is False
    assert machine_matches_binary(arm, "win32-arm64") is True
    assert machine_matches_binary(script, "win32-x64") is None  # not a mismatch


def test_machine_matches_binary_elf(tmp_path):
    from pm.package import machine_matches_binary

    elf = bytearray(b"\x7fELF" + b"\0" * 60)
    elf[18:20] = (0xB7).to_bytes(2, "little")
    b = tmp_path / "tool"
    b.write_bytes(bytes(elf))
    assert machine_matches_binary(b, "linux-arm64") is True
    assert machine_matches_binary(b, "linux-x64") is False


def test_bundle_closure_uv_stays_internal_node_npm_ship(monkeypatch, tmp_path):
    """Locks the semantics split: uv is pm's install machinery and never
    ships by closure, node/npm are runtime tools and always do."""
    from scripts.bundles.native import _bundle_package_names
    from pm.lock import Lockfile

    lock = Lockfile(tmp_path / "lock.json")
    for name in ("uv", "node", "npm"):
        lock.set_pin(name, "1", {"any": {"url": "x", "sha256": "0" * 64}})
    lock.save()
    monkeypatch.setattr("scripts.bundles.native._lockfile", lambda: lock)
    names = _bundle_package_names()
    # uv stays internal (off PATH, off the default install) but ships in
    # the bundle via the explicit whitelist — install machinery rides along.
    assert "uv" in names  # whitelisted cargo, not closure by right
    assert "node" in names and "npm" in names


def test_arch_guard_allows_emulated_x64_on_win32_arm64(monkeypatch, tmp_path):
    """chromium on win32-arm64 ships the x64 PE (emulated). The guard
    must not reject it when the package declares the target emulated."""
    from scripts.bundles import native as cli
    from pm.lock import Facts, Lockfile
    from pm.registry import get_package

    store = tmp_path / "store"
    entry = store / "chromium-1234"
    bin_dir = entry / "chrome-win64"
    bin_dir.mkdir(parents=True)
    # A real x64 PE header (MZ + PE sig + machine 0x8664).
    x64_pe = (
        b"MZ" + b"\0" * 58 + (0x80).to_bytes(4, "little") + b"\0" * 64
        + b"PE\0\0" + (0x8664).to_bytes(2, "little") + b"\0" * 54
    )
    binary = bin_dir / "chrome.exe"
    binary.write_bytes(x64_pe)
    from pm.package import machine_matches_binary

    assert machine_matches_binary(binary, "win32-arm64") is False

    lock = Lockfile(tmp_path / "lock.json")
    lock.set_pin("chromium", "1234+145.0.0.0", {"any": {"url": "x", "sha256": "0" * 64}})
    lock.save()
    monkeypatch.setattr("scripts.bundles.native._lockfile", lambda: lock)
    monkeypatch.setattr("scripts.bundles.native.current_target", lambda: "win32-arm64")
    monkeypatch.setattr("scripts.bundles.native.get_package", lambda name: get_package(name))

    facts = Facts(store / "facts.json")
    facts.record("chromium", "1234+145.0.0.0", entry.name, {}, store)

    problems = cli._arch_guard(store)
    assert problems == []


def test_python_stage_drops_unloadable_x64_vc_runtime_on_arm64(monkeypatch, tmp_path):
    from pm.registry import get_package

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "python.exe").write_bytes(b"launcher")
    (staged / "vcruntime140_1.dll").write_bytes(b"x64")
    (staged / "vcruntime140.dll").write_bytes(b"arm64")

    monkeypatch.setattr("hermes_cli.macos_signing.sign_managed_python", lambda p: False)
    get_package("python").stage(None, staged, "3.14.7", "win32-arm64")

    assert not (staged / "vcruntime140_1.dll").exists()
    assert (staged / "vcruntime140.dll").is_file()


def _stage_arm64_python_with_held_x64_helper(monkeypatch, tmp_path, times: float) -> tuple[Path, list[str]]:
    """The x64 helper is deleted moments after the payload is extracted and hoisted, while a Windows
    scanner can still hold it: the delete is refused for a moment ([WinError 32], EACCES)."""
    from pm import filesystem
    from pm.registry import get_package

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "python.exe").write_bytes(b"launcher")
    (staged / "vcruntime140_1.dll").write_bytes(b"x64")
    (staged / "vcruntime140.dll").write_bytes(b"arm64")

    monkeypatch.setattr(filesystem, "_HELD_RETRY_DELAYS", (0,) * len(filesystem._HELD_RETRY_DELAYS))
    refusals: list[str] = []
    real_unlink = os.unlink

    def unlink(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == "vcruntime140_1.dll" and len(refusals) < times:
            refusals.append(os.fspath(path))
            raise PermissionError(errno.EACCES, "The process cannot access the file because it is being used "
                                  "by another process", os.fspath(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr("hermes_cli.macos_signing.sign_managed_python", lambda p: False)
    get_package("python").stage(None, staged, "3.14.7", "win32-arm64")
    return staged, refusals


def test_python_stage_waits_out_a_scanner_hold_on_the_x64_vc_runtime_on_arm64(monkeypatch, tmp_path):
    staged, refusals = _stage_arm64_python_with_held_x64_helper(monkeypatch, tmp_path, times=2)

    assert len(refusals) == 2
    assert not (staged / "vcruntime140_1.dll").exists()
    assert (staged / "vcruntime140.dll").is_file()
    assert (staged / "python3.exe").read_bytes() == b"launcher"


def test_python_stage_fails_when_the_x64_vc_runtime_hold_never_clears(monkeypatch, tmp_path):
    with pytest.raises(PermissionError):
        _stage_arm64_python_with_held_x64_helper(monkeypatch, tmp_path, times=float("inf"))


def test_python_stage_keeps_vc_runtimes_on_other_targets(monkeypatch, tmp_path):
    from pm.registry import get_package

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "python.exe").write_bytes(b"launcher")
    (staged / "vcruntime140_1.dll").write_bytes(b"x64")

    monkeypatch.setattr("hermes_cli.macos_signing.sign_managed_python", lambda p: False)
    get_package("python").stage(None, staged, "3.14.7", "win32-x64")

    assert (staged / "vcruntime140_1.dll").is_file()


@pytest.mark.parametrize("target", ["win32-x64", "win32-arm64"])
def test_windows_python_also_answers_to_python3(monkeypatch, tmp_path, target):
    """`python3` must reach the pinned interpreter, not the Microsoft Store alias stub."""
    from pm.registry import get_package

    python = get_package("python")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "python.exe").write_bytes(b"launcher")
    monkeypatch.setattr("hermes_cli.macos_signing.sign_managed_python", lambda p: False)
    python.stage(None, staged, "3.14.7", target)
    assert (staged / "python3.exe").read_bytes() == b"launcher"
    assert python.verify(staged, target) == ""
    # An entry staged before the copy existed (or with a stale one) restages on install.
    (staged / "python3.exe").write_bytes(b"older launcher")
    assert "differs" in python.verify(staged, target)
    (staged / "python3.exe").unlink()
    assert "python3.exe is missing" in python.verify(staged, target)


def test_python3_alias_is_windows_only(monkeypatch, tmp_path):
    from pm.registry import get_package

    python = get_package("python")
    staged = tmp_path / "staged"
    (staged / "bin").mkdir(parents=True)
    (staged / "bin/python3").write_bytes(b"interpreter")
    monkeypatch.setattr("hermes_cli.macos_signing.sign_managed_python", lambda p: False)
    python.stage(None, staged, "3.14.7", "linux-x64")
    assert not (staged / "python3.exe").exists()
    assert python.verify(staged, "linux-x64") == ""


def test_verify_missing_binary_reports_path_and_listing(tmp_path):
    """A missing binary must say which path is missing and what the
    entry actually contains — the diagnosis that exposes a bad pin."""
    entry = tmp_path / "entry"
    (entry / "bin").mkdir(parents=True)
    (entry / "doc").write_text("x", encoding="utf-8")
    reason = FakeTool().verify(entry, current_target())
    assert "bin/faketool" in reason
    assert "missing" in reason
    assert "doc" in reason


def test_verify_probe_failure_reports_reason(tmp_path):
    """A probe that cannot run must say so, not just fail."""

    class ProbingTool(FakeTool):
        probe_version = True

    entry = tmp_path / "entry"
    (entry / "bin").mkdir(parents=True)
    (entry / "bin" / "faketool").write_bytes(b"\x00\x01 not an executable")
    reason = ProbingTool().verify(entry, current_target())
    assert "--version" in reason


def test_probe_args_override_used_by_verify(tmp_path):
    """A binary that rejects `--version` (ffmpeg's BtbN autobuild does) can
    override the probe argv; verify() must honor the override everywhere
    the probe is described, not just in the subprocess argv."""

    class DashesTool(FakeTool):
        probe_version = True
        probe_args = ["-version"]

    entry = tmp_path / "entry"
    (entry / "bin").mkdir(parents=True)
    (entry / "bin" / "faketool").write_bytes(b"\x00\x01 not an executable")
    reason = DashesTool().verify(entry, current_target())
    assert "-version" in reason
    assert "--version" not in reason


def test_ffmpeg_binary_rel_follows_the_build_source(tmp_path):
    """BtbN (Windows `.zip`, Linux `.tar.xz`) ships bin/ffmpeg under one
    top-level dir; martin-riedl's macOS zip is a single `ffmpeg` at the root."""
    from pm.registry import get_package

    ffmpeg = get_package("ffmpeg")
    entry = tmp_path / "entry"
    entry.mkdir()
    (entry / "ffmpeg").write_bytes(b"x")
    (entry / "bin").mkdir()
    (entry / "bin" / "ffmpeg").write_bytes(b"x")
    assert ffmpeg.binary(entry, "darwin-x64") == entry / "ffmpeg"
    assert ffmpeg.binary(entry, "darwin-arm64") == entry / "ffmpeg"
    assert ffmpeg.binary(entry, "linux-x64") == entry / "bin" / "ffmpeg"
    assert ffmpeg.binary(entry, "linux-arm64") == entry / "bin" / "ffmpeg"
    assert ffmpeg.probe_args == ["-version"]


def test_verify_arch_mismatch_reports_target(tmp_path):
    """A wrong-arch binary is diagnosed before any probe is attempted."""
    target = current_target()
    arch = target.rsplit("-", 1)[-1]
    wrong = 0xAA64 if arch == "x64" else 0x8664
    entry = tmp_path / "entry"
    (entry / "bin").mkdir(parents=True)
    buf = bytearray(b"MZ" + b"\x00" * 0x3E)
    buf[0x3C:0x40] = (0x40).to_bytes(4, "little")
    buf += b"PE\x00\x00" + wrong.to_bytes(2, "little") + b"\x00" * 64
    (entry / "bin" / "faketool").write_bytes(bytes(buf))
    reason = FakeTool().verify(entry, target)
    assert reason and "not a" in reason and target in reason


def test_install_verify_failure_reports_reason(pm_env):
    """The CI failure: an entry that installs but fails verification must
    surface WHY in the InstallError, not a bare status."""
    lockfile_path, _runtime, docroot, _base_url = pm_env
    # Archive whose layout does not match binary_rel (bin/faketool).
    _name, digest = make_tar(docroot, "faketool-2.0.tar.gz", {"nope/x": "y"})
    _pin(lockfile_path, "faketool", "2.0", digest)

    from pm.install import ensure

    with pytest.raises(InstallError) as exc:
        ensure("faketool", explicit=True)
    msg = str(exc.value)
    assert "failed verification" in msg
    assert "bin/faketool" in msg
    assert "missing" in msg



def test_store_path_dirs_include_node_npm_when_installed(tmp_path, monkeypatch):
    """The settled tools-on-path claim, made true: once node/npm are
    installed store packages (non-internal), their dirs enter the
    provisioned PATH. Regression test for the flag flip."""
    from pm import paths
    from pm.install import _store_path_dirs
    from pm.lock import Facts, Lockfile

    runtime = tmp_path / "runtime"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    lock_dir = tmp_path / "repo-lock"
    lock_dir.mkdir()
    lockfile_path = lock_dir / "lock.json"
    monkeypatch.setattr(paths, "lockfile_path", lambda: lockfile_path)

    lock = Lockfile(lockfile_path)
    for name in ("node", "npm"):
        lock.set_pin(name, "1", {"any": {"url": "x", "sha256": "0" * 64}})
    lock.save()

    # Fabricate installed node/npm entries in the store the way pm would.
    store = paths.store_root()
    facts_path = paths.facts_path()
    facts_path.parent.mkdir(parents=True, exist_ok=True)
    facts = Facts(facts_path) if facts_path.is_file() else None
    import json as _json

    if facts is None:
        facts_path.write_text(_json.dumps({"schema": 1, "packages": {}}), encoding="utf-8")
        facts = Facts(facts_path)
    for name in ("node", "npm"):
        entry = f"{name}-1"
        entry_dir = store / entry
        entry_dir.mkdir(parents=True, exist_ok=True)
        binary = registry.get_package(name).binary(entry_dir, current_target())
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"installed tool")
        facts.record(
            name, "1", entry,
            {"PATH": ["{store}/" + entry]}, store_root=store,
            target=current_target(),
            artifacts=["0" * 64],
        )
    monkeypatch.setattr(paths, "lockfile_path", lambda: lockfile_path)

    dirs = _store_path_dirs()
    assert any(d.endswith("node-1") for d in dirs), dirs
    assert any(d.endswith("npm-1") for d in dirs), dirs
    # npm extends node, and node's dir also holds node's bundled npm: npm's dir must win.
    npm_dir = next(i for i, d in enumerate(dirs) if d.endswith("npm-1"))
    assert npm_dir < next(i for i, d in enumerate(dirs) if d.endswith("node-1")), dirs

    # And the split holds: uv, still internal, contributes nothing even
    # if a (fabricated) fact exists for it.
    uv_entry = "uv-1"
    (store / uv_entry).mkdir(parents=True, exist_ok=True)
    facts.record("uv", "1", uv_entry, {"PATH": ["{store}/" + uv_entry]}, store_root=store)
    dirs = _store_path_dirs()
    assert not any(d.endswith("uv-1") for d in dirs), dirs
