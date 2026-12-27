"""pnpm stages from two archives into one entry: the native executable and its launcher's dist/.

pnpm 12's executable looks for the bundled node-gyp beside itself (``dist/node-gyp-bin``) to build
dependencies that ship a binding.gyp; the launcher package carries that dist/. The executable's own
manifest must survive the merge: node-deps reads pnpm's version from the package.json beside it.
"""

from __future__ import annotations

import errno
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from pm import Lockfile, get_package, paths
from pm.install import _prepare_artifacts
from pm.store import ALL_TARGETS

pytestmark = pytest.mark.usefixtures("isolated_store")  # package selection reads the store layout


def _tarball(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(f"package/{name}")
            info.size = len(content)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(content))
    return path


class _LocalArchives:
    """A store whose downloads are the given local archives, in artifact order."""

    def __init__(self, archives: list[Path]):
        self.archives = archives

    def fetch_many(self, artifacts, scratch, **_kwargs):
        return self.archives[:len(artifacts)]


def test_every_target_with_a_pinned_node_can_install_the_js_workspaces():
    """The dashboard, TUI and desktop source builds all install through pnpm on PM's node, so a
    target with a node pin but no pnpm pin cannot build them (Termux: "unavailable on
    linux-arm64-bionic" from `hermes dashboard`)."""
    package = get_package("pnpm")
    lock = Lockfile(paths.lockfile_path())
    version = lock.version("pnpm")
    for target in ALL_TARGETS:
        if not lock.artifacts("node", target):
            continue
        assert package.missing_reason(target) is None, target
        assert [a["url"] for a in lock.artifacts("pnpm", target)] == package.fetch_urls(version, target), target


def test_drift_skips_the_build_only_pnpm_on_a_sealed_install(tmp_path, monkeypatch):
    """The official image stages pnpm only in its frontend build stages and ships
    no pnpm in the runtime image, so drift() must not report it there: the
    "must rebuild the artifact" remedy cannot fix it (#161394)."""
    from pm import install, registry

    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))  # no host store answers for pnpm
    # A target that requires pnpm up front (Termux's on_demand makes it optional everywhere).
    monkeypatch.setattr(install, "current_target", lambda: "linux-x64")
    monkeypatch.setattr("pm.store.current_target", lambda: "linux-x64")
    monkeypatch.setattr(install.paths, "facts_path", lambda: tmp_path / "facts.json")
    monkeypatch.setattr(install.paths, "runtime_facts_path", lambda: tmp_path / "runtime-facts.json")
    (tmp_path / "facts.json").write_text("{}", encoding="utf-8")

    lock = json.loads(paths.lockfile_path().read_text(encoding="utf-8"))
    lock["packages"] = {name: lock["packages"][name] for name in ("pnpm",)}
    (tmp_path / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
    lockfile = Lockfile(tmp_path / "lock.json")
    monkeypatch.setattr(install, "_lockfile", lambda: lockfile)

    # Unsealed (git checkout): the missing pnpm is a real drift problem.
    monkeypatch.setattr(install, "sealed", lambda: False)
    assert install.drift() == {"pnpm": "not installed or outdated"}
    assert registry.tool_roots(["pnpm"]) == ["pnpm"]

    # Sealed install (docker/desktop): build-only packages are absent by design, so neither the
    # startup check nor the tool publish before a venv sync (`hermes pm install --extra`) owes it.
    monkeypatch.setattr(install, "sealed", lambda: True)
    assert install.drift() == {}
    assert registry.tool_roots(["pnpm"]) == []


def test_a_bare_install_provisions_pnpm_only_where_it_builds_the_frontends(monkeypatch):
    from pm import registry, store

    names = Lockfile(paths.lockfile_path()).names()
    monkeypatch.setattr(store, "current_target", lambda: "linux-x64")
    assert "pnpm" in registry.source_install_packages(names)
    monkeypatch.setattr(store, "current_target", lambda: "linux-arm64-bionic")
    assert "pnpm" not in registry.source_install_packages(names)


@pytest.mark.parametrize(("locked", "expected", "status"), [
    (("pnpm",), ["? pnpm: not installed"], 0),
    (("node", "pnpm"), ["✗ node: not installed", "? pnpm: not installed"], 1),
])
def test_pm_doctor_on_termux_does_not_fail_on_the_pnpm_it_fetches_on_demand(
        tmp_path, monkeypatch, capsys, locked, expected, status):
    import argparse

    from pm import cli

    lock = json.loads(paths.lockfile_path().read_text(encoding="utf-8"))
    lock["packages"] = {name: lock["packages"][name] for name in locked}
    (tmp_path / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(cli, "_lockfile", lambda: Lockfile(tmp_path / "lock.json"))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(cli, "current_target", lambda: "linux-arm64-bionic")
    monkeypatch.setattr(cli, "_doctor_uv_cache", lambda **_: 0)

    assert cli.cmd_doctor(argparse.Namespace()) == status
    assert capsys.readouterr().out.splitlines() == expected


@pytest.mark.parametrize("target", ["linux-x64", "win32-x64", "linux-arm64-bionic"])
def test_pnpm_entry_holds_the_executable_and_the_launchers_dist(tmp_path, target):
    package = get_package("pnpm")
    lock = Lockfile(paths.lockfile_path())
    version = lock.version("pnpm")
    artifacts = lock.artifacts("pnpm", target)
    # Extraction follows the lock's artifact order: the executable first, then the launcher.
    assert [artifact["url"] for artifact in artifacts] == package.fetch_urls(version, target)
    executable = package.binary_rel["win32" if target.startswith("win32") else "posix"]
    exe_name = artifacts[0]["url"].rsplit("/-/", 1)[0].removeprefix("https://registry.npmjs.org/")
    exe = _tarball(tmp_path / "exe.tgz", {
        executable: b"native pnpm", "package.json": json.dumps({"name": exe_name, "version": version}).encode(),
        "LICENSE": b"license"})
    launcher = _tarball(tmp_path / "launcher.tgz", {
        "package.json": json.dumps({"name": "pnpm", "version": version}).encode(), "bin/pnpm.cjs": b"launcher",
        "dist/pnpm.cjs": b"bundle", "dist/node-gyp-bin/node-gyp": b"#!/bin/sh\n",
        "dist/node_modules/node-gyp/package.json": b'{"name": "node-gyp"}'})
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    staged = _prepare_artifacts(package, _LocalArchives([exe, launcher]), scratch, artifacts, version, target)

    assert package.binary(staged, target).read_bytes() == b"native pnpm"
    assert (staged / "dist/node-gyp-bin/node-gyp").is_file()
    assert (staged / "dist/node_modules/node-gyp/package.json").is_file()
    assert json.loads((staged / "package.json").read_text(encoding="utf-8"))["name"] == exe_name
    # Only the launcher's dist/ is kept: its JS entry point never shadows the executable.
    assert not (staged / "bin").exists()
    assert not (staged / "package").exists()


def test_pnpm_dirs_replace_every_case_twin_of_their_names():
    """Windows hands Python upper-cased env names, and a child given both spellings picks one
    arbitrarily: the Hermes-owned store must be the only spelling left."""
    from pm.packages import pnpm_env

    env = pnpm_env({"PNPM_CONFIG_STORE_DIR": "/elsewhere/store", "Pnpm_Config_Cache_Dir": "/elsewhere/cache"})

    assert [key for key in env if key.upper().startswith("PNPM_CONFIG_")] == [
        "pnpm_config_store_dir", "pnpm_config_cache_dir", "pnpm_config_state_dir"]
    assert "/elsewhere" not in "".join(env.values())


class TestScannerHolds:
    """A Windows scanner opens what extraction just wrote, so moving or deleting it is refused for a
    moment ([WinError 32] on a file, [WinError 5] on a directory, both EACCES). The flatten_single_dir
    hoist waits that out (#131884); pnpm unpacks with its own hoist."""

    @pytest.fixture(autouse=True)
    def instant_backoff(self, monkeypatch):
        from pm import filesystem

        monkeypatch.setattr(filesystem, "_HELD_RETRY_DELAYS", (0,) * len(filesystem._HELD_RETRY_DELAYS))

    def _hold_after_extract(self, monkeypatch, name: str, times: float) -> list[str]:
        from pm import store

        refusals: list[str] = []
        extracted: list[Path] = []
        real_extract, real_rename, real_unlink = store.extract, os.rename, os.unlink

        def extract(archive, dest):
            real_extract(archive, dest)
            extracted.append(dest)

        def refuse(path):
            if extracted and os.path.basename(os.fspath(path)) == name and len(refusals) < times:
                refusals.append(name)
                raise PermissionError(errno.EACCES, "The process cannot access the file because it is being "
                                      "used by another process", os.fspath(path))

        def rename(src, dst, *args, **kwargs):
            refuse(src)
            return real_rename(src, dst, *args, **kwargs)

        def unlink(path, *args, **kwargs):
            refuse(path)
            return real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(store, "extract", extract)
        monkeypatch.setattr(os, "rename", rename)
        monkeypatch.setattr(os, "unlink", unlink)
        return refusals

    def _stage(self, tmp_path: Path) -> Path:
        package = get_package("pnpm")
        lock = Lockfile(paths.lockfile_path())
        exe = _tarball(tmp_path / "exe.tgz", {"pnpm.exe": b"native pnpm", "package.json": b"{}"})
        launcher = _tarball(tmp_path / "launcher.tgz", {
            "package.json": b"{}", "bin/pnpm.cjs": b"launcher", "dist/pnpm.cjs": b"bundle"})
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        return _prepare_artifacts(package, _LocalArchives([exe, launcher]), scratch,
                                  lock.artifacts("pnpm", "win32-x64"), lock.version("pnpm"), "win32-x64")

    @pytest.mark.parametrize("held", ["pnpm.exe", "dist", "pnpm.cjs"],
                             ids=["executable-hoist", "launcher-dist-hoist", "launcher-leftover-removal"])
    def test_staging_waits_out_a_scanner_hold(self, tmp_path, monkeypatch, held):
        refusals = self._hold_after_extract(monkeypatch, held, times=2)

        staged = self._stage(tmp_path)

        assert refusals == [held, held]
        assert (staged / "pnpm.exe").read_bytes() == b"native pnpm"
        assert (staged / "dist" / "pnpm.cjs").read_bytes() == b"bundle"
        assert not (staged / "bin").exists() and not (staged / "package").exists()

    def test_a_hold_that_never_clears_still_fails_the_install(self, tmp_path, monkeypatch):
        self._hold_after_extract(monkeypatch, "dist", times=float("inf"))

        with pytest.raises(PermissionError):
            self._stage(tmp_path)


def test_pnpm_verify_probes_in_entry_dir_not_callers_cwd(tmp_path, monkeypatch):
    """#158773: pnpm 12 inspects the nearest package.json from cwd even on
    `--version`, failing with ERR_PNPM_OTHER_PM_EXPECTED inside an npm-pinned
    project. verify() must run the probe in the staged entry directory."""
    import subprocess

    from pm import packages as pm_packages
    from pm.filesystem import native
    from pm.store import current_target

    package = get_package("pnpm")
    target = current_target()
    entry = tmp_path / "staged-pnpm"
    entry.mkdir()
    binary = package.binary(entry, target)
    assert binary is not None
    binary.write_bytes(b"#!/bin/sh\n")
    (entry / "package.json").write_text('{"name": "@pnpm/exe"}', encoding="utf-8")

    caller_project = tmp_path / "npm-project"
    caller_project.mkdir()
    (caller_project / "package.json").write_text(
        json.dumps({"name": "p", "packageManager": "npm@10.9.2"}),
        encoding="utf-8",
    )
    monkeypatch.chdir(caller_project)
    monkeypatch.setattr(package, "_probe_env", dict)

    observed: list[tuple[list[str], str | None]] = []

    def fake_run(cmd, **kwargs):
        observed.append((list(cmd), kwargs.get("cwd")))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"12.0.0\n", stderr=b"")

    monkeypatch.setattr(pm_packages.subprocess, "run", fake_run)

    assert package.probe_cwd is True
    assert package.verify(entry, target) == ""
    assert observed == [([native(binary), "--version"], native(binary.parent))]

