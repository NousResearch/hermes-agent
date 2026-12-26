"""npm is its own pinned package: node's entry carries no npm, and npm installs itself
with the cli from its own tarball.

npm's cache stays out of the store's download entry: a cache beside the archive turned
the entry's removal into a tree delete that failed on Windows while Defender held the
fresh tarball copy (``[WinError 145] The directory is not empty: ...fetch-<sha>\\.npm-cache``).
"""

from __future__ import annotations

import io
import subprocess
import tarfile
from pathlib import Path

import pytest

import pm.install
import pm.packages
from pm.registry import get_package
from pm.store import Store, current_target


def _fake_node(store: Store, target: str) -> None:
    node_bin = get_package("node").binary(store.entry("node-1"), target)
    node_bin.parent.mkdir(parents=True, exist_ok=True)
    node_bin.write_bytes(b"node")


def _npm_tarball(path: Path) -> None:
    with tarfile.open(path, "w:gz") as tar:
        data = b"// npm cli"
        member = tarfile.TarInfo("package/bin/npm-cli.js")
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))


def test_npm_self_install_runs_its_own_cli_and_leaves_download_entry_holding_only_the_archive(
        tmp_path, monkeypatch):
    target = current_target()
    store = Store(tmp_path / "store")
    _fake_node(store, target)
    monkeypatch.setattr(pm.install, "_lockfile", lambda: None)
    monkeypatch.setattr(pm.install, "_installed_location",
                        lambda package, lockfile, target: ({"node": {"entry": "node-1"}}, store))

    caches: list[Path] = []
    clis: list[Path] = []

    def fake_npm(cmd, **kwargs):
        clis.append(Path(cmd[1]))
        assert Path(cmd[1]).read_bytes() == b"// npm cli"
        # Stand in for npm: cacache writes the installed tarball into the cache.
        cache = Path(kwargs["env"]["npm_config_cache"])
        content = cache / "_cacache" / "content-v2" / "sha512" / "b8" / "85"
        content.mkdir(parents=True)
        (content / "blob").write_bytes(b"tarball")
        caches.append(cache)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(pm.packages.subprocess, "run", fake_npm)

    entry = store.entry("fetch-" + "a" * 64)
    entry.mkdir(parents=True)
    archive = entry / "npm-1.0.0.tgz"
    _npm_tarball(archive)
    staged = tmp_path / "scratch" / "tree"

    get_package("npm").unpack(archive, staged, target)

    assert clis and clis[0].parts[-3:] == ("package", "bin", "npm-cli.js")
    assert [p.name for p in entry.iterdir()] == [archive.name]
    assert caches and not caches[0].is_relative_to(staged)


# npm's globalDir, spelled out per target so a wrong expression in pm cannot
# make this test agree with itself (lib/npm.js: `resolve(globalPrefix, 'lib',
# 'node_modules')`, or `resolve(globalPrefix, 'node_modules')` on win32).
NPM_GLOBAL_ROOT = {
    "win32-x64": "node_modules",
    "linux-x64": "lib/node_modules",
    "darwin-arm64": "lib/node_modules",
}


@pytest.mark.parametrize("target", sorted(NPM_GLOBAL_ROOT))
def test_npm_self_install_precreates_the_global_root(tmp_path, monkeypatch, target):
    """npm >= 11.19 realpaths the global root while building the ideal tree and
    exits 254 (`ENOENT lstat <prefix>/lib`) when the --prefix tree is bare."""
    store = Store(tmp_path / "store")
    _fake_node(store, target)
    monkeypatch.setattr(pm.install, "_lockfile", lambda: None)
    monkeypatch.setattr(pm.install, "_installed_location",
                        lambda package, lockfile, target: ({"node": {"entry": "node-1"}}, store))

    roots_when_npm_ran: list[bool] = []

    def fake_npm(cmd, **kwargs):
        prefix = Path(cmd[cmd.index("--prefix") + 1])
        roots_when_npm_ran.append((prefix / NPM_GLOBAL_ROOT[target]).is_dir())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(pm.packages.subprocess, "run", fake_npm)

    entry = store.entry("fetch-" + "b" * 64)
    entry.mkdir(parents=True)
    archive = entry / "npm-1.0.0.tgz"
    _npm_tarball(archive)
    staged = tmp_path / "scratch" / "tree"

    get_package("npm").unpack(archive, staged, target)

    assert roots_when_npm_ran == [True]


_NPM_CLI = "lib/node_modules/npm/bin/npm-cli.js"
_WINDOWS_SHIMS = {name: b"" for name in ("npm", "npm.cmd", "npm.ps1", "npx", "npx.cmd", "npx.ps1")}


@pytest.mark.parametrize("target, files, links, kept", [
    pytest.param("linux-x64", {"bin/node": b"node", _NPM_CLI: b""},
                 {"bin/npm": f"../{_NPM_CLI}", "bin/npx": f"../{_NPM_CLI}"}, ["bin/node"],
                 marks=pytest.mark.platforms("posix")),
    pytest.param("win32-x64", {"node.exe": b"node", "node_modules/npm/bin/npm-cli.js": b"", **_WINDOWS_SHIMS},
                 {}, ["node.exe"]),
])
def test_node_stage_drops_bundled_npm(tmp_path, target, files, links, kept):
    top = tmp_path / "staged" / f"node-v1-{target}"
    for rel, data in files.items():
        (top / rel).parent.mkdir(parents=True, exist_ok=True)
        (top / rel).write_bytes(data)
    for rel, link in links.items():
        (top / rel).symlink_to(link)
    staged = top.parent

    get_package("node").stage(Store(tmp_path / "store"), staged, "1", target)

    left = sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*")
                  if p.is_file() or p.is_symlink())
    assert left == kept
