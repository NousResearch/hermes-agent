"""Behavior contracts for pm's bionic target + DebPackage + stage_only.

The lock VALUES are bumped by review; these tests pin the relationships:
the linux-arm64-bionic rows exist and agree with their suppliers' shapes,
DebPackage extraction is hardened, and cross-target staging never touches
this host's installed facts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def lock():
    return json.loads((REPO_ROOT / "pm" / "lock.json").read_text(encoding="utf-8"))


def test_all_targets_includes_bionic():
    from pm.store import ALL_TARGETS

    assert "linux-arm64-bionic" in ALL_TARGETS
    assert ALL_TARGETS.count("linux-arm64-bionic") == 1


def _assert_pinned_bionic_row(lock, pkg, url_suffix_re):
    """The bionic rows are DELIBERATE explicit pins: the version axis follows
    main (the desktop artifacts), while the termux/TUR suppliers rotate or
    lag, so the bionic row pins whatever the supplier actually ships today.
    The stage path consumes the row's url+sha256 directly. The contract:
    the row exists, is https, matches the supplier's filename shape, and
    fetch_url AGREES with the pinned row for this target."""
    import re as _re

    row = lock["packages"][pkg]["artifacts"].get("linux-arm64-bionic")
    assert row, f"{pkg} has no linux-arm64-bionic artifact"
    assert row["url"].startswith("https://"), f"{pkg} bionic row not https"
    m = _re.search(url_suffix_re, row["url"])
    assert m, f"{pkg} bionic url shape: {row['url']}"
    assert _re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
    from pm.registry import get_package

    cls = get_package(pkg)
    # fetch_url must reproduce the pinned row exactly for this target
    # (the pinned version is recovered from the URL itself).
    assert cls.fetch_url(m.group("ver"), "linux-arm64-bionic") == row["url"]


def test_python_bionic_row_matches_supplier(lock):
    """The Python package definition and lock must agree on the termux-main artifact."""
    _assert_pinned_bionic_row(lock, "python", r"/p/python/python_(?P<ver>[0-9.]+(?:-[0-9]+)?)_aarch64\.deb$")
def test_node_bionic_row_matches_supplier(lock):
    """The node bionic row is an explicit pin of the termux-main nodejs .deb;
    the row and Nodejs.fetch_url(bionic arm) must agree."""
    _assert_pinned_bionic_row(lock, "node", r"nodejs_(?P<ver>[0-9.]+)-1_aarch64\.deb$")
def test_termux_docker_row_pins_digest(lock):
    row = lock["packages"]["termux-docker"]["artifacts"]["linux-arm64-bionic"]
    version = lock["packages"]["termux-docker"]["version"]
    assert version.startswith("sha256:")
    assert len(version) == 7 + 64
    assert row["url"] == f"docker://termux/termux-docker@{version}"


def test_identity_reads_digestless_artifacts_as_unpinned(tmp_path):
    """A docker-reference artifact carries no sha256 field (its digest lives
    in the version, checked by the version compare). _identity must read it
    as "nothing digest-bound to compare" — returning None, not raising —
    or `pm doctor` crashes on the only target termux-docker resolves on."""
    from pm.install import _identity
    from pm.lock import Lockfile

    digest = "sha256:" + "a" * 64
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps({"schema": 1, "packages": {
        "termux-docker": {"version": digest, "artifacts": {
            "linux-arm64-bionic": {"url": f"docker://termux/termux-docker@{digest}"}}},
        "tool": {"version": "1.0", "artifacts": {
            "linux-arm64-bionic": [
                {"url": "https://example.test/a.tgz", "sha256": "b" * 64},
                {"url": "https://example.test/b.tgz", "sha256": "c" * 64}]}},
    }}))
    lockfile = Lockfile(lock_path)
    assert _identity(lockfile, "termux-docker", "linux-arm64-bionic") is None
    assert _identity(lockfile, "missing", "linux-arm64-bionic") is None
    assert _identity(lockfile, "tool", "linux-arm64-bionic") == (
        "linux-arm64-bionic", ("b" * 64, "c" * 64))
    # The shipped row itself must read back unpinned, not KeyError.
    assert _identity(Lockfile(REPO_ROOT / "pm" / "lock.json"),
                     "termux-docker", "linux-arm64-bionic") is None


def test_python_bionic_pin_is_independent_of_desktop_build_version(lock):
    from pm.registry import get_package

    py = get_package("python")
    package = lock["packages"]["python"]
    assert py.fetch_url(package["version"], "linux-arm64-bionic") == package["artifacts"]["linux-arm64-bionic"]["url"]
    assert py.deb_package == "python"


def test_uv_bionic_row_matches_supplier(lock):
    """The uv bionic row is an explicit pin of the termux-main pool .deb;
    the row and Uv.fetch_url(bionic arm) must agree."""
    _assert_pinned_bionic_row(lock, "uv", r"/u/uv/uv_(?P<ver>[0-9.]+)_aarch64\.deb$")
@pytest.mark.parametrize("name,main,on_path", [
    ("python", None, True), ("uv", "bin/uv", False), ("node", "bin/node", True),
])
def test_registered_bionic_stage_preserves_host_facts(tmp_path, monkeypatch, lock, name, main, on_path):
    import hashlib
    from pm import paths
    from pm.install import stage_only
    from pm.lock import Lockfile
    from pm.package import InstallError
    from pm.registry import get_package
    from pm.store import Store
    from tests.termux_fixtures import build_deb, elf_with_runpath

    target = "linux-arm64-bionic"
    payload = elf_with_runpath(get_package("python")._BIONIC_RUNPATH)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(paths, "lockfile_path", lambda: tmp_path / "lock.json")
    facts = paths.facts_path()
    facts.parent.mkdir(parents=True, exist_ok=True)
    facts.write_bytes(b'{"sentinel": "host state must not change"}')
    before = facts.read_bytes()
    if main is None:
        # Archive filename is the independent supplier authority, not main_rel().
        version = lock["packages"]["python"]["artifacts"][target]["url"].rsplit("/", 1)[1].split("_")[1]
        main = "bin/python" + ".".join(version.split(".")[:2])
    relative = "data/data/com.termux/files/usr/" + main
    package = get_package(name)
    store = Store(paths.store_root())

    def archive(files):
        deb = tmp_path / "fixture.deb"
        build_deb(deb, {"Package": name, "Version": "1.0"}, files)
        digest = hashlib.sha256(deb.read_bytes()).hexdigest()
        lock = Lockfile(paths.lockfile_path())
        lock.set_pin(name, "1.0", {target: {"url": "https://example.test/fixture.deb", "sha256": digest}})
        lock.save()
        cached = store.entry(f"fetch-{digest}")
        cached.mkdir(parents=True)
        (cached / "fixture.deb").write_bytes(deb.read_bytes())

    def no_exec(*args, **kwargs):
        pytest.fail(f"cross-target staging executed foreign bytes: {args}")

    monkeypatch.setattr("pm.packages.subprocess.run", no_exec)
    archive({relative: payload})
    entry = stage_only(name, target)
    assert (entry / relative).read_bytes() == payload
    assert package.binary(entry, target) == entry / relative
    assert package.env(entry, target).get("PATH") == ([str((entry / relative).parent)] if on_path else None)
    assert stage_only(name, target) == entry
    archive({"unrelated": b"not the main executable"})
    with pytest.raises(InstallError, match="missing"):
        stage_only(name, target)
    assert (entry / relative).read_bytes() == payload
    assert facts.read_bytes() == before


def test_deb_rejects_traversal_before_touching_outside(tmp_path):
    from pm.package import DebPackage, InstallError
    from tests.termux_fixtures import build_deb

    sentinel = tmp_path / "escape"
    sentinel.write_bytes(b"owned outside extraction")
    deb = tmp_path / "evil.deb"
    build_deb(deb, {"Package": "evil"}, {"../escape": b"overwrite"})
    with pytest.raises(InstallError, match="unsafe|escape|traversal"):
        DebPackage().unpack(deb, tmp_path / "staged", "linux-arm64-bionic")
    assert sentinel.read_bytes() == b"owned outside extraction"


TERMUX_RUNPATH = "/data/data/com.termux/files/usr/lib:/data/data/com.termux/files/usr/lib"


def test_bionic_python_is_staged_to_load_the_libpython_beside_it(tmp_path):
    """Regression for #158261: the launcher had to put that folder on LD_LIBRARY_PATH for everyone."""
    from pm.elf import runpath
    from pm.registry import get_package
    from tests.termux_fixtures import elf_with_runpath

    target = "linux-arm64-bionic"
    python = get_package("python")
    interpreter = tmp_path / python.prefix_rel / python.main_rel(target)
    interpreter.parent.mkdir(parents=True)
    shipped = elf_with_runpath(TERMUX_RUNPATH)
    interpreter.write_bytes(shipped)
    assert "libpython" in python.verify(tmp_path, target)

    python.stage(None, tmp_path, "1.0", target)

    first, fallback = runpath(interpreter).split(":")
    assert first == "$ORIGIN/../lib"
    assert fallback in TERMUX_RUNPATH.split(":")
    assert len(interpreter.read_bytes()) == len(shipped)
    assert python.verify(tmp_path, target) == ""


def test_bionic_python_without_a_runpath_is_refused(tmp_path):
    from pm.package import InstallError
    from pm.registry import get_package

    target = "linux-arm64-bionic"
    python = get_package("python")
    interpreter = tmp_path / python.prefix_rel / python.main_rel(target)
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"not an interpreter")
    with pytest.raises(InstallError, match="lib folder"):
        python.stage(None, tmp_path, "1.0", target)


def test_a_damaged_bionic_python_is_a_verify_finding_not_a_crash(tmp_path):
    from pm.registry import get_package
    from tests.termux_fixtures import elf_with_runpath

    target = "linux-arm64-bionic"
    python = get_package("python")
    interpreter = tmp_path / python.prefix_rel / python.main_rel(target)
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(elf_with_runpath(TERMUX_RUNPATH)[:40])
    assert "RUNPATH" in python.verify(tmp_path, target)
