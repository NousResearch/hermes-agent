"""plugin-receipts through discovery, detection and the engine. Expected images are derived from the
tagged code: v0.21.6 hermes_cli/plugins_cmd_catalog.py:103-117,150-169 (the nested block) and
hermes_cli/plugins_cmd_git.py:37-55 (utf-8-sig read; json.dumps(indent=2, sort_keys=True) + newline
through atomic_write_text without preserve_mode: an existing file ends at mkstemp's 0600)."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.detect.report import Datum
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plugin_receipts import BINDING, NOTICES, VARIANTS

PASS = "plugin-receipts"
KEY = "plugins/.install-metadata.json"
TARGETS = [t for t in RELEASES if PASS in plan.PLANS.get(t, {})]
PLANS = {r: {PASS: plan.PLANS[r][PASS]} for r in TARGETS}
UPGRADE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]

FLAT = {"source": "o/r#tag", "revision": "ABC", "catalog_name": "n", "x": 0}
NESTED = {"source": "o/r#tag", "revision": "ABC", "x": 0,
          "catalog": {"name": "n", "repo": "o/r", "tier": "community", "pin": "abc", "sha": "abc"}}


def execute(root, target="1.0.2", *, umask=0o027, windows=False, later=False, holds=(), owed=0):
    machine = replace(
        Machine.current(),
        umask=umask,
        family="win32" if windows else "linux",
        platform=WINDOWS if windows else POSIX,
        managed_file=lambda name: None,
    )
    registry = Registry(PLANS, plan.PASSES, {PASS: replace(BINDING, machine=machine)}, VARIANTS)
    source = RELEASES[RELEASES.index(target) - 1]
    migration = api.Migration(source, target, registry.steps(target), holds=holds)
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    evidence = detect(installation)
    if later:
        evidence = replace(evidence, data=(Datum("root", KEY, "known", "1.0.2", None, ()), *evidence.data))
    result = run(installation, [migration], reporter=reporter, evidence=evidence)
    assert len(result.owed) == owed, result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], result.owed


def put(root: Path, rel: str, data: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def sidecar(root: Path, metadata, *, dirs=(), raw: bytes | None = None) -> Path:
    for name in dirs:
        (root / "plugins" / name).mkdir(parents=True, exist_ok=True)
    return put(root, KEY, raw if raw is not None else json.dumps(metadata).encode())


def image(metadata) -> bytes:
    return (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()


@pytest.fixture
def symlinks(tmp_path: Path) -> None:
    # Same probe as tests/preflight/conftest.py: a standard Windows user cannot create symlinks.
    if "symlinks" in os.environ.get("HERMES_UPGRADE_TEST_DISABLE", "").split(","):
        pytest.skip("symlinks disabled by test override")
    link = tmp_path / "probe-link"
    try:
        link.symlink_to("absent")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    link.unlink()


def snapshot(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mode, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".upgrade" not in p.parts
    }


@pytest.mark.parametrize("target", TARGETS)
def test_catalogue_fixture_every_target(tmp_path, target):
    tree = put(tmp_path, "plugins/p/plugin.yaml", b"name: p\n")
    path = sidecar(tmp_path, {"p": FLAT, "q": {"catalog_name": "m"}}, dirs=["p"])
    path.chmod(0o644)
    assert execute(tmp_path, target)[0] == [False]
    # q has no directory under plugins/: no lookup reaches it, so it stays flat.
    assert path.read_bytes() == image({"p": NESTED, "q": {"catalog_name": "m"}})
    if harness.compare_modes():
        assert path.stat().st_mode & 0o777 == 0o600
    assert tree.read_bytes() == b"name: p\n" and not (tmp_path / (KEY + ".lock")).exists()
    before = snapshot(tmp_path)
    assert execute(tmp_path, target)[0] == [True]
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "record",
    [
        {**FLAT, "catalog": {}},
        {"source": "s", "catalog_name": ""},
        {"source": "s", "catalog_name": 0},
        {"source": "s"},
        "not a mapping",
        None,
    ],
    ids=["empty-mapping-wins", "empty-name", "zero-name", "no-name", "string", "null"],
)
def test_records_left_alone(tmp_path, record):
    path = sidecar(tmp_path, {"p": record}, dirs=["p"])
    before = snapshot(tmp_path)
    assert execute(tmp_path)[0] == [True]
    assert snapshot(tmp_path) == before and path.exists()


def test_coercions_and_other_keys(tmp_path):
    record = {"catalog_name": ["a"], "catalog_tier": "", "revision": 12, "source": None, "catalog": None,
              "pinned": True, "ünï": "kept"}
    path = sidecar(tmp_path, {"p": record, "z": {"catalog_name": "m"}}, dirs=["p", "z"])
    execute(tmp_path, "0.21.6")
    expected = {"revision": 12, "source": None, "pinned": True, "ünï": "kept",
                "catalog": {"name": "['a']", "repo": "", "tier": "community", "pin": "12", "sha": "12"}}
    z = {"catalog": {"name": "m", "repo": "", "tier": "community", "pin": "", "sha": ""}}
    assert path.read_bytes() == image({"p": expected, "z": z})
    assert b"\\u00fcn\\u00ef" in path.read_bytes()  # ensure_ascii default


@pytest.mark.parametrize(
    "raw,detail",
    [(b"[]", "not a JSON object"), (b"{", "not valid JSON"), (b"", "not valid JSON"),
     (b"null", "not a JSON object")],
    ids=["array", "truncated", "empty", "null"],
)
def test_unreadable_sidecar_is_reported_and_kept(tmp_path, raw, detail):
    # SK07: the release's reader raises PluginOperationError and every lookup answers None
    # (v1.0.2 hermes_cli/plugins_cmd_git.py:38-49, plugins_cmd_catalog.py:107-110): kept and reported.
    sidecar(tmp_path, None, dirs=["p"], raw=raw)
    before = snapshot(tmp_path)
    skipped, owed = execute(tmp_path, owed=1)
    assert skipped == [False] and detail in owed[0].message and "Left as it is" in owed[0].message
    assert (owed[0].home, owed[0].kind) == ("root", "damaged")
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "raw",
    [b'{"n": ' + b"9" * 5000 + b"}", b'{"d": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"],
    ids=["oversized-integer", "too-deep"],
)
def test_parser_rejection_is_scoped_to_its_sidecar(tmp_path, raw):
    # SK07 / owner rule 3A: a plain ValueError (integer digit limit) or RecursionError from the
    # parser is damage to this receipt: reported and kept; the healthy profile receipt still nests.
    sidecar(tmp_path, None, dirs=["p"], raw=raw)
    profile = tmp_path / "profiles/a"
    path = sidecar(profile, {"p": FLAT}, dirs=["p"])
    before = snapshot(tmp_path / "plugins")
    skipped, owed = execute(tmp_path, owed=1)
    assert skipped == [False, False] and (owed[0].home, owed[0].kind) == ("root", "damaged")
    assert "not valid JSON" in owed[0].message
    assert snapshot(tmp_path / "plugins") == before
    assert path.read_bytes() == image({"p": NESTED})


def test_directory_at_sidecar_path_is_reported(tmp_path):
    (tmp_path / KEY).mkdir(parents=True)
    (tmp_path / "plugins/p").mkdir()
    _, owed = execute(tmp_path, owed=1)
    assert "a directory" in owed[0].message and (tmp_path / KEY).is_dir()


def test_absent_and_dangling_sidecar_are_silent(tmp_path, symlinks):
    (tmp_path / "plugins/p").mkdir(parents=True)
    assert execute(tmp_path)[0] == [True]
    (tmp_path / KEY).symlink_to("missing.json")
    assert execute(tmp_path)[0] == [True]
    assert (tmp_path / KEY).is_symlink() and not (tmp_path / KEY).exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs on this platform")
@pytest.mark.parametrize("linked", [False, True], ids=["fifo", "link-to-fifo"])
def test_special_sidecar_is_reported_without_opening(tmp_path, linked):
    (tmp_path / "plugins/p").mkdir(parents=True)
    fifo = tmp_path / ("fifo" if linked else KEY)
    os.mkfifo(fifo)  # opening it for reading would block the run
    if linked:
        (tmp_path / KEY).symlink_to(fifo)
    _, owed = execute(tmp_path, owed=1)
    assert "not a regular file" in owed[0].message and fifo.is_fifo()


@pytest.mark.skipif(os.name == "nt", reason="a backslash is a separator in Windows file names")
def test_unaddressable_plugin_name_is_kept_and_reported(tmp_path):
    # SK06: a legal POSIX directory name the engine's portable path policy rejects. The release can
    # reach its record (v1.0.2 hermes_cli/plugins_cmd.py:747-759); the tool keeps and reports it and
    # still nests the addressable sibling, without rolling the migration back.
    path = sidecar(tmp_path, {"local\\name": FLAT, "next": FLAT}, dirs=["local\\name", "next"])
    skipped, owed = execute(tmp_path, owed=1)
    assert skipped == [False] and "cannot address" in owed[0].message
    assert path.read_bytes() == image({"local\\name": FLAT, "next": NESTED})


def test_inadmissible_metadata_only_key_is_unreachable(tmp_path):
    # No entry of that name: no lookup reaches the record, nothing is uncertain.
    path = sidecar(tmp_path, {"local\\name": FLAT, "c:x": FLAT, "next": FLAT}, dirs=["next"])
    assert execute(tmp_path)[0] == [False]
    assert path.read_bytes() == image({"local\\name": FLAT, "c:x": FLAT, "next": NESTED})
    assert execute(tmp_path)[0] == [True]


def test_bom_is_accepted_and_dropped(tmp_path):
    path = sidecar(tmp_path, None, dirs=["p"], raw=b"\xef\xbb\xbf" + json.dumps({"p": FLAT}).encode())
    execute(tmp_path)
    assert path.read_bytes() == image({"p": NESTED})


def test_undecodable_sidecar_is_reported_and_kept(tmp_path):
    sidecar(tmp_path, None, dirs=["p"], raw=b'{"p": {"catalog_name": "\xff"}}')
    before = snapshot(tmp_path)
    _, owed = execute(tmp_path, owed=1)
    assert "not UTF-8" in owed[0].message and snapshot(tmp_path) == before


def test_symlinked_sidecar_with_work_is_reported(tmp_path, symlinks):
    real = put(tmp_path, "elsewhere.json", json.dumps({"p": FLAT}).encode())
    (tmp_path / "plugins/p").mkdir(parents=True)
    (tmp_path / KEY).symlink_to(real)
    _, owed = execute(tmp_path, owed=1)
    assert "symlinked" in owed[0].message and json.loads(real.read_bytes()) == {"p": FLAT}


def test_nested_key_names_are_not_reachable(tmp_path):
    put(tmp_path, "plugins/a/b/plugin.yaml", b"")
    path = sidecar(tmp_path, {"a/b": FLAT, "..": FLAT, "": FLAT, "file": FLAT}, dirs=[])
    put(tmp_path, "plugins/file", b"not a dir")
    before = snapshot(tmp_path)
    assert execute(tmp_path)[0] == [True]
    assert snapshot(tmp_path) == before and path.exists()


def test_windows_newlines(tmp_path):
    path = sidecar(tmp_path, {"p": FLAT}, dirs=["p"])
    execute(tmp_path, windows=True)
    assert path.read_bytes() == image({"p": NESTED}).replace(b"\n", b"\r\n")


def test_held_profile_and_later_evidence(tmp_path):
    for home in (tmp_path, tmp_path / "profiles/a", tmp_path / "profiles/b"):
        sidecar(home, {"p": FLAT}, dirs=["p"])
    held = snapshot(tmp_path / "profiles/b")
    execute(tmp_path, holds=(api.Hold("t", lambda h: "held" if h.profile == "b" else None),), owed=1)
    assert (tmp_path / KEY).read_bytes() == image({"p": NESTED})
    assert (tmp_path / "profiles/a" / KEY).read_bytes() == image({"p": NESTED})
    assert snapshot(tmp_path / "profiles/b") == held
    root_only = tmp_path / "later"
    sidecar(root_only, {"p": FLAT}, dirs=["p"])
    before = snapshot(root_only)
    # A level later than the target (1.0.2 > 0.23.6) vetoes the fixed datum.
    assert execute(root_only, "0.23.6", later=True)[0] == [True] and snapshot(root_only) == before


def test_notice_is_non_firing(tmp_path):
    assert not NOTICES["other-stores-plugin-version"].applies(discover(tmp_path).root)


@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.20.0", "0.20.1"])
def test_stages_from_0_21_6_on_skip(tmp_path, lineage):
    # No positive witness exists (pass_pairs and witnesses are empty); every later stage is unchanged.
    for release in RELEASES[RELEASES.index("0.21.6") :]:
        root = harness.stage(lineage, release, tmp_path / release)
        before = snapshot(root)
        skipped, _ = execute(root, "0.21.6")
        assert all(skipped) and snapshot(root) == before, release


def test_no_golden_witness():
    assert all(not harness.pass_pairs(PASS, t) for t in TARGETS)
    assert not harness.witnesses("plugins-nest-catalog-record")


def test_recovery_after_crash(tmp_path):
    path = sidecar(tmp_path, {"p": FLAT}, dirs=["p"])
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_plugin_receipts import execute,Path,sys; execute(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    assert path.read_bytes() == image({"p": NESTED})
    assert execute(tmp_path)[0] == [True]
