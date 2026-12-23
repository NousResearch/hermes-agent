"""checkpoint-open: archive pre-v2 children; from 0.23.0 refresh the initialized store's excludes.

No reference witness exists (DRIVER.md: NOT EXERCISED; the seeds already hold an archived layout), so
the expected results come from the tagged code (v2026.8.3:tools/checkpoint_manager.py:373-441,
v0.23.0:tools/checkpoint_manager.py:591-673), never from the code under test.
"""

import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, rollback, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import checkpoint_open, plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

PASS = "checkpoint-open"
TARGETS = [t for t in RELEASES if PASS in plan.PLANS.get(t, {})]
NOW = datetime(2026, 12, 16, 8, 30, 15, tzinfo=UTC)
STAMP = "legacy-20261216-093015"  # local time at UTC+1 (Europe/Warsaw in December)
WARSAW = timezone(timedelta(hours=1))  # a fixed offset: only the conversion is tested, no zone database
ENABLED = "checkpoints:\n  enabled: true\n"
# The literal list of v0.23.0:tools/checkpoint_manager.py:98-163, written out independently.
EXCLUDES = [
    "node_modules/",
    "dist/",
    "build/",
    "target/",
    "out/",
    ".next/",
    ".nuxt/",
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    ".cache/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "coverage/",
    ".coverage",
    ".venv/",
    "venv/",
    "env/",
    ".git/",
    ".hg/",
    ".svn/",
    ".worktrees/",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.o",
    "*.a",
    "*.jar",
    "*.class",
    "*.exe",
    "*.obj",
    "*.mp4",
    "*.mov",
    "*.mkv",
    "*.webm",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.7z",
    "*.rar",
    "*.iso",
    ".env",
    ".env.*",
    ".env.local",
    ".env.*.local",
    ".DS_Store",
    "Thumbs.db",
    "*.log",
    "chrome_cdp_profile/",
    "agent-browser-chrome-*/",
]
TEXT = "\n".join(EXCLUDES) + "\n"


def machine(**changes) -> Machine:
    base = replace(
        Machine.current(),
        now=lambda: NOW,
        local_zone=WARSAW,
        umask=0o022,
        managed_file=lambda _: None,
        hermes_env=lambda _: None,
        platform=POSIX,
    )
    return replace(base, **changes)


def apply(root: Path, before: str, after: str, *, fixed: Machine | None = None):
    binding = replace(checkpoint_open.BINDING, machine=fixed or machine())
    registry = Registry(plan.PLANS, plan.PASSES, {PASS: binding}, checkpoint_open.VARIANTS)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after))],
        reporter=reporter,
        evidence=detect(installation),
    )
    return result, [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def require_symlinks(tmp_path: Path) -> None:
    # A standard Windows account may not create links (WinError 1314); the elevated run covers them.
    probe = tmp_path / ".link-probe"
    try:
        probe.symlink_to("missing")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or isinstance(exc, (PermissionError, NotImplementedError)):
            pytest.skip("symbolic links are not available to this account")
        raise
    probe.unlink()


def unprivileged() -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX permission bits do not restrict this account")


def enable(home: Path, text: str = ENABLED) -> None:
    # Ruling C1: a Desktop-created agent snapshots only where the stored configuration enables it.
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text)


GATED = [t for t in TARGETS if RELEASES.index(t) >= RELEASES.index("0.21.6")]


def tree(home: Path) -> dict[str, tuple]:
    out = {}
    for p in sorted(home.rglob("*")):
        rel = p.relative_to(home).as_posix()
        if not rel.startswith(".upgrade"):
            st = p.lstat()
            out[rel] = (st.st_mode, st.st_ino, p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


def legacy_layout(home: Path) -> None:
    base = home / "checkpoints"
    (base / "foo").mkdir(parents=True)
    (base / "foo" / "HEAD").write_text("ref: refs/heads/main\n")
    (base / "foo" / "objects" / "ab").mkdir(parents=True)
    (base / "foo" / "objects" / "ab" / "cd").write_bytes(b"\x00blob")
    (base / "stray").write_text("plain file\n")
    (base / ".hidden").mkdir()
    (base / ".last_prune").write_text("1234")
    (base / "legacy-old").mkdir()
    (base / "legacy-old" / "kept").write_text("x")


@pytest.mark.parametrize("target", TARGETS)
def test_archives_every_eligible_child(tmp_path, target):
    before = RELEASES[RELEASES.index(target) - 1]
    enable(tmp_path)
    legacy_layout(tmp_path)
    original = tree(tmp_path / "checkpoints")
    result, skipped = apply(tmp_path, before, target)
    if target not in GATED:
        # Through 0.21.5 a Desktop-created agent reads only HERMES_TUI_CHECKPOINTS (never set by the
        # Desktop; v2026.9.24:tui_gateway/server.py:2471): nothing is converted.
        assert skipped == [True] and tree(tmp_path / "checkpoints") == original
        return
    assert skipped == [False] and not result.owed
    base = tmp_path / "checkpoints"
    assert sorted(p.name for p in base.iterdir()) == [".last_prune", STAMP, "legacy-old"]
    archive = base / STAMP
    assert sorted(p.name for p in archive.iterdir()) == [".hidden", "foo", "stray"]
    for rel, (mode, ino, data) in original.items():
        first, _, _rest = rel.partition("/")
        if first in ("foo", "stray", ".hidden"):
            moved = archive / rel
            assert (moved.lstat().st_mode, moved.lstat().st_ino) == (mode, ino)  # renamed, not copied
            assert (moved.read_bytes() if data is not None else None) == data
    if harness.compare_modes():
        assert archive.stat().st_mode & 0o777 == 0o755
    assert not (base / "store").exists()  # no Git initialization offline
    image = tree(tmp_path)
    assert apply(tmp_path, before, target)[1] == [True]
    assert tree(tmp_path) == image


@pytest.mark.parametrize(
    "case", ["store-dir", "store-file", "only-reserved", "no-base", "base-file", "store-link-dangling"]
)
def test_no_archive(tmp_path, case):
    if case == "store-link-dangling":
        require_symlinks(tmp_path)
    enable(tmp_path)
    base = tmp_path / "checkpoints"
    if case == "no-base":
        pass
    elif case == "base-file":
        base.write_text("x")
    else:
        base.mkdir()
        (base / ".last_prune").write_text("1")
        (base / "legacy-1").mkdir()
        if case != "only-reserved":
            (base / "old-repo").mkdir()
        if case == "store-dir":
            (base / "store").mkdir()  # an existing empty store blocks the archive (store.exists())
        elif case == "store-file":
            (base / "store").write_text("")
    if case == "store-link-dangling":
        (base / "store").symlink_to("nowhere")  # exists() is False: the archive runs
    image = tree(tmp_path)
    _, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    if case == "store-link-dangling":
        assert skipped == [False]
        assert sorted(p.name for p in base.iterdir()) == [".last_prune", "legacy-1", STAMP, "store"]
        assert (base / STAMP / "old-repo").is_dir()
    else:
        assert skipped == [True]
        assert tree(tmp_path) == image


def test_archive_name_follows_local_zone(tmp_path):
    enable(tmp_path)
    (tmp_path / "checkpoints" / "x").mkdir(parents=True)
    los_angeles = timezone(timedelta(hours=-8))  # PST in December
    apply(tmp_path, "0.21.5", "0.21.6", fixed=machine(local_zone=los_angeles, umask=0o077))
    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["legacy-20261216-003015"]
    if harness.compare_modes():
        assert (tmp_path / "checkpoints" / "legacy-20261216-003015").stat().st_mode & 0o777 == 0o700


def test_same_second_archive_member_collision_is_held(tmp_path):
    # DP7: only a child whose name the archive already holds is held (shutil.move would nest it).
    enable(tmp_path)
    base = tmp_path / "checkpoints"
    (base / STAMP / "x").mkdir(parents=True)
    (base / "x").mkdir()
    (base / "y").mkdir()
    result, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    assert skipped == [False]
    assert sorted(p.name for p in (base / STAMP).iterdir()) == ["x", "y"]
    assert (base / "x").is_dir() and not any((base / STAMP / "x").iterdir())
    assert [o.message for o in result.owed] == [
        f"H16: checkpoints/x not archived into checkpoints/{STAMP} (the name is taken there or it is on "
        "another filesystem); left in place."
    ]


def test_same_second_archive_without_collision_is_used(tmp_path):
    # DP7: mkdir(exist_ok=True) then each child moves into the existing archive
    # (v1.0.2:agent/checkpoints/manager.py:552-570).
    enable(tmp_path)
    base = tmp_path / "checkpoints"
    (base / STAMP / "unrelated").mkdir(parents=True)
    (base / STAMP / "unrelated" / "HEAD").write_text("u")
    (base / "first").mkdir()
    (base / "first" / "HEAD").write_text("f")
    result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
    assert skipped == [False] and not result.owed
    assert (base / STAMP / "first" / "HEAD").read_text() == "f"
    assert (base / STAMP / "unrelated" / "HEAD").read_text() == "u"
    assert sorted(p.name for p in base.iterdir()) == [STAMP]


def test_profiles_archive_their_own_base(tmp_path):
    enable(tmp_path)
    (tmp_path / "checkpoints" / "root-repo").mkdir(parents=True)
    profile = tmp_path / "profiles" / "work"
    (profile / "checkpoints" / "work-repo").mkdir(parents=True)
    enable(profile)
    _, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    assert skipped == [False, False]
    assert (tmp_path / "checkpoints" / STAMP / "root-repo").is_dir()
    assert (profile / "checkpoints" / STAMP / "work-repo").is_dir()
    assert not (tmp_path / "checkpoints" / STAMP / "work-repo").exists()


def store(home: Path, exclude: bytes | None = None, *, head: bool = True) -> Path:
    enable(home)
    s = home / "checkpoints" / "store"
    (s / "objects").mkdir(parents=True)
    if head:
        (s / "HEAD").write_text("ref: refs/heads/main\n")
    path = s / "info" / "exclude"
    if exclude is not None:
        path.parent.mkdir()
        path.write_bytes(exclude)
        path.chmod(0o640)
    return path


@pytest.mark.parametrize("target", [t for t in TARGETS if RELEASES.index(t) >= RELEASES.index("0.23.0")])
def test_excludes_refreshed_from_0_23_0(tmp_path, target):
    path = store(tmp_path, b"old\n")
    _, skipped = apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target)
    assert skipped == [False]
    assert path.read_bytes() == TEXT.encode()  # the full list, no merge with the old line
    if harness.compare_modes():
        assert path.stat().st_mode & 0o777 == 0o640  # write_text keeps the mode


def test_excludes_not_refreshed_before_0_23_0(tmp_path):
    path = store(tmp_path, b"old\n")
    assert apply(tmp_path, "0.22.6", "0.22.7")[1] == [True]
    assert path.read_bytes() == b"old\n"


@pytest.mark.parametrize(
    "data,changed",
    [
        (b"\xef\xbb\xbf" + TEXT.encode(), False),  # read as utf-8-sig: equal
        (TEXT.replace("\n", "\r\n").encode(), False),  # universal newlines: equal
        (TEXT.encode() + b"extra\n", True),
    ],
)
def test_excludes_comparison(tmp_path, data, changed):
    path = store(tmp_path, data)
    apply(tmp_path, "0.23.0", "0.23.1")
    assert (path.read_bytes() != data) is changed


def test_undecodable_excludes_stop_the_open_with_a_report(tmp_path):
    # DP9: UnicodeDecodeError escapes _write_default_excludes' OSError catch: the open fails, reported.
    path = store(tmp_path, b"\xff\xfe")
    result, skipped = apply(tmp_path, "0.23.0", "0.23.1")
    assert skipped == [False] and path.read_bytes() == b"\xff\xfe"
    assert [o.message for o in result.owed] == [
        "checkpoints-refresh-excludes: checkpoints/store/info/exclude is not UTF-8 text; the checkpoint "
        "store does not open. Left as it is."
    ]


def test_excludes_created_with_info_dir(tmp_path):
    path = store(tmp_path, None)
    apply(tmp_path, "0.22.7", "0.23.0", fixed=machine(umask=0o027, platform=WINDOWS))
    assert path.read_bytes() == TEXT.replace("\n", "\r\n").encode()
    if harness.compare_modes():
        assert path.stat().st_mode & 0o777 == 0o640
        assert path.parent.stat().st_mode & 0o777 == 0o750


@pytest.mark.parametrize("case", ["no-head", "info-file", "read-only", "exclude-dir"])
def test_excludes_left(tmp_path, case):
    path = store(tmp_path, b"old\n" if case in ("read-only",) else None, head=case != "no-head")
    if case == "info-file":
        path.parent.write_text("")
    elif case == "read-only":
        path.chmod(0o444)
    elif case == "exclude-dir":
        path.mkdir(parents=True)
    image = tree(tmp_path)
    assert apply(tmp_path, "0.22.7", "0.23.0")[1] == [True]
    assert tree(tmp_path) == image


def test_base_without_store_only_archives(tmp_path):
    # A store with HEAD blocks the archive, so both slots never act together on one base; a base
    # without a store only archives (the catalogue order, archive before excludes, is kept).
    enable(tmp_path)
    legacy_layout(tmp_path)
    apply(tmp_path, "0.22.7", "0.23.0")
    assert (tmp_path / "checkpoints" / STAMP / "foo").is_dir()
    assert not (tmp_path / "checkpoints" / "store").exists()


@pytest.mark.parametrize("target", ["0.20.1", "0.21.3", "0.21.6", "0.23.0"])
def test_golden_unchanged(tmp_path, target):
    # Every reference home already holds the archived layout (legacy-*, .last_prune): nothing is pending.
    for lineage, before, after in harness.pairs(target, "rich")[:3] + harness.pairs(target, "fresh")[:1]:
        root = harness.stage(lineage, before, tmp_path / lineage)
        assert all(apply(root, before, after)[1])
        harness.assert_rest_untouched(
            root, lineage, before, owned=[harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
        )


def test_golden_with_legacy_child_and_crash(tmp_path):
    lineage, before, after = next(p for p in harness.pairs("0.21.6", "rich") if p.lineage == "0.20.0")
    root = harness.stage(lineage, before, tmp_path)
    config = root / "config.yaml"
    text = config.read_text() if config.exists() else ""
    config.write_text(text + ("" if not text or text.endswith("\n") else "\n") + ENABLED)
    (root / "checkpoints" / "pre-v2").mkdir()
    (root / "checkpoints" / "pre-v2" / "HEAD").write_text("ref\n")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_checkpoint_open import apply,Path,sys; apply(Path(sys.argv[1]),*sys.argv[2:])",
            str(root),
            before,
            after,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "1",
        },
    )
    assert child.returncode == 70, child.stderr
    outcome = recover(discover(root), reporter=Mock(spec=Reporter))
    assert outcome and outcome.outcome == "completed"
    owned = [
        harness.Owned("checkpoints/legacy-*"),
        harness.Owned("checkpoints/legacy-*/**"),
        harness.Owned("checkpoints/pre-v2"),
        harness.Owned("checkpoints/pre-v2/**"),
        harness.Owned("config.yaml"),
        harness.Owned(".upgrade"),
        harness.Owned(".upgrade/**"),
    ]
    harness.assert_rest_untouched(root, lineage, before, owned=owned)
    archives = sorted(p.name for p in (root / "checkpoints").iterdir() if p.name.startswith("legacy-"))
    assert (
        len(archives) == 2
        and (root / "checkpoints" / archives[-1] / "pre-v2" / "HEAD").read_text() == "ref\n"
    )
    assert all(apply(root, before, after)[1])


# --- fix round C1, DP2, DP7, DP9 (review-passes-desktop/REVIEW.md) ---


@pytest.mark.parametrize(
    "config,target,archived",
    [
        (None, "1.0.2", False),  # default: checkpoints.enabled false (v1.0.2 config_defaults.py:486-487)
        ("checkpoints:\n  enabled: false\n", "1.0.2", False),
        (ENABLED, "1.0.2", True),
        ("checkpoints: true\n", "0.21.6", True),  # the legacy bool form (tui_gateway/checkpoints.py:23-25)
        ("checkpoints: [1]\n", "0.21.6", False),  # malformed: {} and the default
        ("checkpoints:\n  enabled: ${UNSET_NAME}\n", "1.0.2", False),  # unresolved: unknown
        (ENABLED, "0.21.5", False),  # the Desktop path reads only HERMES_TUI_CHECKPOINTS here
    ],
)
def test_desktop_start_gate(tmp_path, config, target, archived):
    # Ruling C1: the conversion runs only where the automatic path a Desktop start reaches would run.
    if config is not None:
        enable(tmp_path, config)
    (tmp_path / "checkpoints" / "old").mkdir(parents=True)
    store_path = tmp_path / "profiles" / "p" / "checkpoints" / "store"
    result, skipped = apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target)
    assert (tmp_path / "checkpoints" / "old").exists() is not archived
    assert skipped == [not archived] and not result.owed and not store_path.exists()


def test_denied_archive_mkdir_is_left_without_recovery(tmp_path):
    # DP2: legacy_root.mkdir raising is caught and the migration returns (manager.py:558-563).
    unprivileged()
    enable(tmp_path)
    (tmp_path / "checkpoints" / "first").mkdir(parents=True)
    (tmp_path / "checkpoints").chmod(0o500)
    try:
        image = tree(tmp_path)
        result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
        assert skipped == [True] and not result.owed and tree(tmp_path) == image
    finally:
        (tmp_path / "checkpoints").chmod(0o700)


def test_denied_child_move_is_caught_and_the_rest_moves(tmp_path):
    # DP2: shutil.move raising for one child is caught (manager.py:566-570); a directory moved to
    # another parent needs write access to itself on POSIX (rename(2) updates its '..').
    unprivileged()
    enable(tmp_path)
    base = tmp_path / "checkpoints"
    (base / "locked").mkdir(parents=True)
    (base / "free").mkdir()
    (base / "locked").chmod(0o500)
    try:
        result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
        assert skipped == [False] and not result.owed
        assert (base / STAMP / "free").is_dir() and (base / "locked").is_dir()
        assert apply(tmp_path, "1.0.1", "1.0.2")[1] == [True]
    finally:
        (base / "locked").chmod(0o700)


def test_excludes_written_in_place_under_a_read_only_directory(tmp_path):
    # DP9 = A: write_text rewrites the inode in place (manager.py:651-661), so a read-only info/ does
    # not stop it; the tool writes in place too. Rollback writes the old bytes back into the inode.
    unprivileged()
    path = store(tmp_path, b"old\n")
    path.chmod(0o600)
    inode = path.stat().st_ino
    path.parent.chmod(0o555)
    try:
        result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
        assert skipped == [False] and not result.owed
        assert path.read_bytes() == TEXT.encode() and path.stat().st_ino == inode
        assert path.stat().st_mode & 0o777 == 0o600
        assert apply(tmp_path, "1.0.1", "1.0.2")[1] == [True]
        rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
        assert path.read_bytes() == b"old\n" and path.stat().st_ino == inode
    finally:
        path.parent.chmod(0o700)


def test_hard_linked_excludes_share_the_rewrite_and_the_rollback(tmp_path):
    # DP9 = A: the in-place write changes every name of the inode, as native write_text does.
    path = store(tmp_path, b"old\n")
    other = tmp_path / "checkpoints" / "exclude-copy"
    try:
        os.link(path, other)
    except OSError:
        pytest.skip("hard links are not available here")
    result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
    assert skipped == [False] and not result.owed
    assert path.read_bytes() == other.read_bytes() == TEXT.encode()
    assert path.samefile(other)
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert path.read_bytes() == other.read_bytes() == b"old\n"
    assert path.samefile(other)


def test_excludes_group_writable_but_not_by_owner(tmp_path):
    # DP9: write authority is the process's access, not the owner's mode bit.
    unprivileged()
    path = store(tmp_path, b"old\n")
    path.chmod(0o460)
    if os.access(path, os.W_OK):
        pytest.skip("this account writes through the group bit")
    image = tree(tmp_path)
    assert apply(tmp_path, "1.0.1", "1.0.2")[1] == [True]
    assert tree(tmp_path) == image


def test_dangling_excludes_link_inside_the_home_is_written_through(tmp_path):
    require_symlinks(tmp_path)
    path = store(tmp_path, None)
    path.parent.mkdir()
    path.symlink_to("exclude.real")
    result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
    assert skipped == [False] and not result.owed
    assert path.is_symlink() and (path.parent / "exclude.real").read_bytes() == TEXT.encode()


def test_dangling_excludes_link_out_of_the_home_is_reported(tmp_path):
    require_symlinks(tmp_path)
    home = tmp_path / "install"
    path = store(home, None)
    path.parent.mkdir()
    path.symlink_to(tmp_path / "outside")
    result, skipped = apply(home, "1.0.1", "1.0.2")
    assert skipped == [False] and not (tmp_path / "outside").exists()
    assert [o.message for o in result.owed] == [
        "checkpoints-refresh-excludes: checkpoints/store/info/exclude is a dangling link leading out of "
        "the home; left as it is."
    ]
