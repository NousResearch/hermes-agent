"""desktop-lift: profile-scoped desktop plugin folders move into the app root.

No reference witness (DRIVER.md has no Electron run); expectations follow the tagged
``migrateProfileScopedDesktopPlugins`` (v2026.9.11 and v0.23.4 apps/desktop/electron/desktop-plugins-root.ts).
"""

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
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import desktop_lift, plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.desktop_lift_memory import Work, lift
from hermes_upgrade.passes.machine import Machine

PASS = "desktop-lift"
TARGETS = [t for t in RELEASES if PASS in plan.PLANS.get(t, {})]


def machine(**changes) -> Machine:
    base = replace(Machine.current(), umask=0o022, managed_file=lambda _: None, hermes_env=lambda _: None)
    return replace(base, **changes)


def apply(root: Path, before: str, after: str, *, fixed: Machine | None = None):
    binding = replace(desktop_lift.BINDING, machine=fixed or machine())
    registry = Registry(
        plan.PLANS,
        plan.PASSES,
        {PASS: binding},
        desktop_lift.VARIANTS,
        notice_rows=plan.NOTICES,
        notice_predicates=desktop_lift.NOTICES,
    )
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after), notices=registry.notices(after))],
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


def tree(home: Path) -> dict[str, tuple]:
    out = {}
    for p in sorted(home.rglob("*")):
        rel = p.relative_to(home).as_posix()
        if not rel.startswith(".upgrade"):
            st = p.lstat()
            out[rel] = (st.st_mode, st.st_ino, p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


def plugin(root: Path, profile: str, entry: str, body: str = "export default {}") -> Path:
    path = root / "profiles" / profile / "desktop-plugins" / entry
    path.mkdir(parents=True)
    (path / "plugin.js").write_text(body)
    (root / "profiles" / profile / "config.yaml").write_text("model: x\n")
    return path


@pytest.mark.parametrize("target", TARGETS)
def test_lift_collision_and_loose_files(tmp_path, target):
    before = RELEASES[RELEASES.index(target) - 1]
    a = plugin(tmp_path, "p", "a", "A")
    ino = a.stat().st_ino
    plugin(tmp_path, "p", "b", "profile copy")
    (tmp_path / "profiles" / "p" / "desktop-plugins" / "notes.txt").write_text("loose")
    (tmp_path / "desktop-plugins" / "b").mkdir(parents=True)
    (tmp_path / "desktop-plugins" / "b" / "plugin.js").write_text("root copy")
    plugin(tmp_path, "q", "c")
    (tmp_path / "profiles" / "empty" / "desktop-plugins").mkdir(parents=True)
    result, skipped = apply(tmp_path, before, target)
    assert skipped == [False] and not result.owed
    root = tmp_path / "desktop-plugins"
    assert sorted(p.name for p in root.iterdir()) == ["a", "b", "c"]
    assert (root / "a" / "plugin.js").read_text() == "A" and (root / "a").stat().st_ino == ino
    assert (root / "b" / "plugin.js").read_text() == "root copy"  # the root wins; the profile copy stays
    assert sorted(p.name for p in (tmp_path / "profiles" / "p" / "desktop-plugins").iterdir()) == [
        "b",
        "notes.txt",
    ]
    assert not (tmp_path / "profiles" / "q" / "desktop-plugins").exists()  # emptied: removed
    assert not (tmp_path / "profiles" / "empty" / "desktop-plugins").exists()  # empty from the start: removed
    image = tree(tmp_path)
    assert apply(tmp_path, before, target)[1] == [True]
    assert tree(tmp_path) == image


def test_root_created_with_process_mode(tmp_path):
    plugin(tmp_path, "p", "a")
    apply(tmp_path, "0.21.1", "0.21.2", fixed=machine(umask=0o077))
    if harness.compare_modes():
        assert (tmp_path / "desktop-plugins").stat().st_mode & 0o777 == 0o700


def test_same_id_in_two_profiles_moves_neither_and_reports(tmp_path):
    plugin(tmp_path, "p", "dup", "P")
    plugin(tmp_path, "q", "dup", "Q")
    plugin(tmp_path, "q", "solo")
    result, _ = apply(tmp_path, "0.21.1", "0.21.2")
    assert sorted(p.name for p in (tmp_path / "desktop-plugins").iterdir()) == ["solo"]
    assert (tmp_path / "profiles" / "p" / "desktop-plugins" / "dup" / "plugin.js").read_text() == "P"
    assert (tmp_path / "profiles" / "q" / "desktop-plugins" / "dup" / "plugin.js").read_text() == "Q"
    assert [o for o in result.owed if "D11" in o.message and "'dup'" in o.message]


@pytest.mark.parametrize(
    "case", ["entry-link", "scoped-link", "profile-link", "root-file", "dangling-root-entry"]
)
def test_links_and_blocked_root(tmp_path, case):
    require_symlinks(tmp_path)
    target = tmp_path / "outside"
    (target / "x").mkdir(parents=True)
    if case == "entry-link":
        scoped = tmp_path / "profiles" / "p" / "desktop-plugins"
        scoped.mkdir(parents=True)
        (scoped / "linked").symlink_to(target / "x")  # Dirent.isDirectory() is false for a link
    elif case == "scoped-link":
        (tmp_path / "profiles" / "p").mkdir(parents=True)
        (tmp_path / "profiles" / "p" / "desktop-plugins").symlink_to(target)
    elif case == "profile-link":
        (tmp_path / "profiles").mkdir()
        (target / "desktop-plugins" / "y").mkdir(parents=True)
        (tmp_path / "profiles" / "linked").symlink_to(target)  # not a profile directory for listDirs
    elif case == "root-file":
        plugin(tmp_path, "p", "a")
        (tmp_path / "desktop-plugins").write_text("")  # ensureDir fails; the rename fails
    elif case == "dangling-root-entry":
        plugin(tmp_path, "p", "a")
        (tmp_path / "desktop-plugins").mkdir()
        (tmp_path / "desktop-plugins" / "a").symlink_to("missing")
    created = not (tmp_path / "desktop-plugins").exists(follow_symlinks=False)
    image = tree(tmp_path)
    apply(tmp_path, "0.21.1", "0.21.2")
    after = tree(tmp_path)
    if created:  # the start's ensureDir makes the empty app root; nothing else is touched
        assert (tmp_path / "desktop-plugins").is_dir()
        after.pop("desktop-plugins", None)
        if case != "scoped-link":
            assert not any((tmp_path / "desktop-plugins").iterdir())
    if case == "scoped-link":
        # Entries listed through the link move (rename through the link); the link itself is not rmdir'ed.
        assert (tmp_path / "desktop-plugins" / "x").is_dir() and not (target / "x").exists()
        assert (tmp_path / "profiles" / "p" / "desktop-plugins").is_symlink()
    else:
        assert after == image


def test_held_profile_is_left(tmp_path):
    # ctx.held comes from the engine's home holds; the plan never touches a held profile.
    plugin(tmp_path, "p", "a")
    view = View(discover(tmp_path).homes[0], tmp_path / ".upgrade")
    assert lift(Work(view, frozenset({"profile:p"}))).moves == []
    assert lift(Work(view, frozenset())).moves == [("profiles/p/desktop-plugins/a", "desktop-plugins/a")]


@pytest.mark.parametrize(
    "marker,moved",
    [
        (None, True),
        ("p.json", False),
        ("P.json", True),  # the marker set is case-sensitive; the profile id is lowercased
        ("other.json", True),
        ("file-in-place", False),  # a file where the folder belongs marks every profile
    ],
)
def test_run_elsewhere_marker_from_0_23_4(tmp_path, marker, moved):
    plugin(tmp_path, "p", "a")
    if marker == "file-in-place":
        (tmp_path / "profiles_run_elsewhere").write_text("")
    elif marker is not None:
        (tmp_path / "profiles_run_elsewhere").mkdir()
        (tmp_path / "profiles_run_elsewhere" / marker).write_text("{}")
    apply(tmp_path, "0.23.3", "0.23.4")
    assert (tmp_path / "desktop-plugins" / "a").is_dir() is moved
    # Before 0.23.4 the marker is not consulted.
    if not moved:
        apply(tmp_path, "0.23.2", "0.23.3")
        assert (tmp_path / "desktop-plugins" / "a").is_dir()


def test_marked_profile_left_while_another_moves(tmp_path):
    plugin(tmp_path, "p", "a")
    plugin(tmp_path, "q", "b")
    (tmp_path / "profiles_run_elsewhere").mkdir()
    (tmp_path / "profiles_run_elsewhere" / "p.json").write_text('{"plugin": "sandbox"}')
    apply(tmp_path, "0.23.3", "0.23.4")
    assert sorted(p.name for p in (tmp_path / "desktop-plugins").iterdir()) == ["b"]
    assert (tmp_path / "profiles" / "p" / "desktop-plugins" / "a").is_dir()


def test_profile_name_outside_the_id_grammar_is_never_marked(tmp_path):
    plugin(tmp_path, "My Profile", "a")
    (tmp_path / "profiles_run_elsewhere").write_text("")  # would mark every valid id
    apply(tmp_path, "0.23.3", "0.23.4")
    assert (tmp_path / "desktop-plugins" / "a").is_dir()


def test_notices_never_apply(tmp_path):
    plugin(tmp_path, "p", "a")
    result, _ = apply(tmp_path, "0.23.3", "0.23.4")
    assert not [o for o in result.owed if "Desktop" in o.message]


def test_later_targets_and_levels_skip(tmp_path):
    plugin(tmp_path, "p", "a")
    apply(tmp_path, "0.21.1", "0.21.2")
    image = tree(tmp_path)
    for after in TARGETS[1:]:
        assert apply(tmp_path, RELEASES[RELEASES.index(after) - 1], after)[1] == [True]
    assert tree(tmp_path) == image


@pytest.mark.parametrize("target", ["0.21.2", "0.23.4"])
def test_golden_unchanged(tmp_path, target):
    # No Electron witness: the only change is the start's empty app root where it was missing.
    for lineage, before, after in harness.pairs(target, "rich")[:3] + harness.pairs(target, "fresh")[:1]:
        root = harness.stage(lineage, before, tmp_path / lineage)
        had_root = (root / "desktop-plugins").exists()
        assert apply(root, before, after)[1] == [had_root]
        assert (root / "desktop-plugins").is_dir()
        if not had_root:
            assert not any((root / "desktop-plugins").iterdir())
        harness.assert_rest_untouched(
            root,
            lineage,
            before,
            owned=[harness.Owned("desktop-plugins"), harness.Owned(".upgrade"), harness.Owned(".upgrade/**")],
        )
        assert all(apply(root, before, after)[1])


def test_golden_stage_with_plugin_and_crash(tmp_path):
    lineage, before, after = next(p for p in harness.pairs("0.21.2", "rich") if p.lineage == "0.20.0")
    root = harness.stage(lineage, before, tmp_path)
    scoped = root / "profiles" / "fixture" / "desktop-plugins" / "theme"
    scoped.mkdir(parents=True)
    (scoped / "plugin.js").write_text("theme")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_desktop_lift import apply,Path,sys; apply(Path(sys.argv[1]),*sys.argv[2:])",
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
    assert (root / "desktop-plugins" / "theme" / "plugin.js").read_text() == "theme"
    assert not (root / "profiles" / "fixture" / "desktop-plugins").exists()
    harness.assert_rest_untouched(
        root,
        lineage,
        before,
        owned=[
            harness.Owned("desktop-plugins"),
            harness.Owned("desktop-plugins/**"),
            harness.Owned(".upgrade"),
            harness.Owned(".upgrade/**"),
        ],
    )
    assert all(apply(root, before, after)[1])


# --- fix round DP1, DP2, DP5, DP6, DP8 (review-passes-desktop/REVIEW.md) ---


def test_fresh_start_creates_the_app_root(tmp_path):
    # DP6: v2026.9.11 fs-ipc.ts:102-105 ensureDir runs at every Desktop start, also with nothing to lift.
    (tmp_path / "config.yaml").write_text("model: x\n")
    result, skipped = apply(tmp_path, "0.21.1", "0.21.2", fixed=machine(umask=0o027))
    assert skipped == [False] and not result.owed
    root = tmp_path / "desktop-plugins"
    assert root.is_dir() and not any(root.iterdir())
    if harness.compare_modes():
        assert root.stat().st_mode & 0o777 == 0o750  # fs.mkdir(recursive): 0o777 & ~umask
    image = tree(tmp_path)
    assert apply(tmp_path, "0.21.1", "0.21.2")[1] == [True]
    assert tree(tmp_path) == image


@pytest.mark.parametrize("hidden", [".hermes-upgrade-notes", ".upgrade"])
def test_profile_root_with_any_child_is_not_removed(tmp_path, hidden):
    # DP1: the release counts every entry (readdir) and uses rmdir; names the overlay hides count too.
    scoped = tmp_path / "profiles" / "p" / "desktop-plugins"
    scoped.mkdir(parents=True)
    (scoped / hidden).write_text("user text")
    plugin(tmp_path, "p", "a")
    result, skipped = apply(tmp_path, "0.23.3", "0.23.4")
    assert skipped == [False] and not result.owed
    assert (tmp_path / "desktop-plugins" / "a").is_dir()
    assert (scoped / hidden).read_text() == "user text"
    image = tree(tmp_path)
    assert apply(tmp_path, "0.23.3", "0.23.4")[1] == [True]
    assert tree(tmp_path) == image


def test_denied_rename_is_left_like_the_release(tmp_path):
    # DP2: a rename the release would fail (EACCES) is caught there; nothing is journaled for it.
    unprivileged()
    plugin(tmp_path, "good", "good")
    plugin(tmp_path, "locked", "locked")
    locked = tmp_path / "profiles" / "locked" / "desktop-plugins"
    locked.chmod(0o500)
    try:
        result, skipped = apply(tmp_path, "0.23.3", "0.23.4")
        assert skipped == [False] and not result.owed
        assert (tmp_path / "desktop-plugins" / "good").is_dir()
        assert not (tmp_path / "profiles" / "good" / "desktop-plugins").exists()
        assert (locked / "locked" / "plugin.js").is_file()
        assert apply(tmp_path, "0.23.3", "0.23.4")[1] == [True]
    finally:
        locked.chmod(0o700)


def test_marker_folder_link_loop_marks_every_profile(tmp_path):
    # DP5: readdirSync ELOOP is "any other error": every profile is marked (profile-runs-elsewhere.ts:26-39).
    require_symlinks(tmp_path)
    (tmp_path / "desktop-plugins").mkdir()
    plugin(tmp_path, "p", "a")
    (tmp_path / "profiles_run_elsewhere").symlink_to("profiles_run_elsewhere", target_is_directory=True)
    image = tree(tmp_path)
    result, skipped = apply(tmp_path, "0.23.3", "0.23.4")
    assert skipped == [True] and not result.owed
    assert tree(tmp_path) == image


@pytest.mark.parametrize("target,moved", [("0.23.3", True), ("0.23.4", False), ("1.0.2", False)])
def test_declared_launched_profile_is_left_from_0_23_4(tmp_path, target, moved):
    # DP5: homeIsSandboxed = isLaunched || isMarked (launched-profile-host.ts:213-215); isLaunched is
    # the Desktop's own configuration outside the home, a declared Machine fact (stock: none).
    plugin(tmp_path, "p", "a")
    plugin(tmp_path, "q", "b")
    fixed = machine(external_client_state=("desktop-launched.p",))
    apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target, fixed=fixed)
    assert (tmp_path / "desktop-plugins" / "a").is_dir() is moved
    assert (tmp_path / "desktop-plugins" / "b").is_dir()


def test_conflict_is_reported_without_other_work(tmp_path):
    # DP8: the D11 report has its own route; nothing is written and no completion marker is made.
    (tmp_path / "desktop-plugins").mkdir()
    plugin(tmp_path, "one", "addon", "1")
    plugin(tmp_path, "two", "addon", "2")
    image = tree(tmp_path)
    for _ in range(2):
        result, skipped = apply(tmp_path, "1.0.1", "1.0.2")
        assert skipped == [False]
        assert [o.message for o in result.owed] == [
            "D11: desktop plugin folder 'addon' is in several profiles; none was moved."
        ]
        assert tree(tmp_path) == image


# --- second fix round DP5 (review-desktop-fix/REVIEW.md) ---


@pytest.mark.parametrize("shape", ["scoped-root", "entry", "profile"])
def test_alias_into_a_launched_profile_is_left(tmp_path, shape):
    # DP5: the physically resolved source decides, not the profile name: an admitted profile's alias
    # leading into the declared-launched b's root moves nothing out of b (the launched profile's whole
    # root stays, home-layout.md#desktop-lift-profile-plugins). Ordinary profiles still lift.
    require_symlinks(tmp_path)
    plugin(tmp_path, "b", "widget")
    plugin(tmp_path, "c", "other")
    a = tmp_path / "profiles" / "a"
    target = Path("..") / "b" / "desktop-plugins"
    if shape == "scoped-root":
        a.mkdir(parents=True)
        (a / "desktop-plugins").symlink_to(target, target_is_directory=True)
    elif shape == "entry":
        (a / "desktop-plugins").mkdir(parents=True)
        widget = Path("..") / target / "widget"
        (a / "desktop-plugins" / "widget").symlink_to(widget, target_is_directory=True)
    else:
        a.symlink_to("b", target_is_directory=True)
    fixed = machine(external_client_state=("desktop-launched.b",))
    result, skipped = apply(tmp_path, "0.23.3", "0.23.4", fixed=fixed)
    assert skipped == [False] and not result.owed
    assert (tmp_path / "profiles" / "b" / "desktop-plugins" / "widget").is_dir()
    assert not (tmp_path / "desktop-plugins" / "widget").exists(follow_symlinks=False)
    assert (tmp_path / "desktop-plugins" / "other").is_dir()


def test_ordinary_alias_between_admitted_profiles_still_lifts(tmp_path):
    # A link into a profile that is lifted itself keeps the release's behaviour.
    require_symlinks(tmp_path)
    shelf = tmp_path / "profiles" / "c" / "shelf" / "widget"
    shelf.mkdir(parents=True)
    (tmp_path / "profiles" / "c" / "config.yaml").write_text("model: x\n")
    a = tmp_path / "profiles" / "a"
    a.mkdir(parents=True)
    (a / "desktop-plugins").symlink_to(Path("..") / "c" / "shelf", target_is_directory=True)
    for fixed in (None, machine(external_client_state=("desktop-launched.b",))):
        if fixed is not None:
            (tmp_path / "desktop-plugins" / "widget").rename(shelf)
        _, skipped = apply(tmp_path, "0.23.3", "0.23.4", fixed=fixed)
        assert skipped == [False]
        assert (tmp_path / "desktop-plugins" / "widget").is_dir()
        assert (a / "desktop-plugins").is_symlink()


def test_app_root_alias_into_a_launched_profile_receives_nothing(tmp_path):
    # DP5, destination side: desktop-plugins -> profiles/b/desktop-plugins with b launched.
    require_symlinks(tmp_path)
    plugin(tmp_path, "b", "widget")
    plugin(tmp_path, "c", "other")
    (tmp_path / "desktop-plugins").symlink_to(
        Path("profiles") / "b" / "desktop-plugins", target_is_directory=True
    )
    image = tree(tmp_path)
    apply(tmp_path, "0.23.3", "0.23.4", fixed=machine(external_client_state=("desktop-launched.b",)))
    assert tree(tmp_path) == image
    assert (tmp_path / "profiles" / "c" / "desktop-plugins" / "other").is_dir()


# --- third fix round DP5 (review-desktop-fix2/REVIEW.md): overlap in both directions ---


@pytest.mark.parametrize("depth", ["child", "grandchild"])
def test_directory_containing_a_launched_profile_root_is_left(tmp_path, depth):
    # DP5: the launched b's root physically lies INSIDE an admitted profile's plugin entry
    # (profiles/b -> a/desktop-plugins/stash[/deep]/b). Renaming stash would carry b's whole root
    # along, so stash stays; an unrelated entry of the same profile still lifts (home-layout.md:343).
    require_symlinks(tmp_path)
    plugin(tmp_path, "a", "other")
    stash = tmp_path / "profiles" / "a" / "desktop-plugins" / "stash"
    real_b = stash / "b" if depth == "child" else stash / "deep" / "b"
    real_b.mkdir(parents=True)
    (real_b / "config.yaml").write_text("model: b\n")
    (real_b / "state.db").write_bytes(b"launched data")
    (tmp_path / "profiles" / "b").symlink_to(
        Path("a") / "desktop-plugins" / real_b.relative_to(tmp_path / "profiles" / "a" / "desktop-plugins"),
        target_is_directory=True,
    )
    ino = real_b.stat().st_ino
    fixed = machine(external_client_state=("desktop-launched.b",))
    result, skipped = apply(tmp_path, "0.23.3", "0.23.4", fixed=fixed)
    assert skipped == [False] and not result.owed
    assert real_b.stat().st_ino == ino and (real_b / "state.db").read_bytes() == b"launched data"
    assert (tmp_path / "profiles" / "b").resolve() == real_b.resolve()
    assert not (tmp_path / "desktop-plugins" / "stash").exists(follow_symlinks=False)
    assert (tmp_path / "desktop-plugins" / "other").is_dir()
    assert stash.is_dir()  # the scoped root keeps stash, so it is not removed either


def test_directory_containing_an_admitted_profile_root_still_lifts(tmp_path):
    # Control: the same shape without a launched profile keeps the release's behaviour (the entry
    # moves; the release decides by name only).
    require_symlinks(tmp_path)
    stash = tmp_path / "profiles" / "a" / "desktop-plugins" / "stash"
    (stash / "b").mkdir(parents=True)
    (tmp_path / "profiles" / "a" / "config.yaml").write_text("model: x\n")
    (tmp_path / "profiles" / "b").symlink_to(Path("a") / "desktop-plugins" / "stash" / "b",
                                            target_is_directory=True)
    fixed = machine(external_client_state=("desktop-launched.c",))
    _, skipped = apply(tmp_path, "0.23.3", "0.23.4", fixed=fixed)
    assert skipped == [False]
    assert (tmp_path / "desktop-plugins" / "stash" / "b").is_dir()
