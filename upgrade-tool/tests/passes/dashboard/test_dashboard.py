"""Achievements relocation: three passes, one algorithm per file (home-layout.md#achievements-relocate-state).

Expected results are derived from the tagged ``_data_file`` (v2026.8.18 and v0.21.6
plugins/hermes-achievements/dashboard/plugin_api.py), never from the code under test.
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
from hermes_upgrade.engine import winacl
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import dashboard_scan_checkpoint as checkpoint
from hermes_upgrade.passes import dashboard_scan_snapshot as snapshot
from hermes_upgrade.passes import dashboard_state as state
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

MODULES = {
    "dashboard-scan-snapshot": snapshot,
    "dashboard-scan-checkpoint": checkpoint,
    "dashboard-state": state,
}
FILES = {
    "dashboard-scan-snapshot": "scan_snapshot.json",
    "dashboard-scan-checkpoint": "scan_checkpoint.json",
    "dashboard-state": "state.json",
}
LEGACY = "plugins/hermes-achievements"
DEST = "plugin-data/hermes-achievements"
TARGETS = [t for t in RELEASES if "dashboard-state" in plan.PLANS.get(t, {})]


def machine(**changes) -> Machine:
    base = replace(
        Machine.current(),
        now=lambda: datetime(2026, 12, 16, 8, 0, tzinfo=UTC),
        local_zone=timezone(timedelta(hours=1)),  # no clock is read here; no zone database needed
        umask=0o022,
        managed_file=lambda _: None,
        hermes_env=lambda _: None,
        platform=POSIX,
    )
    return replace(base, **changes)


def apply(root: Path, before: str, after: str, passes=tuple(MODULES), *, fixed: Machine | None = None):
    fixed = fixed or machine()
    bindings = {p: replace(MODULES[p].BINDING, machine=fixed) for p in passes}
    variants = [v for p in passes for v in MODULES[p].VARIANTS]
    registry = Registry(plan.PLANS, plan.PASSES, bindings, variants)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after))],
        reporter=reporter,
        evidence=detect(installation),
    )
    return result, [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def legacy(home: Path, name: str, data: bytes, mode: int = 0o600) -> Path:
    path = home / LEGACY / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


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
        if rel.startswith(".upgrade"):
            continue
        st = p.lstat()
        out[rel] = (st.st_mode, p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


@pytest.mark.parametrize("target", TARGETS)
def test_copy_text_per_release(tmp_path, target):
    before = RELEASES[RELEASES.index(target) - 1]
    # BOM + CRLF + a lone CR; invalid JSON is still copied (the release copies text, not JSON).
    raw = b'\xef\xbb\xbf{ "extra":null }\r\nsecond\rthird'
    for name in FILES.values():
        legacy(tmp_path, name, raw)
    result, skipped = apply(tmp_path, before, target)
    assert skipped == [False, False, False]
    sig = RELEASES.index(target) >= RELEASES.index("0.21.6")
    expected = (b"" if sig else b"\xef\xbb\xbf") + b'{ "extra":null }\nsecond\nthird'
    for name in FILES.values():
        assert (tmp_path / DEST / name).read_bytes() == expected
        assert (tmp_path / LEGACY / name).read_bytes() == raw  # the old file stays
        if harness.compare_modes():
            assert (tmp_path / DEST / name).stat().st_mode & 0o777 == 0o644
    if harness.compare_modes():
        assert (tmp_path / DEST).stat().st_mode & 0o777 == 0o755
        assert (tmp_path / "plugin-data").stat().st_mode & 0o777 == 0o755
    assert not result.owed
    image = tree(tmp_path)
    assert apply(tmp_path, before, target)[1] == [True, True, True]
    assert tree(tmp_path) == image


def test_each_file_independent_and_destination_wins(tmp_path):
    legacy(tmp_path, "state.json", b'{"unlocks": {"a": 1}}')
    legacy(tmp_path, "scan_snapshot.json", b'{"old": true}')
    (tmp_path / DEST).mkdir(parents=True)
    (tmp_path / DEST / "scan_snapshot.json").write_bytes(b"not json at all")  # present: wins, even malformed
    _, skipped = apply(tmp_path, "0.21.5", "0.21.6")
    assert skipped == [True, True, False]  # snapshot present, checkpoint absent, state copied
    assert (tmp_path / DEST / "scan_snapshot.json").read_bytes() == b"not json at all"
    assert not (tmp_path / DEST / "scan_checkpoint.json").exists()
    assert (tmp_path / DEST / "state.json").read_bytes() == b'{"unlocks": {"a": 1}}'


def test_windows_newlines_and_umask(tmp_path):
    legacy(tmp_path, "state.json", b"a\nb\n")
    apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",), fixed=machine(platform=WINDOWS, umask=0o077))
    assert (tmp_path / DEST / "state.json").read_bytes() == b"a\r\nb\r\n"
    if harness.compare_modes():
        assert (tmp_path / DEST / "state.json").stat().st_mode & 0o777 == 0o600
        assert (tmp_path / DEST).stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(
    "case",
    ["undecodable", "directory", "dangling-legacy", "absent", "dest-dir"],
)
def test_release_writes_nothing(tmp_path, case):
    if case == "undecodable":
        legacy(tmp_path, "state.json", b'{"x": "\xff"}')
    elif case == "directory":
        (tmp_path / LEGACY / "state.json").mkdir(parents=True)
    elif case == "dangling-legacy":
        require_symlinks(tmp_path)
        (tmp_path / LEGACY).mkdir(parents=True)
        (tmp_path / LEGACY / "state.json").symlink_to("missing.json")
    elif case == "dest-dir":
        legacy(tmp_path, "state.json", b"{}")
        (tmp_path / DEST / "state.json").mkdir(parents=True)
    image = tree(tmp_path)
    result, skipped = apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert skipped == [True]
    assert tree(tmp_path) == image
    assert not result.owed


def test_undecodable_only_before_bom_reader(tmp_path):
    # A BOM-prefixed file is valid for both readers; bytes invalid in UTF-8 are invalid for both.
    legacy(tmp_path, "state.json", b"\xef\xbb\xbf{}")
    apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert (tmp_path / DEST / "state.json").read_bytes() == b"\xef\xbb\xbf{}"


@pytest.mark.parametrize("case", ["parent-file", "data-file"])
def test_data_dir_failure_stops_with_a_report(tmp_path, case):
    # _data_dir's mkdir raises outside the copy's try (plugin_api.py:149-160): the request fails.
    legacy(tmp_path, "state.json", b"{}")
    if case == "parent-file":
        (tmp_path / "plugin-data").write_bytes(b"")
    else:
        (tmp_path / "plugin-data").mkdir()
        (tmp_path / DEST).write_bytes(b"")
    image = tree(tmp_path)
    result, skipped = apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert skipped == [False]
    assert tree(tmp_path) == image
    assert [o.message for o in result.owed if o.message.startswith("H17: ")]


@pytest.mark.parametrize("target", ["0.20.4", "1.0.2"])
def test_dangling_destination_link_inside_the_home_is_written_through(tmp_path, target):
    # Owner ruling C3 = A: write through it, as the tagged write_text does, when it stays in the home.
    require_symlinks(tmp_path)
    legacy(tmp_path, "state.json", b"{}\n")
    (tmp_path / DEST).mkdir(parents=True)
    (tmp_path / DEST / "state.json").symlink_to("elsewhere.json")
    result, skipped = apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target, ("dashboard-state",))
    assert skipped == [False] and not result.owed
    assert (tmp_path / DEST / "state.json").is_symlink()
    assert (tmp_path / DEST / "elsewhere.json").read_bytes() == b"{}\n"
    if harness.compare_modes():
        assert (tmp_path / DEST / "elsewhere.json").stat().st_mode & 0o777 == 0o644
    image = tree(tmp_path)
    assert apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target, ("dashboard-state",))[1] == [True]
    assert tree(tmp_path) == image


def test_dangling_link_without_its_target_directory_is_the_release_own_failure(tmp_path):
    require_symlinks(tmp_path)
    legacy(tmp_path, "state.json", b"{}")
    (tmp_path / DEST).mkdir(parents=True)
    (tmp_path / DEST / "state.json").symlink_to(Path("missing-dir") / "elsewhere.json")
    image = tree(tmp_path)
    result, skipped = apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert skipped == [True] and not result.owed  # write_text raises FileNotFoundError, caught
    assert tree(tmp_path) == image


def test_dangling_link_leading_out_of_the_home_is_left_and_reported_once(tmp_path):
    # Owner ruling C3 = A: outside the home, untouched and one report.
    require_symlinks(tmp_path)
    home = tmp_path / "install"
    legacy(home, "state.json", b"{}")
    (home / DEST).mkdir(parents=True)
    (home / DEST / "state.json").symlink_to(tmp_path / "outside.json")
    image = tree(home)
    result, skipped = apply(home, "0.20.3", "0.20.4", ("dashboard-state",))
    assert skipped == [False]
    assert tree(home) == image and not (tmp_path / "outside.json").exists()
    assert [o.message for o in result.owed] == [
        f"H17: {DEST}/state.json is a dangling link leading out of the home; left as it is."
    ]


@pytest.mark.parametrize(
    "config,copied",
    [
        (b"plugins:\n  disabled: [hermes-achievements]\n", False),
        (b"plugins:\n  disabled: [other]\n", True),
        (b"plugins:\n  disabled: [hermes-achievements, {a: 1}]\n", True),  # set() raises: nothing disabled
        (b"plugins:\n  disabled: hermes-achievements\n", True),  # not a list: nothing disabled
        (b"plugins:\n  disabled: ['${UNSET_NAME}']\n", False),  # unresolved: unknown
        (b"- not\n- a mapping\n", False),  # unreadable configuration: unknown
    ],
)
def test_bundled_router_gate(tmp_path, config, copied):
    legacy(tmp_path, "state.json", b"{}")
    (tmp_path / "config.yaml").write_bytes(config)
    apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert (tmp_path / DEST / "state.json").exists() is copied


@pytest.mark.parametrize("where", ["home", "root"])
def test_user_plugin_with_the_name_shadows_the_bundled_router(tmp_path, where):
    profile = tmp_path / "profiles" / "p"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("model: x\n")
    legacy(profile, "state.json", b"{}")
    owner = profile if where == "home" else tmp_path
    manifest = owner / "plugins" / "custom" / "dashboard" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"name": "hermes-achievements"}')
    apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert not (profile / DEST / "state.json").exists()
    manifest.write_text("{broken")  # skipped by discovery: the bundled router mounts
    apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    assert (profile / DEST / "state.json").exists()


@pytest.mark.parametrize(
    "target,copied", [("0.21.6", False), ("0.23.3", False), ("0.23.4", True), ("1.0.2", True)]
)
def test_another_plugin_claiming_the_name(tmp_path, target, copied):
    # DP4: through 0.23.3 the first manifest with the name wins (web_server_dashboard.py:642-661); from
    # 0.23.4 the claim of a different directory is refused, the bundled plugin answers to the name
    # (_dashboard_name_taken, v0.23.4 same file :720-748,776-792), and the bundled router mounts.
    legacy(tmp_path, "state.json", b"{}")
    manifest = tmp_path / "plugins" / "other" / "dashboard" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"name": "hermes-achievements"}')
    (tmp_path / "plugins" / "other" / "plugin.yaml").write_text("name: hermes-achievements\n")
    apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target, ("dashboard-state",))
    assert (tmp_path / DEST / "state.json").exists() is copied


@pytest.mark.parametrize("target", ["0.21.6", "0.23.4", "1.0.2"])
def test_user_copy_of_the_plugin_itself_keeps_the_name(tmp_path, target):
    # DP4: a user directory of the very name owns it at every target (the old install tree with its
    # dashboard): it is registered first and the bundled router is not mounted; user code decides.
    legacy(tmp_path, "state.json", b"{}")
    manifest = tmp_path / LEGACY / "dashboard" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")  # no name: the directory name
    apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target, ("dashboard-state",))
    assert not (tmp_path / DEST / "state.json").exists()


def test_data_dir_that_cannot_be_made_stops_without_recovery(tmp_path):
    # DP2: mkdir under a read-only plugin-data/ raises out of _data_dir; nothing is journaled for it.
    unprivileged()
    legacy(tmp_path, "state.json", b"{}")
    (tmp_path / "plugin-data").mkdir(mode=0o500)
    try:
        image = tree(tmp_path)
        result, skipped = apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",))
        assert skipped == [False] and tree(tmp_path) == image
        assert [o.message for o in result.owed] == [
            "H17: plugin-data/hermes-achievements cannot be created; the dashboard cannot create "
            "plugin-data/hermes-achievements."
        ]
    finally:
        (tmp_path / "plugin-data").chmod(0o700)


def test_copy_that_cannot_be_written_is_the_release_own_catch(tmp_path):
    # DP2: write_text into a read-only destination directory raises inside the copy's try: caught.
    unprivileged()
    legacy(tmp_path, "state.json", b"{}")
    (tmp_path / DEST).mkdir(parents=True)
    (tmp_path / DEST).chmod(0o500)
    try:
        image = tree(tmp_path)
        result, skipped = apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",))
        assert skipped == [True] and not result.owed and tree(tmp_path) == image
    finally:
        (tmp_path / DEST).chmod(0o700)


SID = "S-1-5-21-1-2-3-1001"
INHERITED = "D:AI(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)"


class FakeAcl(winacl.Backend):
    """An in-memory DACL store (the real backend is exercised in the Windows VM)."""

    def __init__(self) -> None:
        self.dacls: dict[str, str] = {}
        self.writes: list[str] = []

    def read(self, path: str) -> str:
        return self.dacls.get(path, INHERITED)

    def write(self, path: str, sddl: str) -> None:
        self.dacls[path] = sddl
        self.writes.append(path)


@pytest.fixture
def fake_acl():
    backend = FakeAcl()
    winacl.use(backend)
    yield backend
    winacl.use(None)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("target,granted", [("0.23.3", False), ("0.23.4", True), ("1.0.2", True)])
def test_elevated_windows_start_grants_the_user(tmp_path, fake_acl, existing, target, granted):
    # C3 (ACL parity): from 0.23.4 _data_dir is make_user_dir: an elevated start grants the user an
    # inheriting full-control ACE on each directory it creates, or repairs the existing destination
    # directory with its entries (v0.23.4 hermes_dir_acl.py:422-477).
    legacy(tmp_path, "state.json", b"{}")
    if existing:
        (tmp_path / DEST).mkdir(parents=True)
        (tmp_path / DEST / "note.txt").write_text("x")
    fixed = machine(family="win32", windows_elevated=True, user_id=SID)
    apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target, ("dashboard-state",), fixed=fixed)
    assert (tmp_path / DEST / "state.json").exists()
    # The repair's subtree walk runs after the commit's renames, so it also covers the copied file, which
    # the release creates inside the repaired directory and so inherits the same ACE.
    repaired = [tmp_path / DEST, tmp_path / DEST / "note.txt", tmp_path / DEST / "state.json"]
    want = repaired if existing else [tmp_path / "plugin-data"]
    assert sorted(fake_acl.writes) == (sorted(map(str, want)) if granted else [])
    for path in fake_acl.writes:
        assert winacl.covers(fake_acl.dacls[path], SID, Path(path).is_dir())


def test_no_grant_when_not_elevated_or_not_relocating(tmp_path, fake_acl):
    legacy(tmp_path, "state.json", b"{}")
    apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",), fixed=machine(family="win32", user_id=SID))
    assert fake_acl.writes == []
    other = tmp_path / "other"
    (other / DEST).mkdir(parents=True)  # a request would repair it; no relocation, no write here
    elevated = machine(family="win32", windows_elevated=True, user_id=SID)
    assert apply(other, "1.0.1", "1.0.2", ("dashboard-state",), fixed=elevated)[1] == [True]
    assert fake_acl.writes == []


def test_later_levels_and_targets_skip(tmp_path):
    legacy(tmp_path, "state.json", b"{}")
    apply(tmp_path, "0.20.3", "0.20.4", ("dashboard-state",))
    image = tree(tmp_path)
    for after in TARGETS[1:]:
        before = RELEASES[RELEASES.index(after) - 1]
        assert apply(tmp_path, before, after, ("dashboard-state",))[1] == [True]
    assert tree(tmp_path) == image


def owned_paths() -> list:
    return [
        harness.Owned("plugin-data"),
        harness.Owned("plugin-data/hermes-achievements"),
        *(harness.Owned(f"{DEST}/{name}") for name in FILES.values()),
    ]


def compare(root: Path, lineage: str, before: str, after: str) -> None:
    owned = owned_paths()
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(
        root, lineage, before, owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )


def test_crash_after_commit_intent_recovers(tmp_path):
    lineage, before, after = harness.pass_pairs("dashboard-state", "0.20.4")[0]
    root = harness.stage(lineage, before, tmp_path)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_dashboard import apply,Path,sys; apply(Path(sys.argv[1]),*sys.argv[2:])",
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
    compare(root, lineage, before, after)
    assert all(apply(root, before, after)[1])


@pytest.mark.parametrize(
    "lineage,before,after", [p for t in TARGETS for p in harness.pass_pairs("dashboard-state", t)]
)
def test_golden(tmp_path, lineage, before, after):
    root = harness.stage(lineage, before, tmp_path)
    result, _ = apply(root, before, after)
    assert not result.owed
    compare(root, lineage, before, after)
    assert all(apply(root, before, after)[1])


@pytest.mark.parametrize("passid", list(MODULES))
def test_golden_alone(tmp_path, passid):
    # Each pass by itself owns its file (and the shared parents) and nothing else.
    lineage, before, after = harness.pass_pairs(passid, "0.20.4")[0]
    root = harness.stage(lineage, before, tmp_path)
    apply(root, before, after, (passid,))
    mine = [
        harness.Owned("plugin-data"),
        harness.Owned("plugin-data/hermes-achievements"),
        harness.Owned(f"{DEST}/{FILES[passid]}"),
    ]
    harness.assert_owned_matches(root, lineage, after, owned=mine)
    harness.assert_rest_untouched(
        root, lineage, before, owned=[*mine, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )
    for other, name in FILES.items():
        if other != passid:
            assert not any(root.rglob(f"plugin-data/hermes-achievements/{name}"))


# --- second fix round DP4, C3 (review-desktop-fix/REVIEW.md) ---


@pytest.mark.parametrize(
    "target,copied", [("0.21.3", False), ("0.21.4", True), ("0.23.4", True), ("1.0.2", True)]
)
def test_unlistable_scan_root_is_skipped_from_0_21_4(tmp_path, target, copied):
    # DP4: a profile launch scans the profile's plugins/ and the default root's; from 0.21.4 an unlistable
    # root is skipped ("Skipping unreadable dashboard plugin root", v1.0.2 web_server_dashboard.py:764-772)
    # and the bundled router still mounts; before, the listing raises out of discovery (unknown, no write).
    unprivileged()
    profile = tmp_path / "profiles" / "p"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("model: x\n")
    for name in FILES.values():
        legacy(profile, name, b"{}")
    (tmp_path / "plugins").mkdir(mode=0o300)
    (tmp_path / "plugins").chmod(0o300)
    try:
        result, _ = apply(tmp_path, RELEASES[RELEASES.index(target) - 1], target)
    finally:
        (tmp_path / "plugins").chmod(0o700)
    assert not result.owed
    for name in FILES.values():
        assert (profile / DEST / name).exists() is copied, name


def test_unsearchable_plugin_entry_is_skipped(tmp_path):
    # DP4: an entry the scan cannot read is caught per entry (v1.0.2 web_server_dashboard.py:774-795).
    unprivileged()
    legacy(tmp_path, "state.json", b"{}")
    locked = tmp_path / "plugins" / "locked"
    (locked / "dashboard").mkdir(parents=True)
    (locked / "dashboard" / "manifest.json").write_text('{"name": "other"}')
    locked.chmod(0o000)
    try:
        apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",))
    finally:
        locked.chmod(0o700)
    assert (tmp_path / DEST / "state.json").exists()


@pytest.mark.parametrize("shape", ["self", "pair"])
def test_unresolvable_destination_link_is_left_and_reported_once(tmp_path, shape):
    # C3 = A: a present destination link that cannot be resolved is decided before any follow: the
    # release's exists() is False and its write_text fails inside the catch; left, one H17.
    require_symlinks(tmp_path)
    legacy(tmp_path, "state.json", b"{}")
    dest = tmp_path / DEST / "state.json"
    dest.parent.mkdir(parents=True)
    if shape == "self":
        dest.symlink_to(dest.name)
    else:
        dest.symlink_to("other.json")
        (dest.parent / "other.json").symlink_to(dest.name)
    image = tree(tmp_path)
    result, skipped = apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",))
    assert skipped == [False]
    assert tree(tmp_path) == image
    assert [o.message for o in result.owed] == [
        f"H17: {DEST}/state.json is a link that cannot be resolved; left as it is."
    ]


def test_unresolvable_destination_link_without_legacy_data_is_no_work(tmp_path):
    require_symlinks(tmp_path)
    dest = tmp_path / DEST / "state.json"
    dest.parent.mkdir(parents=True)
    dest.symlink_to(dest.name)
    result, skipped = apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",))
    assert skipped == [True] and not result.owed


def test_unresolvable_destination_directory_stops_with_a_report(tmp_path):
    # _data_dir's mkdir(parents=True, exist_ok=True) raises on a looping directory link.
    require_symlinks(tmp_path)
    legacy(tmp_path, "state.json", b"{}")
    (tmp_path / "plugin-data").mkdir()
    (tmp_path / DEST).symlink_to("hermes-achievements", target_is_directory=True)
    image = tree(tmp_path)
    result, _ = apply(tmp_path, "1.0.1", "1.0.2", ("dashboard-state",))
    assert tree(tmp_path) == image
    assert [o.message for o in result.owed] == [
        f"H17: {DEST} cannot be resolved; the dashboard cannot create it."
    ]
