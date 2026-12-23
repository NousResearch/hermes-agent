"""home-ensure on hand-built homes. Expectations come from the tagged walk, cited per case.

v2026.8.3 hermes_cli/config.py:765-794,867-936; v2026.9.7 hermes_cli/config_home.py:15-67;
v2026.9.14 hermes_cli/config.py:554-581; v2026.9.21 hermes_cli/config_home.py:27-79 and
hermes_constants.py:1046-1141; v1.0.2 hermes_cli/config_home.py:28-82.
"""

import stat
from dataclasses import replace
from pathlib import Path

import harness
import pytest
from home_common import apply, crash_after_intent, machine

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib.writers import WINDOWS

PASS = "home-ensure"
DURABLE = ("cron", "sessions", "memories", "pairing", "hooks", "skills")
RUNTIME = ("logs", "logs/curator", "image_cache", "audio_cache")
ALL = (*DURABLE, *RUNTIME)


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def tree(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.is_dir(), stat.S_IMODE(p.lstat().st_mode))
            for p in [root, *sorted(root.rglob("*"))] if ".upgrade" not in p.parts}


def bare(tmp_path: Path, *, mode_=0o755) -> Path:
    root = tmp_path / "home"
    root.mkdir()
    root.chmod(mode_)
    (root / "config.yaml").write_text("model: x\n")
    return root


@pytest.mark.parametrize("target", RELEASES[1:])
def test_fresh_home_gets_the_whole_private_skeleton(tmp_path, target):
    # Owner ruling D2: the runtime directories are created empty as the release creates them.
    root = bare(tmp_path)
    skipped, _ = apply(root, target, PASS)
    assert skipped == [False]
    assert mode(root) == 0o700  # _secure_dir(home)
    for rel in ALL:
        assert (root / rel).is_dir() and mode(root / rel) == 0o700
        assert not any((root / rel).iterdir()) or rel == "logs"  # logs holds only curator
    before = tree(root)
    assert apply(root, target, PASS)[0] == [True]
    assert tree(root) == before


@pytest.mark.parametrize("target,expected", [("0.21.2", 0o700), ("0.21.3", 0o755), ("1.0.2", 0o755)])
def test_container_keeps_existing_mode_from_0_21_3(tmp_path, target, expected):
    # Before 0.21.3 `_secure_dir` has no container test (v2026.9.7 hermes_cli/config.py:575-594).
    root = bare(tmp_path)
    for rel in ALL:
        (root / rel).mkdir(mode=0o755)
        (root / rel).chmod(0o755)
    apply(root, target, PASS, machine(hosts={"docker-marker": b""}))
    assert {mode(root / rel) for rel in ALL} == {expected}
    assert mode(root) == expected


@pytest.mark.parametrize("umask,created", [(0o077, 0o700), (0o002, 0o775)])
def test_container_creates_with_process_umask(tmp_path, umask, created):
    root = bare(tmp_path)
    apply(root, "0.23.0", PASS, machine(env={"HERMES_SKIP_CHMOD": "1"}, umask=umask))
    assert {mode(root / rel) for rel in ALL} == {created}


@pytest.mark.parametrize("value,expected", [("0701", 0o701), ("  750 ", 0o750), ("abc", 0o700)])
def test_explicit_home_mode_wins_even_in_container(tmp_path, value, expected):
    root = bare(tmp_path)
    m = machine(env={"HERMES_HOME_MODE": value}, hosts={"docker-marker": b""})
    apply(root, "1.0.2", PASS, m)
    assert {mode(root / rel) for rel in ALL} | {mode(root)} == {expected}
    assert apply(root, "1.0.2", PASS, m)[0] == [True]


@pytest.mark.parametrize(
    "target,env,marker,managed",
    [
        ("0.20.4", {"HERMES_MANAGED": "1"}, None, True),
        ("0.20.4", {"HERMES_MANAGED": "Brew"}, None, False),
        ("0.20.4", {}, "brew", True),  # before 0.20.5 any marker file means managed
        ("0.20.5", {}, "brew", False),
        ("0.20.5", {}, "", True),
        ("0.21.2", {}, "false", True),  # 'false' is a system name until 0.21.3
        ("0.21.3", {}, "false", False),
        ("0.21.3", {"HERMES_MANAGED": "off"}, "nixos", False),  # the switch wins over the marker
    ],
)
def test_managed_mode_creates_only_the_curator_logs(tmp_path, target, env, marker, managed):
    # Managed: the activation script provisions the home; the release only mkdirs logs/curator,
    # under umask 007 and without a chmod (v2026.8.3 hermes_cli/config.py:916-931).
    root = bare(tmp_path)
    for rel in ("cron", "sessions", "logs", "memories"):
        (root / rel).mkdir(mode=0o750)
        (root / rel).chmod(0o750)
    if marker is not None:
        (root / ".managed").write_text(marker)
    apply(root, target, PASS, machine(env=env, umask=0o022))
    assert (root / "logs/curator").is_dir()
    assert all((root / rel).is_dir() for rel in ("pairing", "hooks", "skills")) is (not managed)
    assert (mode(root) == 0o755) is managed
    if managed:
        assert mode(root / "logs/curator") == 0o770 and mode(root / "cron") == 0o750


def test_managed_home_without_provisioned_dirs_is_refused_at_the_root(tmp_path):
    # The release raises at every start (Required directory does not exist): owner ruling D7 holds
    # the home; the root cannot be withheld, so the run is refused with the reason.
    root = bare(tmp_path)
    before = tree(root)
    with pytest.raises(UpgradeError, match=r"home-ensure: .*cron"):
        apply(root, "0.22.0", PASS, machine(env={"HERMES_MANAGED": "1"}))
    assert tree(root) == before


def profile(root: Path, name: str = "work") -> Path:
    home = root / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("model: x\n")
    return home


def test_failing_profile_home_is_held_byte_identical(tmp_path):
    # Owner ruling D7: the release's walk raises at memories at every start of that profile, so
    # nothing of its start happens; the whole home is held and reported once.
    root = bare(tmp_path)
    work = profile(root)
    (work / "memories").write_text("not a directory")
    before = tree(work)
    _, owed = apply(root, "0.22.0", PASS, owed_ok=True)
    assert tree(work) == before
    assert [(o.home, o.kind) for o in owed] == [("profile:work", "held")]
    assert "memories" in owed[0].message
    assert all((root / rel).is_dir() for rel in ALL)  # the root proceeds


def test_failing_root_refuses_the_run(tmp_path):
    root = bare(tmp_path)
    (root / "logs").write_text("x")  # mkdir('logs') raises FileExistsError in the release
    before = tree(root)
    with pytest.raises(UpgradeError, match="logs"):
        apply(root, "1.0.2", PASS)
    assert tree(root) == before


@pytest.mark.parametrize("target,chmod", [("0.21.0", True), ("0.21.1", False), ("1.0.2", False)])
def test_linked_directory_is_operator_owned_from_0_21_1(tmp_path, target, chmod):
    root = bare(tmp_path)
    real = root / "elsewhere"
    real.mkdir(mode=0o755)
    real.chmod(0o755)
    (root / "sessions").symlink_to("elsewhere", target_is_directory=True)
    apply(root, target, PASS)
    assert (root / "sessions").is_symlink()
    assert mode(real) == (0o700 if chmod else 0o755)  # os.chmod follows the link before 0.21.1


@pytest.mark.parametrize("target", ["0.21.0", "0.21.1", "1.0.2"])
def test_dangling_link_holds_the_home(tmp_path, target):
    root = bare(tmp_path)
    work = profile(root)
    (work / "cron").symlink_to("missing", target_is_directory=True)
    before = tree(work)
    _, owed = apply(root, target, PASS, owed_ok=True)
    assert tree(work) == before and not (work / "missing").exists()
    assert [o.kind for o in owed] == ["held"] and "cron" in owed[0].message


@pytest.mark.parametrize("target,touched", [("0.20.6", True), ("0.21.0", False), ("1.0.2", False)])
def test_tombstoned_profile_is_not_initialized(tmp_path, target, touched):
    root = bare(tmp_path, mode_=0o700)
    for rel in DURABLE:
        (root / rel).mkdir(mode=0o700)
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("model: x\n")
    (root / "profiles" / ".deleted").mkdir()
    (root / "profiles" / ".deleted" / "work").write_text("deleted\n")
    apply(root, target, PASS)
    assert (work / "cron").is_dir() is touched


OWNER_TEXT = "Directory ownership was not changed"


def test_ownership_switch_with_pending_work_stops_and_notices(tmp_path):
    # Owner ruling D1: the notice whenever the walk would chown; with directories still to create,
    # the member also stops before any write (a directory without the release's chown can lock a
    # uid-mapped Hermes out).
    root = bare(tmp_path)
    before = tree(root)
    _, owed = apply(root, "1.0.2", PASS, machine(env={"HERMES_UID": "1234"}), owed_ok=True)
    assert tree(root) == before
    assert sorted(o.kind for o in owed) == ["(a)", "damaged"]
    assert any(OWNER_TEXT in o.message for o in owed)


@pytest.mark.parametrize("env", [{"HERMES_UID": "1234"}, {"HERMES_GID": " 7 "}])
def test_ownership_notice_also_without_pending_work(tmp_path, env):
    root = bare(tmp_path, mode_=0o700)
    for rel in ALL:
        (root / rel).mkdir(mode=0o700, parents=True)
        (root / rel).chmod(0o700)
    skipped, owed = apply(root, "0.21.0", PASS, machine(env=env), owed_ok=True)
    assert skipped == [True]
    assert [(o.kind, o.home) for o in owed] == [("(a)", "root")] and OWNER_TEXT in owed[0].message


def test_ownership_notice_not_for_invalid_ids_or_managed_homes(tmp_path):
    root = bare(tmp_path, mode_=0o700)
    for rel in ALL:
        (root / rel).mkdir(mode=0o700, parents=True)
        (root / rel).chmod(0o700)
    assert apply(root, "0.21.0", PASS, machine(env={"HERMES_UID": "abc"}))[1] == []
    (root / ".managed").write_text("nixos")
    assert apply(root, "0.21.0", PASS, machine(env={"HERMES_UID": "5"}))[1] == []


@pytest.mark.parametrize("target,linked,chmod", [
    ("0.21.0", True, True), ("0.21.1", True, False), ("0.21.3", True, False), ("0.21.4", True, True),
    ("0.21.2", False, True),
])
def test_link_above_the_installation_is_a_machine_fact(tmp_path, target, linked, chmod):
    # Owner ruling D3: 0.21.1-0.21.3 skip every chmod when any link is on the path; a link above the
    # installation root is invisible to the tool, so it is the fact `link_above_install_root`.
    root = bare(tmp_path)
    apply(root, target, PASS, machine(link_above_install_root=linked))
    assert all((root / rel).is_dir() for rel in ALL)
    assert (mode(root) == 0o700) is chmod


class Acl:
    """A view whose DACL probe answers from a set: the engine's reader is Windows-only."""

    def __init__(self, view, granted):
        self._view, self._granted = view, granted

    def __getattr__(self, name):
        return getattr(self._view, name)

    def user_access(self, rel, sid):
        return (rel or ".") in self._granted


def grants(root: Path, target: str, granted: set[str], **changes):
    from hermes_upgrade.engine.home import discover, readonly_views
    from hermes_upgrade.passes.home_ensure_memory import acl_grants, walk

    m = machine(platform=WINDOWS, family="win32", user_id="S-1-5-21-1", windows_elevated=True)
    m = replace(m, **changes)
    with readonly_views(discover(root)) as views:
        view = Acl(views[0], granted)
        return [(g.rel, g.subtree) for g in acl_grants(view, walk(None, view, target, m), target, m)]


def test_elevated_windows_grants_follow_hermes_dir_acl(tmp_path):
    # Owner ruling D4; v0.22.3 hermes_dir_acl.py:407-437 with :160-209 (make_user_dir grants the
    # existing or new directory; an inheritable ACE on the parent covers a new child).
    root = bare(tmp_path)
    created = {(rel, False) for rel in ALL}  # every directory make_user_dir creates (HI-04)
    assert set(grants(root, "0.22.3", set())) == {(".", True), *created}  # the home lacks it
    assert set(grants(root, "0.22.3", {"."})) == created  # rechecked at commit on the installed DACL
    (root / "cron").mkdir()
    assert grants(root, "1.0.2", {"."})[0] == ("cron", True)  # an existing child without it
    assert grants(root, "0.22.2", set()) == []  # before hermes_dir_acl
    assert grants(root, "1.0.2", set(), windows_elevated=False) == []  # stock: not elevated
    try:
        (root / "hooks").symlink_to("cron", target_is_directory=True)
    except OSError:  # Windows without the symlink privilege
        return
    assert ("hooks", True) not in grants(root, "1.0.2", {"."} )  # a link is refused


def test_elevated_windows_start_commits_the_grants(tmp_path):
    # The pass and the engine's ACL operation together, against an in-memory DACL backend; the
    # real backend is Windows-only (engine/winacl.py).
    from hermes_upgrade.engine import winacl

    class Fake(winacl.Backend):
        def __init__(self):
            self.dacls = {}

        def read(self, path):
            return self.dacls.get(path, "D:AI(A;OICIID;FA;;;SY)")

        def write(self, path, sddl):
            self.dacls[path] = sddl

    sid = "S-1-5-21-1-2-3-1001"
    fake = Fake()
    winacl.use(fake)
    try:
        root = bare(tmp_path)
        (root / "cron").mkdir()
        (root / "cron/jobs.json").write_text("{}")
        m = machine(platform=WINDOWS, family="win32", user_id=sid, windows_elevated=True)
        apply(root, "0.22.3", PASS, m)
        covered = {Path(p).relative_to(root).as_posix() for p, d in fake.dacls.items()
                   if winacl.covers(d, sid, Path(p).is_dir())}
        assert covered == {".", "config.yaml", "cron/jobs.json", *ALL}  # files too (subtree repair)
        assert apply(root, "0.22.3", PASS, m)[0] == [True]  # the probe sees the grants
    finally:
        winacl.use(None)


def test_windows_creates_directories_without_modes(tmp_path):
    root = bare(tmp_path)
    apply(root, "1.0.2", PASS, machine(platform=WINDOWS, family="win32", env={"HERMES_UID": "5"}))
    assert all((root / rel).is_dir() for rel in ALL)
    assert mode(root) == 0o755  # no chmod and no ownership on Windows


def test_later_stage_is_left_alone(tmp_path):
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    before = tree(root)
    for target in ("0.20.1", "0.21.4", "1.0.2"):
        assert set(apply(root, target, PASS)[0]) == {True}
    assert tree(root) == before


def test_crash_after_commit_intent_recovers_to_the_result(tmp_path):
    root = bare(tmp_path)
    crash_after_intent(root, "0.22.0", PASS)
    assert mode(root) == 0o700 and all(mode(root / rel) == 0o700 for rel in ALL)
    assert apply(root, "0.22.0", PASS)[0] == [True]
