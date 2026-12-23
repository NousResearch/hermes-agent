"""seed-profile-env on hand-built rosters. Expectations from the tagged sweep:

v2026.8.3 hermes_cli/profiles.py:37,1229-1278; v2026.8.31 :1419-1470; v2026.9.21 :333-350 with
hermes_constants.py:279-288; v0.22.6 hermes_cli/profiles.py:1481-1498; v0.23.4 :485-508.
"""

import os
import stat
from pathlib import Path

import harness
import pytest
from home_common import apply, crash_after_intent, machine

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.lib.writers import WINDOWS
from hermes_upgrade.passes.seed_profile_env_memory import roster

PASS = "seed-profile-env"
HEADER = (
    b"# Per-profile secrets for this Hermes profile.\n"
    b"# API keys and tokens set here override the shell environment.\n"
    b"# Behavioral settings belong in config.yaml, not here.\n"
)
ROOT_ENV = b"X=PLACEHOLDER\n"


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def installation(tmp_path: Path, *profiles: str, root_env: bytes | None = ROOT_ENV) -> Path:
    root = tmp_path / "home"
    root.mkdir(parents=True)
    (root / "config.yaml").write_text("model: x\n")
    if root_env is not None:
        (root / ".env").write_bytes(root_env)
        (root / ".env").chmod(0o644)
    for name in profiles:
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("model: x\n")
    return root


@pytest.mark.parametrize("target", RELEASES[1:])
def test_missing_profile_env_is_seeded(tmp_path, target):
    root = installation(tmp_path, "work")
    assert apply(root, target, PASS)[0] == [False]
    seeded = root / "profiles/work/.env"
    copy = RELEASES.index(target) < RELEASES.index("0.22.6")
    assert seeded.read_bytes() == (ROOT_ENV if copy else HEADER)
    assert mode(seeded) == 0o600
    assert (root / ".env").read_bytes() == ROOT_ENV and mode(root / ".env") == 0o644
    assert apply(root, target, PASS)[0] == [True]


@pytest.mark.parametrize("target", ["0.20.1", "0.22.5", "1.0.2"])
def test_missing_root_gives_the_header(tmp_path, target):
    root = installation(tmp_path, "work", root_env=None)
    apply(root, target, PASS)
    assert (root / "profiles/work/.env").read_bytes() == HEADER
    assert not (root / ".env").exists()


def test_existing_empty_profile_env_survives(tmp_path):
    root = installation(tmp_path, "work")
    (root / "profiles/work/.env").write_bytes(b"")
    for target in ("0.20.1", "0.22.5", "1.0.2"):
        assert apply(root, target, PASS)[0] == [True]
    assert (root / "profiles/work/.env").read_bytes() == b""


@pytest.mark.parametrize("release,listed", [("0.20.6", True), ("0.21.0", False), ("1.0.2", False)])
def test_tombstoned_profile_leaves_the_roster(tmp_path, release, listed):
    root = installation(tmp_path, "work", "gone")
    (root / "profiles/.deleted").mkdir()
    (root / "profiles/.deleted/gone").write_text("x\n")
    with readonly_views(discover(root)) as views:
        assert roster(views[0], release) == (["gone", "work"] if listed else ["work"])


def test_tombstone_evidence_does_not_contest_the_target_sweep(tmp_path):
    # Owner ruling F5=B: a finished-delete record proves a later release ran, but the target's own
    # sweep decides; 0.20.6 has no tombstone filter (v2026.8.27 hermes_cli/profiles.py), so the
    # deleted profile is seeded as that release seeds it, and no notice is raised.
    root = installation(tmp_path, "work", "gone")
    (root / "profiles/.deleted").mkdir()
    (root / "profiles/.deleted/gone").write_text("deleted\n")
    _, owed = apply(root, "0.20.6", PASS)
    assert (root / "profiles/gone/.env").read_bytes() == ROOT_ENV
    assert owed == []


@pytest.mark.parametrize("target,seeded", [("0.21.3", True), ("0.21.4", False), ("1.0.2", False)])
def test_identity_less_shell(tmp_path, target, seeded):
    root = installation(tmp_path, "work")
    (root / "profiles/ghost/logs").mkdir(parents=True)
    linked = root / "profiles/linked"
    linked.mkdir()
    (linked / "state.db").symlink_to("missing.db")  # a dangling marker is still an identity claim
    apply(root, target, PASS)
    assert (root / "profiles/ghost/.env").exists() is seeded
    assert (linked / ".env").exists()


def test_names_outside_the_profile_pattern(tmp_path):
    root = installation(tmp_path, "work")
    for name in ("default", "Upper", "-dash", "a" * 65):
        (root / "profiles" / name).mkdir()
        (root / "profiles" / name / "config.yaml").write_text("model: x\n")
    (root / "profiles/notadir").write_text("x")
    apply(root, "0.21.0", PASS)
    seeded = sorted(p.parent.name for p in (root / "profiles").glob("*/.env"))
    assert seeded == ["work"]


def test_windows_header_newlines(tmp_path):
    root = installation(tmp_path, "work", root_env=None)
    apply(root, "1.0.2", PASS, machine(platform=WINDOWS, family="win32"))
    assert (root / "profiles/work/.env").read_bytes() == HEADER.replace(b"\n", b"\r\n")


def symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip("no symlink privilege")  # a standard Windows user (WinError 1314)


@pytest.mark.parametrize("target,expected", [("0.22.5", ROOT_ENV), ("0.22.6", HEADER)])
def test_dangling_profile_env_link_seeds_real_file(tmp_path, target, expected):
    root = installation(tmp_path, "work")
    link = root / "profiles/work/.env"
    symlink(link, Path("..", "..", "missing.env"))  # native separators: Windows keeps "/" verbatim
    assert apply(root, target, PASS)[0] == [False]
    written = (root / "missing.env").read_bytes()
    assert link.is_symlink() and written.replace(b"\r\n", b"\n") == expected
    if os.name != "nt":
        assert mode(link) == 0o600
    assert apply(root, target, PASS)[0] == [True]


@pytest.mark.parametrize("target", ["0.22.5", "0.22.6"])
@pytest.mark.parametrize("outside", [False, True])
def test_unseedable_link_is_reported_without_blocking_siblings(tmp_path, target, outside):
    root = installation(tmp_path, "broken", "work")
    link = root / "profiles/broken/.env"
    if outside:
        symlink(root / "alias", tmp_path, directory=True)
    symlink(link, Path("..", "..", "alias", "missing.env"))
    _, owed = apply(root, target, PASS, owed_ok=True)
    assert len(owed) == 1 and "broken" in str(owed) and ".env" in str(owed)
    assert ("outside" if outside else "parent") in str(owed)
    assert link.is_symlink() and not link.exists() and not (tmp_path / "missing.env").exists()
    assert outside or not (root / "alias").exists()
    assert (root / "profiles/work/.env").is_file()


@pytest.mark.parametrize("target", ["0.21.0", "0.22.5", "0.22.6", "1.0.2"])
def test_looping_profile_env_link_is_reported_without_blocking_siblings(tmp_path, target):
    # HI-12: exists() is False on ELOOP, so the tagged sweep tries the profile and its write fails
    # with OSError, which it prints and skips (v0.22.6 hermes_cli/profiles.py:1481-1498). The link
    # stays, the report is local, the healthy sibling is seeded.
    root = installation(tmp_path, "looped", "work")
    link = root / "profiles/looped/.env"
    symlink(link, Path(".env"))
    for _ in range(2):
        skipped, owed = apply(root, target, PASS, owed_ok=True)
        assert skipped == [False]
        assert len(owed) == 1 and owed[0].kind == "damaged" and "looped/.env" in owed[0].message
        assert link.is_symlink() and link.readlink() == Path(".env")
    assert (root / "profiles/work/.env").is_file()


@pytest.mark.parametrize("target", ["0.20.1", "0.21.0", "0.22.5", "0.22.6"])
def test_looping_root_env_gives_the_header_and_seeds_siblings(tmp_path, target):
    # HI-12, the source probe: through 0.22.5 the sweep copies the root `.env` only when
    # `Path.is_file()` is true, which is False on ELOOP (v0.22.5 hermes_cli/profiles.py:1551-1564),
    # so a self-linked root `.env` gives the placeholder header, as from 0.22.6. No rollback, no
    # report, the link stays.
    root = installation(tmp_path, "work", "spare", root_env=None)
    symlink(root / ".env", Path(".env"))
    skipped, owed = apply(root, target, PASS, owed_ok=True)
    assert skipped == [False] and owed == []
    for name in ("work", "spare"):
        assert (root / "profiles" / name / ".env").read_bytes().replace(b"\r\n", b"\n") == HEADER
    assert (root / ".env").is_symlink() and (root / ".env").readlink() == Path(".env")
    assert apply(root, target, PASS)[0] == [True]


@pytest.mark.parametrize("target", ["0.22.5", "0.22.6"])
def test_link_into_a_held_profile_is_reported_and_the_held_profile_kept(tmp_path, target):
    # HI-12 with D7: a dangling link whose target lies in a held profile cannot be seeded through
    # (the held home stays byte-identical). The tag would write and the sweep goes on after a
    # per-profile failure, so this is a local report: the healthy sibling is seeded.
    from hermes_upgrade.engine.api import Hold

    root = installation(tmp_path, "held", "work", "sibling")
    link = root / "profiles/work/.env"
    symlink(link, Path("..", "held", "missing.env"))
    hold = Hold("fixture", lambda view: "fixture-held" if view.profile == "held" else None)
    _, owed = apply(root, target, PASS, owed_ok=True, more_holds=(hold,))
    assert sorted(o.kind for o in owed) == ["damaged", "held"]
    (damaged,) = [o for o in owed if o.kind == "damaged"]
    assert "work/.env" in damaged.message and "held profile" in damaged.message
    assert sorted(p.name for p in (root / "profiles/held").iterdir()) == ["config.yaml"]
    assert link.is_symlink() and not link.exists()
    assert (root / "profiles/sibling/.env").is_file()


def test_newer_evidence_still_uses_the_target_sweep(tmp_path):
    # Owner ruling F5=B: detection proves 1.0.2 data; the 0.22.5 sweep copies the root .env all the
    # same (no competing-eras contest, no notice A01).
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    (root / ".env").write_bytes(ROOT_ENV)
    (root / "profiles/late").mkdir(parents=True)
    (root / "profiles/late/config.yaml").write_text("model: x\n")
    _, owed = apply(root, "0.22.5", PASS)
    assert (root / "profiles/late/.env").read_bytes() == ROOT_ENV
    assert owed == []


def test_crash_after_commit_intent(tmp_path):
    root = installation(tmp_path, "work", "play")
    crash_after_intent(root, "0.21.0", PASS)
    assert all((root / f"profiles/{n}/.env").read_bytes() == ROOT_ENV for n in ("work", "play"))
