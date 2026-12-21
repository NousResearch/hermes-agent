"""Journaled temporary mode grants: owner read of an original before the first read (READ_GRANT,
the release repairs before it opens) and owner read of a directory around the commit fsyncs
(sync_grant, never a skipped POSIX directory fsync). Both end with the mode the pair settles or
found, and every rollback, abort and recovery restores the original modes."""

import os
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back

from hermes_upgrade.engine import staging
from hermes_upgrade.engine.api import Hold, HomeView, Migration, Step, StepContext, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.runner import recover, rollback, run

PAYLOAD = b"payload\n"


def mode(p: Path) -> int:
    return stat.S_IMODE(p.lstat().st_mode)


def listing(directory: Path) -> list[str]:
    """List a directory without read permission as its owner, then put the stored mode back."""
    stored = mode(directory)
    directory.chmod(stored | 0o700)
    try:
        return sorted(p.name for p in directory.iterdir())
    finally:
        directory.chmod(stored)


def records(root: Path) -> list[dict]:
    return InstallationJournal(root).records


def types(root: Path) -> list[str]:
    return [r["type"] for r in records(root)]


def intent_ops(root: Path) -> list[dict]:
    return [r for r in records(root) if r["type"] == "COMMIT_INTENT"][-1]["data"]["operations"]


@pytest.fixture(autouse=True)
def _restore_modes(tmp_path: Path):
    # Leave the base temp removable: give every directory owner access again.
    yield
    pending = [tmp_path]
    while pending:
        directory = pending.pop()
        directory.chmod(stat.S_IMODE(directory.lstat().st_mode) | 0o700)
        pending.extend(p for p in directory.iterdir() if p.is_dir() and not p.is_symlink())


# --- scenarios (also run in a child process for the crash cuts) -----------------------------------


def read_store(c: StepContext) -> None:
    c.home.chmod("store", 0o600)
    c.home.write_bytes("copy", c.home.read_bytes("store"))


def into_unlistable(c: StepContext) -> None:
    c.home.write_bytes("d/leaf", PAYLOAD)
    if c.home.exists("d/old"):
        c.home.remove("d/old")


def into_unlistable_and_chmod(c: StepContext) -> None:
    into_unlistable(c)
    c.home.chmod("d", 0o100)


SCENARIOS: dict[str, Callable[[StepContext], None]] = {
    "read": read_store,
    "sync": into_unlistable,
    "sync-chmod": into_unlistable_and_chmod,
}


def migration(scenario: str, *holds: Hold) -> Migration:
    return Migration("0.22.0", "0.22.2", (Step("s", "s", "root", lambda c: True, SCENARIOS[scenario]),),
                     holds=holds)


def upgrade(root: Path, scenario: str, *holds: Hold) -> None:
    run(discover(root), [migration(scenario, *holds)], reporter=Reporter(), evidence=None)


def crash(root: Path, scenario: str, **hook: int) -> None:
    child = subprocess.run(
        [sys.executable, __file__, scenario, str(root)],
        capture_output=True,
        text=True,
        env=os.environ | {"HERMES_UPGRADE_" + k: str(v) for k, v in hook.items()},
    )
    assert child.returncode == 70, child.stderr


# --- READ_GRANT ------------------------------------------------------------------------------------


def _store(root: Path, stored: int = 0) -> Path:
    root.mkdir(exist_ok=True)
    store = root / "store"
    store.write_bytes(PAYLOAD)
    store.chmod(stored)
    return store


def test_read_grant_repairs_then_reads_in_the_pair(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    store = _store(tmp_path)
    ino = store.stat().st_ino
    upgrade(tmp_path, "read")
    assert mode(store) == 0o600 and store.stat().st_ino == ino and store.read_bytes() == PAYLOAD
    assert (tmp_path / "copy").read_bytes() == PAYLOAD
    seen = types(tmp_path)
    assert seen.index("READ_GRANT") < seen.index("COMMIT_INTENT")
    grant = next(r["data"] for r in records(tmp_path) if r["type"] == "READ_GRANT")
    assert grant["change"]["before"] == 0 and grant["change"]["after"] == 0o600
    ops = intent_ops(tmp_path)
    assert ops[0]["kind"] == "CHMOD" and ops[0].get("read_grant")
    rollback(discover(tmp_path), reporter=Reporter())
    assert mode(store) == 0 and not (tmp_path / "copy").exists()
    store.chmod(0o600)
    assert store.read_bytes() == PAYLOAD


def test_read_grant_is_restored_when_the_pair_fails(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    store = _store(tmp_path)

    def failing(c: StepContext) -> None:
        read_store(c)
        raise UpgradeError("late failure")

    SCENARIOS["failing"] = failing
    try:
        with rolled_back(UpgradeError, match="late failure"):
            upgrade(tmp_path, "failing")
    finally:
        del SCENARIOS["failing"]
    assert mode(store) == 0 and not (tmp_path / "copy").exists()
    seen = types(tmp_path)
    assert "READ_GRANT" in seen and seen[-1] == "TXN_ROLLED_BACK" and "COMMIT_INTENT" not in seen


def test_readable_original_needs_no_grant(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    store = _store(tmp_path, 0o400)
    upgrade(tmp_path, "read")
    assert mode(store) == 0o600 and "READ_GRANT" not in types(tmp_path)


def test_no_pending_owner_read_no_grant(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    if os.geteuid() == 0:
        pytest.skip("root reads without owner read")
    store = _store(tmp_path)

    def denied(c: StepContext) -> None:
        c.home.chmod("store", 0o200)  # the chmod grants no owner read: the read fails as the opener's
        c.home.read_bytes("store")

    SCENARIOS["denied"] = denied
    try:
        with rolled_back(PermissionError):
            upgrade(tmp_path, "denied")
    finally:
        del SCENARIOS["denied"]
    assert mode(store) == 0 and "READ_GRANT" not in types(tmp_path)


def _probe(home: HomeView) -> str | None:
    return "damaged" if home.read_bytes("store") != PAYLOAD else None


def _repairs(home: HomeView) -> dict[str, int]:
    info = home.info("store")
    return {"store": 0o600} if info and info.mode is not None and not info.mode & 0o400 else {}


def test_hold_judges_the_repaired_original_and_releases_a_held_home(tmp_path: Path) -> None:
    # The hold reads through the release's repair; a held home's repair is undone, the rest commits.
    require(tmp_path, "modes")
    root_store = _store(tmp_path)
    profile = tmp_path / "profiles" / "p"
    profile.mkdir(parents=True)
    damaged = _store(profile)
    damaged.chmod(0o600)
    damaged.write_bytes(b"other\n")
    damaged.chmod(0)
    hold = Hold("H", _probe, _repairs)
    install = discover(tmp_path)
    result = run(install, [migration("read", hold)], reporter=Reporter(), evidence=None)
    assert [o.home for o in result.owed if o.kind == "held"] == ["profile:p"]
    assert mode(root_store) == 0o600 and (tmp_path / "copy").read_bytes() == PAYLOAD
    assert mode(damaged) == 0 and not (profile / "copy").exists()
    damaged.chmod(0o600)
    assert damaged.read_bytes() == b"other\n"


def test_root_hold_after_repair_leaves_the_original_mode(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    store = _store(tmp_path)
    store.chmod(0o600)
    store.write_bytes(b"other\n")
    store.chmod(0)
    with rolled_back(UpgradeError, match="H: damaged"):
        upgrade(tmp_path, "read", Hold("H", _probe, _repairs))
    assert mode(store) == 0 and "READ_GRANT" in types(tmp_path)


def _cut_points(tmp_path: Path, scenario: str, setup: Callable[[Path], None]) -> list[tuple[str, dict]]:
    probe = tmp_path / "probe"
    setup(probe)
    upgrade(probe, scenario)
    cuts: list[tuple[str, dict]] = []
    log = records(probe)
    first = next(r["seq"] for r in log if r["type"] in ("READ_GRANT", "COMMIT_INTENT"))
    for r in log:
        if first <= r["seq"] and r["type"] != "TXN_COMMITTED":
            cuts.append((f"after-{r['type']}-{r['seq']}", {"CRASH_AFTER": r["seq"]}))
    for i in range(len(intent_ops(probe))):
        cuts.append((f"in-op-{i}", {"CRASH_IN_OP": i}))
    return cuts


@pytest.mark.parametrize("direction", ("forward", "abandon"))
def test_read_grant_crash_cuts(tmp_path: Path, direction: str) -> None:
    require(tmp_path, "modes")
    for name, hook in _cut_points(tmp_path, "read", _store):
        root = tmp_path / name
        store = _store(root)
        crash(root, "read", **hook)
        intent = "COMMIT_INTENT" in types(root)
        outcome = recover(discover(root), rollback=direction == "abandon", reporter=Reporter())
        assert outcome is not None
        if intent and direction == "forward":
            assert outcome.outcome == "completed", name
            assert mode(store) == 0o600 and (root / "copy").read_bytes() == PAYLOAD, name
        else:
            assert outcome.outcome == "rolled-back", name
            assert mode(store) == 0 and not (root / "copy").exists(), name
        store.chmod(0o600)
        assert store.read_bytes() == PAYLOAD


# --- directory sync grants -------------------------------------------------------------------------


def _unlistable(root: Path, *, old: bool = False) -> Path:
    directory = root / "d"
    directory.mkdir(parents=True)
    if old:
        (directory / "old").write_bytes(b"old")
    directory.chmod(0o300)
    return directory


def test_commit_into_unlistable_directory_syncs_under_a_grant(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    if os.geteuid() == 0:
        pytest.skip("root opens any directory")
    directory = _unlistable(tmp_path, old=True)
    upgrade(tmp_path, "sync")
    assert mode(directory) == 0o300 and listing(directory) == ["leaf"]
    assert (directory / "leaf").read_bytes() == PAYLOAD
    ops = intent_ops(tmp_path)
    assert (ops[0]["kind"], ops[0].get("sync_grant"), ops[0]["change"]["after"]) == ("CHMOD", "open", 0o700)
    closing = (ops[-1]["kind"], ops[-1].get("sync_grant"), ops[-1]["change"]["after"])
    assert closing == ("CHMOD", "close", 0o300)
    rollback(discover(tmp_path), reporter=Reporter())
    assert mode(directory) == 0o300 and listing(directory) == ["old"]


def test_pending_chmod_of_the_directory_closes_the_grant(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    if os.geteuid() == 0:
        pytest.skip("root opens any directory")
    directory = _unlistable(tmp_path)
    upgrade(tmp_path, "sync-chmod")
    assert mode(directory) == 0o100 and listing(directory) == ["leaf"]
    ops = intent_ops(tmp_path)
    assert [op.get("sync_grant") for op in ops if op["kind"] == "CHMOD"] == ["open", None]
    rollback(discover(tmp_path), reporter=Reporter())
    assert mode(directory) == 0o300 and listing(directory) == []


def test_readable_directory_gets_no_grant(tmp_path: Path) -> None:
    require(tmp_path, "modes")
    directory = tmp_path / "d"
    directory.mkdir()
    directory.chmod(0o700)
    upgrade(tmp_path, "sync")
    assert not any(op.get("sync_grant") for op in intent_ops(tmp_path))


def test_unreadable_directory_of_another_owner_is_refused_before_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require(tmp_path, "modes")
    if os.geteuid() == 0:
        pytest.skip("root opens any directory")
    directory = _unlistable(tmp_path)
    monkeypatch.setattr(staging, "_owned", lambda st: False)
    with rolled_back(UpgradeError, match="cannot sync directory without read permission"):
        upgrade(tmp_path, "sync")
    assert "COMMIT_INTENT" not in types(tmp_path)
    assert mode(directory) == 0o300 and listing(directory) == []


@pytest.mark.parametrize("direction", ("forward", "abandon"))
def test_sync_grant_crash_cuts(tmp_path: Path, direction: str) -> None:
    require(tmp_path, "modes")
    if os.geteuid() == 0:
        pytest.skip("root opens any directory")
    for name, hook in _cut_points(tmp_path, "sync", lambda root: _unlistable(root, old=True)):
        root = tmp_path / name
        directory = _unlistable(root, old=True)
        crash(root, "sync", **hook)
        outcome = recover(discover(root), rollback=direction == "abandon", reporter=Reporter())
        assert outcome is not None
        expected = ["leaf"] if direction == "forward" else ["old"]
        assert outcome.outcome == ("completed" if direction == "forward" else "rolled-back"), name
        assert mode(directory) == 0o300 and listing(directory) == expected, name


if __name__ == "__main__":
    scenario, path = sys.argv[1:]
    upgrade(Path(path), scenario)
    sys.exit(0)
