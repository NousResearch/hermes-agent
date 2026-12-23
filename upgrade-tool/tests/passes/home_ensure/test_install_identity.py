"""install-identity on hand-built roots. Expectations from the tagged readers and publishers:

v2026.8.18 hermes_cli/web_server.py:3337-3375 (0.20.4-0.20.6); v2026.8.31
hermes_cli/install_identity.py:23-126 (0.21.0); v2026.9.7 :45-108 (0.21.1-0.21.2); v2026.9.14 :55-84
(0.21.3, atomic_write_text mode 0600); v2026.9.21 :55-85; v0.21.6 :43-86 (utf-8-sig, lock before the
recheck of an unreadable id; unchanged at v1.0.2).
"""

import os
import stat
from pathlib import Path

import pytest
from home_common import apply, crash_after_intent, machine

from hermes_upgrade import RELEASES
from hermes_upgrade.lib.writers import POSIX, WINDOWS

PASS = "install-identity"
FIXED = "0123456789abcdef0123456789abcdef"
VALID = "ABCDEF0123456789ABCDEF0123456789"


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def check_mode(path: Path, expected: int) -> None:
    """Modes are POSIX-host facts; on a Windows host the engine sets none (tested elsewhere)."""
    if os.name != "nt":
        assert mode(path) == expected


def root_home(tmp_path: Path, **files: bytes) -> Path:
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("model: x\n")
    for name, data in files.items():
        (root / name.replace("_lock", ".install_id.lock")).write_bytes(data)
    return root


def m(**changes):
    # The expectations below are a POSIX start's (LF text, modes) unless a test says otherwise.
    return machine(**{"new_uuid_hex": lambda: FIXED, "platform": POSIX, "family": "linux", **changes})


@pytest.mark.parametrize("target", RELEASES[RELEASES.index("0.20.4"):])
def test_missing_id_is_minted_at_every_start(tmp_path, target):
    root = root_home(tmp_path)
    assert apply(root, target, PASS, m())[0] == [False]
    assert (root / "install_id").read_bytes() == (FIXED + "\n").encode()
    check_mode(root / "install_id", 0o600)
    lock = root / ".install_id.lock"
    if RELEASES.index(target) < RELEASES.index("0.21.0"):
        assert not lock.exists()  # the dashboard reader has no lock
    else:
        assert lock.read_bytes() == b""
        check_mode(lock, 0o600)
    assert apply(root, target, PASS, m())[0] == [True]


@pytest.mark.parametrize("target", ["0.20.4", "0.21.0", "0.21.6", "1.0.2"])
def test_valid_id_is_kept_without_a_lock(tmp_path, target):
    root = root_home(tmp_path, install_id=f"  {VALID}\r\n".encode())
    (root / "install_id").chmod(0o644)
    assert apply(root, target, PASS, m())[0] == [True]
    assert (root / "install_id").read_bytes() == f"  {VALID}\r\n".encode()
    check_mode(root / "install_id", 0o644)
    assert not (root / ".install_id.lock").exists()


@pytest.mark.parametrize("target,replaced", [("0.21.5", True), ("0.21.6", False), ("1.0.2", False)])
def test_byte_order_mark_is_accepted_from_0_21_6(tmp_path, target, replaced):
    original = ("\ufeff" + FIXED.replace("0", "9") + "\n").encode()
    root = root_home(tmp_path, install_id=original)
    apply(root, target, PASS, m())
    assert ((root / "install_id").read_bytes() == (FIXED + "\n").encode()) is replaced
    assert (root / ".install_id.lock").exists() is replaced


@pytest.mark.parametrize("target", ["0.20.4", "0.21.0", "0.21.3", "1.0.2"])
def test_malformed_id_is_replaced(tmp_path, target):
    root = root_home(tmp_path, install_id=b"not-an-id\n")
    (root / "install_id").chmod(0o644)
    apply(root, target, PASS, m())
    assert (root / "install_id").read_bytes() == (FIXED + "\n").encode()
    check_mode(root / "install_id", 0o600)


@pytest.mark.parametrize("target,lock", [("0.20.6", False), ("0.21.5", False), ("0.21.6", True)])
def test_unreadable_id_is_never_replaced(tmp_path, target, lock):
    root = root_home(tmp_path, install_id=b"\xff\xfe not utf-8")
    skipped, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert (root / "install_id").read_bytes() == b"\xff\xfe not utf-8"
    # From 0.21.6 the lock is taken before the recheck, so it is created; the id stays unavailable.
    assert (root / ".install_id.lock").exists() is lock
    for flags, reports in [(skipped, owed), apply(root, target, PASS, m(), owed_ok=True)]:
        assert flags == [False]
        assert [o.kind for o in reports] == ["damaged"]
        assert "H22" in reports[0].message


@pytest.mark.parametrize("target,minted", [("0.20.4", True), ("0.21.0", False), ("1.0.2", False)])
def test_lock_that_cannot_open_prevents_the_mint(tmp_path, target, minted):
    # os.open(O_RDWR | O_CREAT) on a directory raises: the release returns None at every start.
    root = root_home(tmp_path)
    (root / ".install_id.lock").mkdir()
    skipped, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert (root / "install_id").exists() is minted
    assert skipped == [False]
    assert [o.kind for o in owed] == ([] if minted else ["damaged"])


@pytest.mark.parametrize("target,expected", [("0.21.2", 0o400), ("0.21.3", 0o600)])
def test_mode_follows_mkstemp_then_the_explicit_mode(tmp_path, target, expected):
    root = root_home(tmp_path)
    apply(root, target, PASS, m(umask=0o222))
    check_mode(root / "install_id", expected)
    check_mode(root / ".install_id.lock", 0o400)  # os.open(..., 0o600) under the umask


def test_windows_text_mode_and_lock_byte(tmp_path):
    root = root_home(tmp_path, _lock=b"")
    apply(root, "1.0.2", PASS, m(platform=WINDOWS, family="win32"))
    assert (root / "install_id").read_bytes() == (FIXED + "\r\n").encode()
    assert (root / ".install_id.lock").read_bytes() == b"\0"  # msvcrt needs one byte to lock


@pytest.mark.parametrize("target", ["0.20.4", "0.21.0", "0.21.2", "0.21.3"])
@pytest.mark.parametrize("dangling", [False, True])
def test_linked_id_publication(tmp_path, target, dangling):
    root = root_home(tmp_path)
    real = root / "real_id"
    if not dangling:
        real.write_bytes(b"garbage\n")
    path = root / "install_id"
    try:
        path.symlink_to(real.name)
    except OSError:
        pytest.skip("no symlink privilege")
    _, owed = apply(root, target, PASS, m(), owed_ok=True)
    if target == "0.21.3" and dangling:
        assert [o.kind for o in owed] == ["damaged"]
        assert path.is_symlink() and not real.exists()
        return
    assert not owed
    assert path.is_symlink() is (target == "0.21.3")
    assert path.is_file() and path.read_bytes() == (FIXED + "\n").encode()
    check_mode(path, 0o600)
    if target != "0.21.3":
        assert not real.exists() if dangling else real.read_bytes() == b"garbage\n"


def test_current_id_only_returns_valid_persisted_authority(tmp_path):
    from hermes_upgrade.engine.home import Home, View
    from hermes_upgrade.passes import install_identity_memory as identity

    root = root_home(tmp_path)
    view = View(Home(root, None), root / ".upgrade")
    assert identity.current_id(view, "0.21.6") is None
    for data in (b"bad", b"\xff"):
        (root / "install_id").write_bytes(data)
        assert identity.current_id(view, "0.21.6") is None
    (root / "install_id").write_bytes(f"\ufeff {VALID}\n".encode())
    assert identity.current_id(view, "0.21.5") is None
    assert identity.current_id(view, "0.21.6") == VALID.lower()


def test_profiles_never_get_an_id(tmp_path):
    root = root_home(tmp_path)
    (root / "profiles/work").mkdir(parents=True)
    (root / "profiles/work/config.yaml").write_text("model: x\n")
    apply(root, "1.0.2", PASS, m())
    assert (root / "install_id").exists() and not (root / "profiles/work/install_id").exists()


def test_crash_after_commit_intent(tmp_path):
    root = root_home(tmp_path)
    crash_after_intent(root, "0.21.6", PASS)
    text = (root / "install_id").read_text()
    assert len(text) == 33 and text.endswith("\n") and int(text, 16) >= 0
    assert (root / ".install_id.lock").exists()
    assert apply(root, "0.21.6", PASS)[0] == [True]


def self_link(path: Path) -> None:
    try:
        path.symlink_to(path.name)
    except OSError:
        pytest.skip("no symlink privilege")


@pytest.mark.parametrize("target,lock", [("0.20.6", False), ("0.21.2", False), ("0.21.5", False),
                                         ("0.21.6", True), ("1.0.2", True)])
def test_link_loop_id_is_unavailable_and_kept(tmp_path, target, lock):
    # HI-06: open() of a looping link raises OSError (ELOOP); the tag's reader makes that
    # "unavailable" (v0.21.6 hermes_cli/install_identity.py:50-85): no mint, the link stays, H22,
    # and the identity consumer gets no authority. Never a rolled-back migration.
    from hermes_upgrade.engine.home import Home, View
    from hermes_upgrade.passes import install_identity_memory as identity

    root = root_home(tmp_path)
    path = root / "install_id"
    self_link(path)
    for _ in range(2):
        skipped, owed = apply(root, target, PASS, m(), owed_ok=True)
        assert skipped == [False]
        assert [o.kind for o in owed] == ["damaged"] and "H22" in owed[0].message
        assert path.is_symlink() and path.readlink() == Path("install_id")
    # From 0.21.6 the lock is taken before the recheck of an unavailable id (created, as the tag).
    assert (root / ".install_id.lock").exists() is lock
    assert identity.current_id(View(Home(root, None), root / ".upgrade"), target) is None


@pytest.mark.parametrize("target", ["0.21.0", "0.21.6", "1.0.2"])
def test_link_loop_lock_prevents_the_mint(tmp_path, target):
    # HI-06: os.open(".install_id.lock", O_RDWR | O_CREAT) on a looping link raises OSError; the
    # tag returns None, so nothing is minted and the lock link is kept.
    root = root_home(tmp_path)
    lock = root / ".install_id.lock"
    self_link(lock)
    skipped, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert skipped == [False]
    assert [o.kind for o in owed] == ["damaged"] and "H22" in owed[0].message
    assert not (root / "install_id").exists(follow_symlinks=False)
    assert lock.is_symlink() and lock.readlink() == Path(lock.name)


def intent_ops(root: Path) -> list[dict]:
    import json

    records = [json.loads(line) for line in (root / ".upgrade/journal.jsonl").read_text().splitlines()]
    return [op for r in records if r["type"] == "COMMIT_INTENT" for op in r["data"]["operations"]]


@pytest.mark.parametrize("target", ["0.20.4", "0.21.0", "0.21.3", "0.21.6", "1.0.2"])
def test_published_identity_is_verified_before_acknowledgment(tmp_path, target):
    # HI-06 (coordinator ruling): the release rereads the committed id; the pass flags install_id
    # so the engine hashes the published file after its rename and compares it with the staged
    # fingerprint before the operation is acknowledged. The lock file is not flagged (no cost).
    from unittest.mock import patch

    from hermes_upgrade.engine import txn

    root = root_home(tmp_path)
    with patch.object(txn, "sha256_file", wraps=txn.sha256_file) as digest:
        apply(root, target, PASS, m())
    hashed = [Path(call.args[0]) for call in digest.call_args_list]
    assert root / "install_id" in hashed
    assert root / ".install_id.lock" not in hashed
    flags = {Path(op["path"]).name: op.get("verify_published") for op in intent_ops(root)
             if op["kind"] in ("CREATE", "REPLACE")}
    assert flags["install_id"] is True and flags.get(".install_id.lock") is None


def test_identity_that_does_not_match_after_publish_is_not_acknowledged(tmp_path, monkeypatch):
    # The flag's failure side: the published id differs from the staged image (simulated after
    # the rename), so the commit is not acknowledged; recovery cannot complete it as the staged
    # image and rolls it back. No unverified identity is reported as committed.
    import json
    from unittest.mock import Mock

    from hermes_upgrade.engine import txn
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import RecoveryRequiredError, recover

    root = root_home(tmp_path)
    original = txn.forward

    def forward(op, index, **kw):
        result = original(op, index, **kw)
        if Path(op["path"]).name == "install_id":
            Path(op["path"]).write_bytes(b"f" * 32 + b"\n")
        return result

    monkeypatch.setattr(txn, "forward", forward)
    with pytest.raises(RecoveryRequiredError, match="published file does not match"):
        apply(root, "1.0.2", PASS, m())
    monkeypatch.undo()
    records = [json.loads(line) for line in (root / ".upgrade/journal.jsonl").read_text().splitlines()]
    assert not [r for r in records if r["type"] == "TXN_COMMITTED"]
    result = recover(discover(root), rollback=True, reporter=Mock())
    assert result is not None and result.outcome == "rolled-back"
    assert not (root / "install_id").exists()
