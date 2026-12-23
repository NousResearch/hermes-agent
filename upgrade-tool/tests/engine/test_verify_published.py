"""The per-operation 'verify after publish' flag (HI-06, coordinator ruling).

The commit trusts a verified stage and its atomic rename; only a flagged operation has its final
path hashed after the rename and compared with the staged fingerprint before it is acknowledged.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from driver import Reporter

from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import RecoveryRequiredError, recover, run


def migration(*, flag: bool = True, discard: bool = False) -> Migration:
    def apply(c):
        c.home.write_bytes("flagged", b"identity\n")
        c.home.write_bytes("plain", b"plain\n")
        if flag:
            c.home.verify_published("flagged")
        if discard:
            c.home.discard("flagged")

    return Migration("0.21.0", "0.21.1", (Step("w", "w", "root", lambda c: True, apply),))


def records(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / ".upgrade/journal.jsonl").read_text().splitlines()]


def operations(root: Path) -> list[dict]:
    (intent,) = [r["data"] for r in records(root) if r["type"] == "COMMIT_INTENT"]
    return intent["operations"]


def test_flagged_published_file_is_hashed_and_others_are_not(tmp_path):
    with patch.object(txn, "sha256_file", wraps=txn.sha256_file) as digest:
        run(discover(tmp_path), [migration()], reporter=Reporter(), evidence=None)
    hashed = [Path(call.args[0]) for call in digest.call_args_list]
    assert tmp_path / "flagged" in hashed  # the published file itself, not only its stage
    assert tmp_path / "plain" not in hashed  # no re-hash cost for an unflagged operation
    flags = {Path(op["path"]).name: op.get("verify_published") for op in operations(tmp_path)}
    assert flags == {"flagged": True, "plain": None}
    assert (tmp_path / "flagged").read_bytes() == b"identity\n"


def test_mismatch_after_publish_is_not_acknowledged(tmp_path, monkeypatch):
    original = txn.forward

    def forward(op, index, **kw):
        result = original(op, index, **kw)
        if Path(op["path"]).name == "flagged":
            Path(op["path"]).write_bytes(b"something else\n")  # what the rename left differs
        return result

    monkeypatch.setattr(txn, "forward", forward)
    with pytest.raises(RecoveryRequiredError, match="published file does not match its staged image"):
        run(discover(tmp_path), [migration()], reporter=Reporter(), evidence=None)
    monkeypatch.undo()
    ops = operations(tmp_path)
    index = next(i for i, op in enumerate(ops) if Path(op["path"]).name == "flagged")
    done = {r["data"]["index"] for r in records(tmp_path) if r["type"] == "OP_DONE"}
    assert index not in done
    assert not [r for r in records(tmp_path) if r["type"] == "TXN_COMMITTED"]
    # The unacknowledged file cannot be completed as the staged image; recovery rolls it back.
    with pytest.raises(UpgradeError):
        recover(discover(tmp_path), reporter=Reporter())
    result = recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert result is not None and result.outcome == "rolled-back"
    assert not (tmp_path / "flagged").exists() and not (tmp_path / "plain").exists()


def test_unflagged_mismatch_is_not_checked_on_the_normal_path(tmp_path, monkeypatch):
    # The control: the cost ruling keeps every other operation on the staged fingerprint.
    original = txn.forward

    def forward(op, index, **kw):
        result = original(op, index, **kw)
        if Path(op["path"]).name == "flagged":
            Path(op["path"]).write_bytes(b"something else\n")
        return result

    monkeypatch.setattr(txn, "forward", forward)
    run(discover(tmp_path), [migration(flag=False)], reporter=Reporter(), evidence=None)
    assert [r for r in records(tmp_path) if r["type"] == "TXN_COMMITTED"]


def test_discard_drops_the_flag(tmp_path):
    run(discover(tmp_path), [migration(discard=True)], reporter=Reporter(), evidence=None)
    assert [Path(op["path"]).name for op in operations(tmp_path)] == ["plain"]


def test_only_a_staged_file_can_be_flagged(tmp_path):
    (tmp_path / "existing").write_text("x")
    (tmp_path / "folder").mkdir()
    seen = []

    def apply(c):
        for rel in ("existing", "folder", "missing"):
            with pytest.raises(UpgradeError, match="not a staged file"):
                c.home.verify_published(rel)
            seen.append(rel)

    run(discover(tmp_path), [Migration("0.21.0", "0.21.1", (Step("w", "w", "root", lambda c: True, apply),))],
        reporter=Reporter(), evidence=None)
    assert seen == ["existing", "folder", "missing"]
