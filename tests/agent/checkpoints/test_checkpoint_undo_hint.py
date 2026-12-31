"""A whole-tree /rollback undoes the turn that made (or followed) the checkpoint, never a turn kept before it."""
from unittest.mock import Mock

import pytest

from agent.checkpoints import manager
from agent.checkpoints.undo_hint import checkpoint_taken_at, rollback_rewinds_newest_turn


def test_checkpoint_time_only_queries_valid_commit_hashes(tmp_path, monkeypatch):
    (tmp_path / "HEAD").touch()
    monkeypatch.setattr(manager, "_store_path", lambda: tmp_path)
    git = Mock(return_value=(True, "1700000000", ""))
    monkeypatch.setattr(manager, "_run_git", git)

    assert checkpoint_taken_at(str(tmp_path), "not-a-hash") is None
    git.assert_not_called()
    assert checkpoint_taken_at(str(tmp_path), "abcdef1") == (1700000000.0, False)


@pytest.mark.parametrize("kind", ["model_switch", "personality_switch"])
def test_switch_after_kept_turn_does_not_trigger_rewind(kind):
    kept = [{"role": "user", "timestamp": 1700000000}, {"role": "assistant", "timestamp": 1700000001}]
    notice = {"role": "user", "display_kind": kind}
    taken = (1700000002.0, True)
    # Live markers lack a timestamp; reloaded ones may be newer than the checkpoint.
    for marker in (notice, {**notice, "timestamp": 1700000003}):
        assert not rollback_rewinds_newest_turn([*kept, marker], [0], taken)


def test_the_exact_take_time_separates_the_turn_that_made_the_checkpoint_from_one_kept_before_it():
    """All within one git second: the kept turn ended at T+0.2, the snapshot was taken at T+0.5, and the
    turn that took it wrote its tool rows at T+0.7."""
    kept = [{"role": "user", "timestamp": 1700000000.1}, {"role": "assistant", "timestamp": 1700000000.2}]
    maker = [{"role": "user", "timestamp": 1700000000.3}, {"role": "tool", "timestamp": 1700000000.7}]
    taken = (1700000000.5, True)
    assert rollback_rewinds_newest_turn(kept, [0], taken) is False
    assert rollback_rewinds_newest_turn(maker, [0], taken) is True
    # An older build's snapshot records only its second: inside it, the turn is ambiguous and kept.
    assert rollback_rewinds_newest_turn(kept, [0], (1700000000.0, False)) is False
    assert rollback_rewinds_newest_turn(kept, [0], (1699999999.0, False)) is True
