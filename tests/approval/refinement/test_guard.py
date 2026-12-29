"""Window, identity and retention guarantees shared by flat and batched skill patches."""

import json

import pytest

from approval import write_approval as wa
from approval.refinement import guard

_DAY = 86_400


def _candidate(number, *roots):
    return {"id": f"{number:08x}" * 4, "fingerprint": f"{number:064x}", "roots": sorted(map(str, roots))}


def test_limits_follow_each_batch_root_but_leave_unrelated_skills_alone(tmp_path, monkeypatch):
    a, b, other = tmp_path / "a", tmp_path / "b", tmp_path / "other"
    now = 10 * _DAY
    monkeypatch.setattr(guard, "time", lambda: now)
    with guard.locked():
        first = _candidate(1, a, b)
        guard.record(first, "staged")
        guard.reject(first["id"][:8])
        with pytest.raises(ValueError, match="cooldown"):
            guard.check_stage(_candidate(2, b))
        guard.check_stage(_candidate(3, other))
        now += _DAY
        with pytest.raises(ValueError, match="Duplicate"):
            guard.check_stage({**first, "id": "f" * 32})
        for n in (2, 3):
            flat = _candidate(n, b)
            guard.check_stage(flat)
            guard.record(flat, "staged")
            guard.record(flat, "applied")
        with pytest.raises(ValueError, match="attempt limit"):
            guard.check_stage(_candidate(4, a, b))
        guard.check_stage(_candidate(4, a))
        now += 6 * _DAY
        guard.check_stage(first)


def test_approval_requires_matching_stage_even_after_history_pruning(tmp_path, monkeypatch):
    now = 10 * _DAY
    monkeypatch.setattr(guard, "time", lambda: now)
    candidate = _candidate(1, tmp_path / "skill")
    with guard.locked():
        with pytest.raises(ValueError, match="No matching"):
            guard.check_apply(candidate)
        guard.record(candidate, "staged")
        pending = wa._pending_path(wa.SKILLS, candidate["id"][:8])
        pending.parent.mkdir(exist_ok=True)
        pending.touch()
        now += 8 * _DAY
        guard.record(_candidate(2, tmp_path / "other"), "staged")
        for change in ({"roots": [str(tmp_path)]}, {"fingerprint": "f" * 64}):
            with pytest.raises(ValueError, match="No matching"):
                guard.check_apply({**candidate, **change})
        guard.reject("00000002")
        guard.check_apply(candidate)
        for _ in range(3):
            guard.check_apply(candidate)
            guard.record(candidate, "failed")
            with pytest.raises(ValueError, match="cooldown"):
                guard.check_apply(candidate)
            now += _DAY
        with pytest.raises(ValueError, match="attempt limit"):
            guard.check_apply(candidate)
        now += 4 * _DAY
        guard.check_apply(candidate)
        guard.record(candidate, "applied")
        guard.reject(candidate["id"][:8])
        with pytest.raises(ValueError, match="No matching"):
            guard.check_apply(candidate)
        guard.check_stage(_candidate(3, tmp_path / "skill"))


@pytest.mark.parametrize("damage", [{"staged_at": True}, {"failures": ["bad"]}, {"outcome": "unknown"}, {"roots": []}])
def test_corruption_never_resets_attempts(hermes_home, damage):
    candidate = _candidate(1, hermes_home / "skills" / "test")
    path = hermes_home / "pending" / "refinement_guard.json"
    with guard.locked():
        guard.record(candidate, "staged")
        history = json.loads(path.read_text(encoding="utf-8"))
        history["candidates"][candidate["id"]].update(damage)
        path.write_text(json.dumps(history), encoding="utf-8")
        with pytest.raises(RuntimeError, match="loop guard"):
            guard.check_stage(candidate)
        with pytest.raises(RuntimeError, match="loop guard"):
            guard.check_apply(candidate)
