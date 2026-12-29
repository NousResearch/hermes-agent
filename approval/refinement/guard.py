"""Per-profile history for bounded background skill patches.

Hold locked() from the pending queue check through publication/removal. A batch
costs one attempt on each distinct canonical root, regardless of skill aliases.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import time

from approval import write_approval as wa
from hermes_constants import get_hermes_home
from tools.skill_usage import skill_file_lock
from utils import atomic_json_write
from utils.files import read_regular_text

_COOLDOWN = 24 * 60 * 60
_WINDOW = 7 * _COOLDOWN
_LIMIT = 3
_FINAL = {"applied", "rejected"}


def _path() -> Path:
    return get_hermes_home() / "pending" / "refinement_guard.json"


def locked():
    return skill_file_lock(_path().with_name(".refinement_guard.lock"))


@dataclass(frozen=True)
class _Receipt:
    roots: list[str]
    fingerprint: str
    staged_at: float
    updated_at: float
    outcome: str
    failures: list[float]

    def __post_init__(self) -> None:
        if not isinstance(self.roots, list) or not self.roots or not all(
            isinstance(root, str) and Path(root).is_absolute() for root in self.roots
        ) or self.roots != sorted(set(self.roots)):
            raise ValueError("invalid skill roots")
        if not re.fullmatch(r"[a-f0-9]{64}", self.fingerprint) or self.outcome not in _FINAL | {"staged", "failed"}:
            raise ValueError("invalid fingerprint or outcome")
        if not isinstance(self.failures, list):
            raise ValueError("invalid failure history")
        if self.outcome == "staged" and (self.failures or self.staged_at != self.updated_at):
            raise ValueError("inconsistent staging history")
        if self.outcome == "failed" and self.failures[-1:] != [self.updated_at]:
            raise ValueError("inconsistent failure history")
        for stamp in (self.staged_at, self.updated_at, *self.failures):
            if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
                raise ValueError("invalid timestamp")


def _load(now: float) -> dict[str, _Receipt]:
    path = _path()
    try:
        data = json.loads(read_regular_text(path))
        if not isinstance(data, dict) or data.get("schema_version") != 2 or not isinstance(data.get("candidates"), dict):
            raise ValueError("invalid schema")
        history = {}
        for key, row in data["candidates"].items():
            if not re.fullmatch(r"[a-f0-9]{32}", key):
                raise ValueError("invalid candidate id")
            receipt = _Receipt(**row)
            # Pending approval may legitimately outlive the rate-limit window.
            if (receipt.updated_at > now - _WINDOW or
                    (receipt.outcome not in _FINAL and wa._pending_path(wa.SKILLS, key[:8]).exists())):
                history[key] = receipt
        return history
    except FileNotFoundError:
        return {}
    except (OSError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise RuntimeError(f"Invalid refinement loop guard at {path}: {exc}") from exc


def _matching(history: dict[str, _Receipt], candidate: dict) -> _Receipt:
    receipt = history.get(candidate["id"])
    if (not receipt or receipt.outcome in _FINAL or receipt.roots != candidate["roots"]
            or receipt.fingerprint != candidate["fingerprint"]):
        raise ValueError("No matching pending refinement in the loop guard.")
    return receipt


def check_stage(candidate: dict) -> None:
    now = time()
    history = _load(now)
    # The guard holds the original roots even when a pending file is damaged.
    roots = set(candidate["roots"])
    for key, entry in history.items():
        if (entry.outcome not in _FINAL and roots.intersection(entry.roots)
                and wa._pending_path(wa.SKILLS, key[:8]).exists()):
            raise ValueError(f"Already has an active refinement candidate ({key[:8]}).")
    receipts = history.values()
    if any(r.fingerprint == candidate["fingerprint"] and r.staged_at > now - _WINDOW for r in receipts):
        raise ValueError("Duplicate refinement candidate blocked within seven days.")
    for root in candidate["roots"]:
        rows = [r for r in receipts if root in r.roots]
        if sum(r.staged_at > now - _WINDOW for r in rows) >= _LIMIT:
            raise ValueError(f"Refinement attempt limit reached for {root} ({_LIMIT} per seven days).")
        if any(r.outcome in {"rejected", "failed"} and r.updated_at > now - _COOLDOWN for r in rows):
            raise ValueError(f"Refinement cooldown active for {root} after rejection or failure (24 hours).")


def check_apply(candidate: dict) -> None:
    now = time()
    history = _load(now)
    current = _matching(history, candidate)
    if current.outcome == "failed" and current.updated_at > now - _COOLDOWN:
        raise ValueError("Refinement apply cooldown active for 24 hours after failure.")
    for root in current.roots:
        if sum(t > now - _WINDOW for r in history.values() if root in r.roots for t in r.failures) >= _LIMIT:
            raise ValueError(f"Refinement apply attempt limit reached for {root} ({_LIMIT} per seven days).")


def reject(pending_id: str) -> None:
    # Do not trust even the candidate ID when discarding damaged pending data.
    # Completed writes can still have a pending file if cleanup was interrupted.
    now = time()
    history = _load(now)
    for key, receipt in history.items():
        if key[:8] == pending_id and receipt.outcome not in _FINAL:
            history[key] = replace(receipt, updated_at=now, outcome="rejected")
            _save(history)
            return


def record(candidate: dict, outcome: str) -> None:
    now = time()
    history = _load(now)
    key = candidate.get("id")
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("Invalid refinement candidate id.")
    if outcome == "staged":
        if key in history:
            raise ValueError("Duplicate refinement candidate id.")
        history[key] = _Receipt(candidate["roots"], candidate["fingerprint"], now, now, outcome, [])
    else:
        receipt = _matching(history, candidate)
        failures = [stamp for stamp in receipt.failures if stamp > now - _WINDOW]
        if outcome == "failed":
            failures.append(now)
        history[key] = replace(receipt, updated_at=now, outcome=outcome, failures=failures)
    _save(history)


def _save(history: dict[str, _Receipt]) -> None:
    data = {"schema_version": 2, "candidates": {k: asdict(v) for k, v in history.items()}}
    try:
        atomic_json_write(_path(), data, mode=0o600)
    except OSError as exc:
        raise RuntimeError(f"Could not update refinement loop guard: {exc}") from exc
