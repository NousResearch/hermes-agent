"""Prove the `loops_revision` gate with a stub store: one scan, then cached, invalidated by a bump.

No real store is opened, so this cannot touch the live database. The DB-level cost of the scan this
replaces is measured separately (tools/bench_idle_wakeup.py, read-only).

    python tools/check_loops_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hermes_cli import loops as loops_mod  # noqa: E402

LOOP_JSON = json.dumps({
    "session_id": "gate-check-session",
    "prompt": "gate check",
    "interval_seconds": 300,
    "status": "active",
    "created_at": 0.0,
    "next_due_at": 9_999_999_999.0,
    "tick_count": 0,
})


class FakeMeta:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.scans = 0

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value: str) -> None:
        self.data[key] = value

    def list_prefix(self, prefix: str):
        self.scans += 1
        return [SimpleNamespace(key=k, value=v) for k, v in self.data.items() if k.startswith(prefix)]


class FakeDb:
    def __init__(self) -> None:
        self.state_meta = FakeMeta()


def main() -> int:
    db = FakeDb()
    loops_mod._get_session_db = lambda: db  # type: ignore[assignment]
    loops_mod._active_loops_memo = None

    checks: list[tuple[str, bool, str]] = []

    rows = loops_mod.list_active_loops()
    checks.append(("empty store scans once", db.state_meta.scans == 1 and rows == [], f"scans={db.state_meta.scans} rows={rows}"))

    for _ in range(500):
        loops_mod.list_active_loops()
    checks.append(("500 idle ticks add no scan", db.state_meta.scans == 1, f"scans={db.state_meta.scans}"))

    loops_mod.save_loop("gate-check-session", loops_mod.LoopState.from_json(LOOP_JSON))
    rows = loops_mod.list_active_loops()
    ids = [sid for sid, _ in rows]
    checks.append((
        "save is visible after a bump",
        db.state_meta.scans == 2 and ids == ["gate-check-session"],
        f"scans={db.state_meta.scans} ids={ids}",
    ))

    for _ in range(500):
        loops_mod.list_active_loops()
    checks.append(("cache holds while nothing writes", db.state_meta.scans == 2, f"scans={db.state_meta.scans}"))

    loops_mod.clear_loop("gate-check-session")
    rows = loops_mod.list_active_loops()
    checks.append((
        "clear is visible after a bump",
        db.state_meta.scans == 3 and rows == [],
        f"scans={db.state_meta.scans} rows={rows}",
    ))

    # A write that bypasses loops.py must NOT be picked up: the gate trades that for the scan cost.
    db.state_meta.data["loop:foreign"] = LOOP_JSON
    rows = loops_mod.list_active_loops()
    checks.append((
        "unbumped foreign write stays unseen (documented)",
        db.state_meta.scans == 3 and rows == [],
        f"scans={db.state_meta.scans} rows={rows}",
    ))
    loops_mod._bump_revision(db)
    rows = loops_mod.list_active_loops()
    checks.append((
        "bump after a foreign write reveals it",
        db.state_meta.scans == 4 and [sid for sid, _ in rows] == ["foreign"],
        f"scans={db.state_meta.scans} ids={[sid for sid, _ in rows]}",
    ))

    # store_has_active_loop: the idle gate the wakeup watcher calls before list_active_loops.
    c = FakeDb()
    loops_mod._has_active_loop_memo = None
    checks.append((
        "has_active_loop: false on an empty store",
        loops_mod.store_has_active_loop(c) is False and c.state_meta.scans == 1,
        f"scans={c.state_meta.scans}",
    ))
    for _ in range(500):
        loops_mod.store_has_active_loop(c)
    checks.append(("has_active_loop: 500 calls add no scan", c.state_meta.scans == 1, f"scans={c.state_meta.scans}"))

    # save_loop writes through the module's store handle, so point it at THIS stub before saving.
    loops_mod._get_session_db = lambda: c  # type: ignore[assignment]
    loops_mod.save_loop("has-check", loops_mod.LoopState.from_json(LOOP_JSON))
    checks.append((
        "has_active_loop: a save is seen after the bump",
        loops_mod.store_has_active_loop(c) is True,
        "",
    ))

    d = FakeDb()
    d.state_meta.data["loop:broken"] = "{not json"
    checks.append((
        "has_active_loop: an unparseable row keeps the caller's full scan",
        loops_mod.store_has_active_loop(d) is True and loops_mod.store_has_active_loop(d) is True
        and d.state_meta.scans == 2,
        f"scans={d.state_meta.scans}",
    ))

    ok = True
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  [{detail}]")
        ok = ok and passed
    print(f"\nscans for 1,000+ idle ticks: {db.state_meta.scans} (a scan per tick would be 1,004)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
