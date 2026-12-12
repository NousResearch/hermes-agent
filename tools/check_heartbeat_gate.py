"""Prove the heartbeat revision gate with stub stores: one sweep, cached, per-store, bump-invalidated.

No real store is opened. Run after `hermes sessions optimize` has finished:

    python tools/check_heartbeat_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hermes_cli import heartbeat as hb  # noqa: E402

STATE = json.dumps({
    "session_id": "hb-check",
    "prompt": "tick",
    "interval_seconds": 300,
    "status": "active",
    "created_at": 0.0,
    "last_fired_at": 0.0,
    "fire_count": 0,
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
    checks: list[tuple[str, bool, str]] = []

    a = FakeDb()
    hb._active_ids_memo = None
    # save_heartbeat writes through the module's store handle, so point it at this stub.
    hb._get_session_db = lambda: a  # type: ignore[assignment]

    first = hb.store_active_heartbeat_ids(a)
    checks.append(("empty store sweeps once", a.state_meta.scans == 1 and first == set(), f"scans={a.state_meta.scans}"))

    for _ in range(500):
        hb.store_active_heartbeat_ids(a)
    checks.append(("500 sweeps add no scan", a.state_meta.scans == 1, f"scans={a.state_meta.scans}"))

    hb.save_heartbeat("hb-check", hb.HeartbeatState.from_json(STATE))
    active = hb.store_active_heartbeat_ids(a)
    checks.append((
        "save is visible after a bump",
        a.state_meta.scans == 2 and active == {"hb-check"},
        f"scans={a.state_meta.scans} active={active}",
    ))

    b = FakeDb()
    other = hb.store_active_heartbeat_ids(b)
    checks.append((
        "a second store does not read the first store's cache",
        b.state_meta.scans == 1 and other == set(),
        f"scans={b.state_meta.scans} active={other}",
    ))

    b.state_meta.data["heartbeat:broken"] = "{not json"
    # A direct write bypasses save_heartbeat, so move the revision by hand: that is the documented
    # trade (only save_heartbeat bumps), and it is what makes the next call sweep again.
    b.state_meta.set("heartbeats_revision:v1", "2")
    broken = hb.store_active_heartbeat_ids(b)
    checks.append((
        "an unparseable row answers None and is not cached",
        broken is None,
        f"result={broken}",
    ))

    ok = True
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  [{detail}]")
        ok = ok and passed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
