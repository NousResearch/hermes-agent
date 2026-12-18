"""Durable peer-wake budget on a real disposable profile store: survives owner rebuilds, never charges refusals,
and stays exact under concurrent reservers in separate processes."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from agent.subagents import peer_budget

REPO = Path(__file__).resolve().parents[3]


def _owner(profile: Path, session_id: str = "sess-owner") -> SimpleNamespace:
    # A fresh object each call: the shape a rebuilt AIAgent presents (same session, same profile store).
    return SimpleNamespace(session_id=session_id, _session_db=SimpleNamespace(db_path=profile / "state.db"))


def test_budget_survives_owner_rebuild_and_refusals_cost_nothing(tmp_path):
    first = _owner(tmp_path)
    refused = peer_budget.reserve(first, "sa-target", 2)
    assert refused is not None and peer_budget.finish(refused, admitted=False)
    assert peer_budget.used(first, "sa-target") == 0  # a refused wake is never charged

    for _ in range(2):
        held = peer_budget.reserve(first, "sa-target", 2)
        assert held is not None and peer_budget.finish(held, admitted=True)
    assert not peer_budget.finish(held, admitted=True)  # settling twice changes nothing
    assert peer_budget.used(first, "sa-target") == 2
    rotated = _owner(tmp_path, "compressed")
    rotated._session_db.get_compression_lineage = lambda sid: [first.session_id, sid]
    assert peer_budget.used(rotated, "sa-target") == 2
    assert peer_budget.reserve(rotated, "sa-target", 2) is None

    rebuilt = _owner(tmp_path)  # owner reconstructed: new object, same durable session
    assert peer_budget.reserve(rebuilt, "sa-target", 2) is None
    assert peer_budget.reserve(rebuilt, "sa-target", 3) is not None  # a raised limit applies at once
    assert peer_budget.reserve(rebuilt, "sa-other", 2) is not None  # per target
    assert peer_budget.reserve(_owner(tmp_path, "sess-other"), "sa-target", 2) is not None  # per owner session
    assert peer_budget.reserve(_owner(tmp_path / "profile-b"), "sa-target", 2) is not None  # per profile
    assert peer_budget.reserve(rebuilt, "sa-target", 0) is None

    lapsed = peer_budget.reserve(_owner(tmp_path, "sess-lease"), "sa-target", 1, lease_seconds=0)
    assert lapsed is not None  # a dead reserver's lapsed hold does not pin the budget...
    assert peer_budget.reserve(_owner(tmp_path, "sess-lease"), "sa-target", 1) is not None
    assert peer_budget.finish(lapsed, admitted=True)  # ...but a late admitted finish is still charged
    assert peer_budget.used(_owner(tmp_path, "sess-lease"), "sa-target") == 1


_RACER = """
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
from agent.subagents import peer_budget
profile, go = Path(sys.argv[1]), float(sys.argv[2])
owner = SimpleNamespace(session_id="sess-race", _session_db=SimpleNamespace(db_path=profile / "state.db"))
while time.time() < go:
    time.sleep(0.001)
held = peer_budget.reserve(owner, "sa-target", 3)
if held is not None:
    time.sleep(2.0)  # hold across the other racers' reserves
    peer_budget.finish(held, admitted=sys.argv[3] == "admit")
print(json.dumps(held is not None))
"""


def _race(profile: Path, mode: str, n: int = 8) -> int:
    import time
    go = str(time.time() + 3.0)
    procs = [subprocess.Popen([sys.executable, "-c", _RACER, str(profile), go, mode], cwd=REPO,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                              text=True, encoding="utf-8") for _ in range(n)]
    wins = 0
    for proc in procs:
        out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, err
        wins += json.loads(out.strip().splitlines()[-1])
    return wins


def test_concurrent_processes_never_overshoot_and_refunds_reopen(tmp_path):
    owner = _owner(tmp_path, "sess-race")
    assert _race(tmp_path, "refuse") == 3  # exactly the limit is held at once across processes
    assert peer_budget.used(owner, "sa-target") == 0  # every refused hold was refunded
    assert _race(tmp_path, "admit") == 3
    assert peer_budget.used(owner, "sa-target") == 3
    assert _race(tmp_path, "admit") == 0  # spent, durably, for every later process
