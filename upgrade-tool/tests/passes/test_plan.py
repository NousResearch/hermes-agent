"""The executable plan is a byte-for-byte build of the normative tables."""

import subprocess
import sys
from pathlib import Path

from hermes_upgrade import RELEASES
from hermes_upgrade.passes import plan


def test_generated(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "plan.py"
    subprocess.run([sys.executable, root / "docs/catalogue/gen_plan.py", "--output", output], check=True)
    assert output.read_bytes() == Path(plan.__file__).read_bytes()


def test_sequences() -> None:
    assert tuple(plan.PLANS) == RELEASES[1:]
    assert set(plan.PASSES) == {name for passes in plan.PLANS.values() for name in passes}
    phased = {
        (s.routine, s.since)
        for passes in plan.PLANS.values()
        for slots in passes.values()
        for s in slots
        if s.phase
    }
    for target, passes in plan.PLANS.items():
        owners = {}
        for name, slots in passes.items():
            assert slots and len(set(slots)) == len(slots)
            assert plan.PASSES[name].scope in ("each-home", "root")
            assert plan.PASSES[name].datum_kind in ("fixed", "family", "tree")
            assert plan.PASSES[name].datum
            for slot in slots:
                assert owners.setdefault(slot.routine, name) == name
                assert RELEASES.index(slot.since) <= RELEASES.index(target)
                siblings = [s for s in slots if s.routine == slot.routine]
                assert all(s.since == slot.since for s in siblings)
                if len(siblings) > 1 or (slot.routine, slot.since) in phased:
                    assert slot.phase
