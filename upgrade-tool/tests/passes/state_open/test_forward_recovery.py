"""Crash/recovery on each forward target's staged writes."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from test_0_23_6 import OWNED as RUNG34
from test_1_0_0 import OWNED as RUNG35
from test_moved import migration
from test_review_regressions import Store
from test_state_open import ENGINE, execute

from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover


@pytest.mark.parametrize(
    "before,after,owned",
    [
        ("0.23.5", "0.23.6", RUNG34),
        ("0.23.6", "1.0.0", RUNG35),
        ("1.0.0", "1.0.1", None),
        ("1.0.1", "1.0.2", None),
    ],
)
def test_forward_commit_recovery(tmp_path: Path, before: str, after: str, owned) -> None:
    lineage = "fresh-" + before
    root = harness.stage(lineage, before, tmp_path)
    if owned is None:
        # Healthy patch-release input is a no-op. Exercise recovery on real work
        # both patches still perform: recreating a missing declared index.
        Store(root / "state.db").execute("DROP INDEX idx_sessions_project_id")
        owned = [harness.Owned("state.db", objects=["idx_sessions_project_id"])]
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from test_moved import migration,execute; "
            "execute(Path(sys.argv[1]),migration(*sys.argv[2:]))",
            str(root),
            before,
            after,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    assert execute(root, migration(before, after)) == [True]
