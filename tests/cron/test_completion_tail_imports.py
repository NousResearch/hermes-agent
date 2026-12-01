"""A finished cron run is recorded even when the tree moved under the process.

Why: the completion tail (bookkeeping, ledger, incident, failure copy) runs minutes after a job
began. A restart-safe worker or gateway that spans an in-place ``hermes update`` resolves a
first-time import there against the NEW file on disk while its cached siblings are OLD ->
``ImportError: cannot import name ...``; the job's output is written but never recorded or
delivered. ``import cron`` loads the tail's modules so the whole path stays on one generation.

The run happens in a fresh interpreter (this process's ``sys.modules`` already holds whatever
other tests imported). Once the job body returns, any import of a not-yet-loaded module from this
tree raises, the way a moved tree fails.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

_RUN = r"""
import importlib.machinery, json, os, sys
repo, home, fail = sys.argv[1], sys.argv[2], sys.argv[3] == "fail"
os.environ["HERMES_HOME"] = home
os.makedirs(os.path.join(home, "scripts"), exist_ok=True)
with open(os.path.join(home, "scripts", "job.py"), "w") as f:
    f.write("print('report body')\n" + ("raise SystemExit(3)\n" if fail else ""))
import cron
import cron.scheduler as sched
from cron.executions import create_execution, get_execution
from cron.jobs import create_job, get_job

moved, armed = [], [False]

class TreeMoved:
    def find_spec(self, name, path=None, target=None):
        if not armed[0] or name in sys.modules:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and (spec.origin or "").startswith(repo):
            moved.append(name)
            raise ImportError(f"cannot import name 'added_by_update' ({name} changed on disk)")
        return None

sys.meta_path.insert(0, TreeMoved())
real_run_job = sched.run_job
def run_job_then_move_tree(*args, **kwargs):
    try:
        return real_run_job(*args, **kwargs)
    finally:
        armed[0] = True
sched.run_job = run_job_then_move_tree

job = create_job(None, "30m", name="weekly", script="job.py", no_agent=True, deliver="local")
execution = create_execution(job["id"], source="direct")
os.environ["_HERMES_CRON_EXTERNAL_WORKER"] = execution["id"]
processed = sched.run_one_job(dict(get_job(job["id"]), execution_id=execution["id"]))
armed[0] = False
print(json.dumps({"processed": processed, "last_status": get_job(job["id"]).get("last_status"),
                  "ledger": get_execution(execution["id"])["status"], "moved": sorted(set(moved))}))
"""


@pytest.mark.parametrize(("mode", "last_status", "ledger"), [("ok", "ok", "completed"), ("fail", "error", "failed")])
def test_finished_run_is_recorded_when_the_tree_moves_after_the_body(tmp_path, mode, last_status, ledger):
    proc = subprocess.run(
        [sys.executable, "-c", _RUN, str(_REPO), str(tmp_path / "home"), mode],
        capture_output=True, text=True, timeout=180, cwd=_REPO, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (result["processed"], result["last_status"], result["ledger"]) == (True, last_status, ledger), result
