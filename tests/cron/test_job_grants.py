"""A person can allow one cron job to run one exact command unattended (``hermes cron grants``).

A trial run (``hermes cron rehearse``) and real ticks, each in a subprocess through the owner
execution seam with a scripted model calling ``terminal``, under the default
``approvals.cron_mode: deny``; grants are written through the real CLI."""
import json
import subprocess
import sys
from pathlib import Path

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.child_env import hermes_child_env

_REPO = Path(__file__).resolve().parents[2]

_TICK = '''
from cron import scheduler, scheduler_authority
from cron.jobs import update_job
from hermes_time import now
from datetime import timedelta
from tests.cron.conftest import owner_execution_runner
scheduler_authority.run_canonical_job = owner_execution_runner()
update_job("probe", {"next_run_at": (now() - timedelta(minutes=1)).isoformat()})
scheduler.tick(verbose=False, sync=True)
'''

_REHEARSE = '''
import json, uuid
from argparse import Namespace
from cron import scheduler_authority
from tests.cron.conftest import owner_execution_runner
_owner_run = owner_execution_runner()
def _admitted_run(job, *, extra_prompt=None, cancel_event=None, execution_id=None):
    # Leave the admission journal run_canonical_job writes before submitting to the owner.
    request_id = execution_id or job.setdefault("execution_id", uuid.uuid4().hex)
    journal = scheduler_authority.journal_path(job["id"], request_id)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({"params": {"job_id": job["id"], "request_id": request_id,
                                              "extra_prompt": extra_prompt}, "receipt": None}))
    return _owner_run(job, extra_prompt=extra_prompt, cancel_event=cancel_event, execution_id=execution_id)
scheduler_authority.run_canonical_job = _admitted_run
from hermes_cli.cron import cron_rehearse
raise SystemExit(cron_rehearse(Namespace(job_id="probe")))
'''

# Gateway receipt recovery afterwards, against an owner that holds no admission for the id.
_RECONCILE = '''
import contextlib
from cron import scheduler_authority
from hermes_cli import gateway_client
class _Owner:
    async def rpc(self, method, **params):
        assert method == "cron.recover", method
        return {"status": "missing"}
@contextlib.asynccontextmanager
async def _connect():
    yield _Owner()
gateway_client.connect_gateway = _connect
scheduler_authority.reconcile_pending()
'''


def _child_env(home: Path) -> dict:
    env = hermes_child_env(lambda k: not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN")))
    env.update(HERMES_HOME=str(home), PYTHONPATH=str(_REPO))
    return env


def _run(home: Path, *argv: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
    result = subprocess.run([sys.executable, *argv], env=_child_env(home), stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode in ok, result.stdout + result.stderr
    return result


def _fire(srv: FakeLLMServer, home: Path, *commands: str, script: str = _TICK) -> list[str]:
    """One run whose model runs *commands*; returns each terminal result as the model saw it."""
    srv.reset()
    srv.push(*[ToolCall("terminal", {"command": c}) for c in commands], Text("done"))
    # A trial run whose every command was refused reports a failed run (exit 1) and lists them.
    _run(home, "-c", script, ok=(0, 1) if script == _REHEARSE else (0,))
    tool_results = [m["content"] for m in srv.main_requests()[-1]["messages"] if m.get("role") == "tool"]
    assert len(tool_results) == len(commands), tool_results
    return tool_results


def _cli(home: Path, *args: str) -> str:
    return _run(home, "-m", "hermes_cli.main", "cron", *args).stdout


def _allow(home: Path, command: str) -> None:
    """Allow *command* by the stable id ``hermes cron grants`` lists it under."""
    listed = [line.strip() for line in _cli(home, "grants", "probe").splitlines()]
    (refusal,) = [line[1:].split("] ", 1)[0] for line in listed if line.startswith("[") and line.endswith(f"] {command}")]
    assert "Allowed [" in _cli(home, "grants", "probe", "--allow", refusal)


def test_a_rehearsed_and_granted_command_runs_unattended_only_for_its_job_version_and_until_revoked(tmp_path):
    home = tmp_path / "home"
    (tmp_path / "note.txt").write_text("hello from the note\n")
    (tmp_path / "other.txt").write_text("not granted\n")
    read_note = f"sh -c 'cat {tmp_path / 'note.txt'}'"
    read_other = f"sh -c 'cat {tmp_path / 'other.txt'}'"
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url)
        (home / "cron").mkdir()
        (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
            "id": "probe", "name": "note reader", "prompt": "read the note",
            "schedule": {"kind": "interval", "minutes": 240},
            "next_run_at": None, "enabled": False, "state": "paused", "deliver": "local",
            "repeat": {"times": None, "completed": 0}}]}))
        jobs_file = home / "cron" / "jobs.json"

        # A trial run of the paused job under the default policy: the read is refused and listed
        # for review, and the job is still paused with nothing scheduled.
        (refused,) = _fire(srv, home, read_note, script=_REHEARSE)
        assert "BLOCKED" in refused and "hello from the note" not in refused
        _run(home, "-c", _RECONCILE)
        (job,) = json.loads(jobs_file.read_text())["jobs"]
        assert job["enabled"] is False and job["state"] == "paused" and job["next_run_at"] is None
        assert job.get("last_run_at") is None and job.get("last_status") is None, job
        assert not list((home / "cron" / "admissions").glob("*.json"))
        assert "No cron execution attempts recorded." in _cli(home, "runs", "probe")
        assert read_note in _cli(home, "grants", "probe")
        _allow(home, read_note)
        _cli(home, "resume", "probe")

        # The next fire reads exactly that resource; another target still needs review.
        granted, other = _fire(srv, home, read_note, read_other)
        assert "hello from the note" in granted
        assert "BLOCKED" in other and "not granted" not in other
        assert read_other in _cli(home, "grants", "probe")

        # A stricter global rule wins over the grant.
        config = home / "config.yaml"
        base_config = config.read_text()
        config.write_text(base_config + "approvals:\n  deny:\n    - \"*note.txt*\"\n")
        (denied,) = _fire(srv, home, read_note)
        assert "approvals.deny" in denied and "hello from the note" not in denied
        config.write_text(base_config)

        # Revoking takes effect before the next fire.
        assert "Revoked 1" in _cli(home, "grants", "probe", "--revoke", "all")
        (revoked,) = _fire(srv, home, read_note)
        assert "BLOCKED" in revoked and "hello from the note" not in revoked

        # Editing the job voids a grant made for its previous version.
        _allow(home, read_note)
        _cli(home, "edit", "probe", "--prompt", "read the note and summarise it")
        assert "no longer applies" in _cli(home, "grants", "probe")
        (edited,) = _fire(srv, home, read_note)
        assert "BLOCKED" in edited and "hello from the note" not in edited


def test_the_agent_cannot_grant_a_cron_job_a_command_unasked():
    from approval.detection.patterns import detect_dangerous_command

    for command in ("hermes cron grants probe --allow 1", "hermes -p work cron rehearse probe",
                    "python -m hermes_cli.main cron grants probe --allow=2", "hermes cron grants probe --allo 1a"):
        assert detect_dangerous_command(command)[0], command
    for command in ("hermes cron grants probe", "hermes cron grants probe --revoke all",
                    "grep -n 'hermes cron rehearse' docs/cron.md"):
        assert not detect_dangerous_command(command)[0], command


_BINDING = '''
import json
from cron import job_grants, monitor
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.jobs import get_job, update_job
from hermes_time import now
job = get_job("probe")
base = job_grants.definition_hash(job)
# The authored repeat limit and interpreter are part of the version; the run counter is not.
assert job_grants.definition_hash(dict(job, repeat={"times": None, "completed": 0})) != base
assert job_grants.definition_hash(dict(job, interpreter="/usr/bin/python3")) != base
assert job_grants.definition_hash(dict(job, repeat={"times": 3, "completed": 2})) == base
cmd = "sh -c 'cat note.txt'"
data = {"probe": {"grants": [{"id": "g1", "command": cmd, "definition": base, "profile": "default",
                              "resources": job_grants.resources(cmd, None)}], "refused": []}}
job_grants._save(data)
token = enter_cron_execution(job, "e1", {"source": "builtin"})
try:
    assert job_grants.covers(cmd)
    update_job("probe", {"prompt": "edited while the run continues"})  # a run admitted before an edit
    assert not job_grants.covers(cmd), "a stale run used a grant"
    job_grants.note_refused(cmd, ["k"], "d")  # nor files refusals under the new version
    assert job_grants.review(get_job("probe"))["refused"] == []
finally:
    exit_cron_execution(token)
# A trial never overlaps another run, and frees the claim afterwards.
update_job("probe", {"fire_claim": {"at": now().isoformat(), "by": "elsewhere:1"}})
assert job_grants.claim_trial("probe") is None
update_job("probe", {"fire_claim": None})
owner = job_grants.claim_trial("probe")
assert owner and job_grants.claim_trial("probe") is None and get_job("probe")["next_run_at"] is None
job_grants.release_trial("probe", owner)
assert get_job("probe")["fire_claim"] is None
# A trial observing a monitor change does not consume it.
update_job("probe", {"monitor_script": "echo changed", "monitor_state": {"last_output_hash": "old"}})
monitor._run_monitor_source = lambda job: (True, "changed")
job = get_job("probe")
token = enter_cron_execution(job, "e2", {"source": "rehearsal"})
try:
    assert monitor.check_monitor(job).changed
finally:
    exit_cron_execution(token)
assert get_job("probe")["monitor_state"]["last_output_hash"] == "old"
assert monitor.check_monitor(get_job("probe")).changed  # a real fire still sees it, and commits it
assert get_job("probe")["monitor_state"]["last_output_hash"] != "old"
print("ok")
'''


_TARGET = '''
import os, sys
from cron import job_grants
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.jobs import get_job
data_dir = sys.argv[1]
link = os.path.join(data_dir, "current.txt")
cmd = f"sh -c 'cat {link}'"
token = enter_cron_execution(get_job("probe"), "e1", {"source": "rehearsal"})
try:
    job_grants.note_refused(cmd, ["k"], "shell -c")
finally:
    exit_cron_execution(token)
(entry,) = job_grants.review(get_job("probe"))["refused"]
job_grants.allow(get_job("probe"), entry)


def covered():
    token = enter_cron_execution(get_job("probe"), "e2", {"source": "builtin"})
    try:
        if not job_grants.covers(cmd):
            job_grants.note_refused(cmd, ["k"], "shell -c")
            return False
        return True
    finally:
        exit_cron_execution(token)


assert covered(), "the reviewed resource is allowed"
os.remove(link)
os.symlink(os.path.join(data_dir, "secret.txt"), link)  # same text, another file
assert not covered(), "a retargeted path used the grant"
review = job_grants.review(get_job("probe"))
(changed,) = review["refused"]
assert changed["target_changed"] and changed["id"] != entry["id"]
assert len([g for g in review["grants"] if g["active"]]) == 1
job_grants.allow(get_job("probe"), changed)  # a fresh review of the new target replaces the old grant
assert covered() and len(job_grants.review(get_job("probe"))["grants"]) == 1
os.remove(link)
os.symlink(os.path.join(data_dir, "note.txt"), link)
assert not covered(), "the replaced grant still allowed the first target"
print("ok")
'''

# The same grants file in another profile's store (a cloned profile) grants that profile nothing.
_OTHER_PROFILE = '''
import sys
from cron import job_grants
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.jobs import get_job
from hermes_cli.profiles import current_profile_name
assert current_profile_name("default") == "work", current_profile_name("default")
cmd = sys.argv[1]
token = enter_cron_execution(get_job("probe"), "e3", {"source": "builtin"})
try:
    assert not job_grants.covers(cmd), "a grant crossed profiles"
    job_grants.note_refused(cmd, ["k"], "shell -c")
finally:
    exit_cron_execution(token)
review = job_grants.review(get_job("probe"))
assert [g["active"] for g in review["grants"]] == [False]
assert [r["profile"] for r in review["refused"]] == ["work"]
print("ok")
'''


def _job_home(home: Path) -> None:
    (home / "cron").mkdir(parents=True)
    (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
        "id": "probe", "name": "probe", "prompt": "read the note", "schedule": {"kind": "interval", "minutes": 240},
        "next_run_at": None, "enabled": False, "state": "paused", "deliver": "local",
        "repeat": {"times": None, "completed": 0}}]}))


def test_a_grant_covers_only_the_reviewed_resource_and_only_in_its_profile(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "note.txt").write_text("synthetic note\n")
    (data / "secret.txt").write_text("synthetic other\n")
    (data / "current.txt").symlink_to(data / "note.txt")
    root = tmp_path / "root"
    _job_home(root)
    assert _run(root, "-c", _TARGET, str(data)).stdout.strip().endswith("ok")
    work = root / "profiles" / "work"
    _job_home(work)
    (work / "cron" / "grants.json").write_text((root / "cron" / "grants.json").read_text())
    cmd = f"sh -c 'cat {data / 'current.txt'}'"
    assert _run(work, "-c", _OTHER_PROFILE, cmd).stdout.strip().endswith("ok")


# A rehearsal interrupted (Ctrl-C) after its run was admitted, then one interrupted at the prompt.
_INTERRUPTED = '''
import builtins, sys
from argparse import Namespace
from cron import job_grants, scheduler, scheduler_authority
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.executions import list_executions
from cron.jobs import get_job
from hermes_cli import cron as cron_cli
cmds = ["sh -c 'cat a.txt'", "sh -c 'cat b.txt'"]


def interrupted_run(job, *, execution_id=None, **_kw):
    journal = scheduler_authority.journal_path(job["id"], execution_id)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text("{}")  # admitted, result unknown
    token = enter_cron_execution(job, execution_id, {"source": "rehearsal"})
    try:
        for cmd in cmds:
            job_grants.note_refused(cmd, ["k"], "shell -c")
    finally:
        exit_cron_execution(token)
    raise KeyboardInterrupt


scheduler.run_job = interrupted_run
try:
    cron_cli.cron_rehearse(Namespace(job_id="probe"))
    raise AssertionError("the interrupt was swallowed")
except KeyboardInterrupt:
    pass
review = job_grants.review(get_job("probe"))
assert review["grants"] == [] and len(review["refused"]) == 2, review  # reviewable, nothing allowed
claim = get_job("probe")["fire_claim"]
assert claim and ":rehearsal:" in claim["by"]  # a scheduled fire cannot overlap the unknown trial
assert job_grants.claim_trial("probe") is None
assert [e["status"] for e in list_executions(job_id="probe")] == ["running"]  # visible to run recovery

# Ctrl-C at the second question of a finished rehearsal keeps only the first answer.
answers = iter(["y"])


def answer(_prompt):
    try:
        return next(answers)
    except StopIteration:
        raise KeyboardInterrupt from None


builtins.input = answer
sys.stdin = type("Tty", (), {"isatty": lambda self: True})()
scheduler.run_job = lambda job, **_kw: (True, "", "done", None)
from cron.jobs import update_job
update_job("probe", {"fire_claim": None})
try:
    cron_cli.cron_rehearse(Namespace(job_id="probe"))
except KeyboardInterrupt:
    pass
assert [g["command"] for g in job_grants.review(get_job("probe"))["grants"]] == cmds[:1]
print("ok")
'''


def test_an_interrupted_rehearsal_allows_nothing_and_keeps_the_job_claimed(tmp_path):
    home = tmp_path / "home"
    _job_home(home)
    assert _run(home, "-c", _INTERRUPTED).stdout.strip().endswith("ok")


def test_grants_bind_to_the_admitted_version_and_trials_neither_overlap_nor_consume_monitor_state(tmp_path):
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
        "id": "probe", "name": "probe", "prompt": "read the note", "schedule": {"kind": "interval", "minutes": 240},
        "next_run_at": None, "enabled": False, "state": "paused", "deliver": "local",
        "repeat": {"times": 3, "completed": 0}}]}))
    assert _run(home, "-c", _BINDING).stdout.strip().endswith("ok")
