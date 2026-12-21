"""Cron run plugin seams fire for script-only (no_agent) jobs: pre_cron_delivery decides the
notice at the send point, on_cron_run_finished reports the outcome (cron/scheduler_hooks.py)."""
import asyncio
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env

_PLUGIN = '''
import json, os
from pathlib import Path

def _log(kind, kwargs):
    with open(Path(os.environ["HERMES_HOME"]) / "hooks.jsonl", "a") as fh:
        fh.write(json.dumps({"hook": kind, **kwargs}, default=str) + "\\n")

def _decide(**kwargs):
    _log("pre_cron_delivery", kwargs)
    if "HOLD" in kwargs["text"]:
        return {"action": "hold", "reason": "probe says no"}
    if "REPLACE" in kwargs["text"]:
        return {"action": "replace", "text": "replaced by probe"}
    return None

def _second_opinion(**kwargs):
    _log("second_opinion", kwargs)
    return {"action": "replace", "text": kwargs["text"] + " (checked)"}

def _finished(**kwargs):
    _log("on_cron_run_finished", kwargs)

def register(ctx):
    ctx.register_hook("pre_cron_delivery", _decide)
    ctx.register_hook("pre_cron_delivery", _second_opinion)
    ctx.register_hook("on_cron_run_finished", _finished)
'''

_TICK = '''
import json
from cron import scheduler, scheduler_authority
from cron.executions import list_executions
from tests.cron.conftest import owner_execution_runner
scheduler_authority.run_canonical_job = owner_execution_runner()
sent = []
def _record_send(job, content, **_kw):
    sent.append({"job": job["id"], "content": content})
    return None
scheduler._deliver_result = _record_send
scheduler.tick(verbose=False, sync=True)
print(json.dumps({"sent": sent, "executions": list_executions(limit=10)}, default=str))
'''

_SCRIPTS = {
    "held": "echo 'HOLD this report'",
    "swap": "echo 'REPLACE this report'",
    "broken": "echo 'check is broken' >&2; exit 3",
}


def _run_tick(tmp_path):
    from hermes_time import now

    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "cron-hooks-probe"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: cron-hooks-probe\nversion: 0.0.1\n")
    (plugin_dir / "__init__.py").write_text(_PLUGIN)
    (home / "config.yaml").write_text("plugins:\n  enabled: [cron-hooks-probe]\n")
    (home / "scripts").mkdir()
    (home / "cron").mkdir()
    jobs = []
    for job_id, body in _SCRIPTS.items():
        (home / "scripts" / f"{job_id}.sh").write_text(f"#!/usr/bin/env bash\n{body}\n")
        jobs.append({
            "id": job_id, "name": f"{job_id} probe", "prompt": None, "no_agent": True,
            "script": f"{job_id}.sh", "schedule": {"kind": "interval", "minutes": 240},
            "next_run_at": (now() - timedelta(minutes=1)).isoformat(), "enabled": True,
            "state": "scheduled", "deliver": "telegram:12345", "repeat": {"times": None, "completed": 0}})
    (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": jobs}))
    env = hermes_child_env(lambda k: not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN")))
    env.update(HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    result = subprocess.run([sys.executable, "-c", _TICK], env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    hooks = [json.loads(line) for line in (home / "hooks.jsonl").read_text().splitlines()]
    return home, report, hooks


def test_recovery_loads_the_plugin_and_binds_only_the_recovered_execution(tmp_path):
    home = tmp_path / "profile"
    plugin = home / "plugins" / "receipt-observer"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: receipt-observer\nversion: 0.0.1\n", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [receipt-observer]\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("""
from pathlib import Path
from cron.execution_identity import current_cron_execution
from terminal_backends.terminal_scope import get_terminal_scope

def observed(**kwargs):
    fire = current_cron_execution()
    if fire and fire.execution_id == kwargs['execution_id'] and get_terminal_scope() is not None:
        Path(__file__).with_suffix('.seen').write_text(fire.execution_id, encoding='utf-8')

def register(ctx):
    ctx.register_hook('on_cron_run_finished', observed)
""", encoding="utf-8")
    env = hermes_child_env(lambda k: k in {"PATH", "LANG", "TZ"})
    env.update(HOME=str(tmp_path), HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    subprocess.run([sys.executable, "-c", """
import json
from cron import jobs, executions, scheduler_authority as authority
from cron.execution_identity import current_cron_execution
job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
fire = executions.create_execution(job['id'], source='test')['id']
executions.mark_execution_running(fire)
with executions._transaction() as conn:
    conn.execute('UPDATE executions SET process_id=?,pid=? WHERE id=?', ('old-owner', 999999, fire))
journal = authority.journal_path(job['id'], fire)
journal.parent.mkdir(parents=True, exist_ok=True)
journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire}, 'job': job,
                               'refusal': [False, 'failed', '', 'refused']}), encoding='utf-8')
authority.reconcile_pending(allow_connect=False)
assert current_cron_execution() is None and not journal.exists()
"""], env=env, stdin=subprocess.DEVNULL, timeout=60, check=True)
    assert (plugin / "__init__.seen").is_file()


def test_recovered_hold_survives_a_failed_ledger_write_and_is_never_sent(tmp_path):
    """A successful agent run recovered from its receipt is held by a plugin, then its terminal
    ledger write fails. The retry must replay that hold, not ask a plugin that now allows it, and
    report it held (review on #165729, BearHuddleston)."""
    home = tmp_path / "profile"
    plugin = home / "plugins" / "receipt-gate"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: receipt-gate\nversion: 0.0.1\n", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [receipt-gate]\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("""
import json
from pathlib import Path
_LOG = Path(__file__).with_name('hooks.jsonl')

def _log(**entry):
    with open(_LOG, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(entry) + '\\n')

def decide(**kwargs):
    asked = _LOG.exists() and 'pre_cron_delivery' in _LOG.read_text(encoding='utf-8')
    _log(hook='pre_cron_delivery', execution_id=kwargs['execution_id'])
    return None if asked else {'action': 'hold', 'reason': 'first answer holds'}

def finished(**kwargs):
    _log(hook='on_cron_run_finished', **{k: kwargs[k] for k in ('execution_id', 'outcome', 'delivered', 'held_by')})

def register(ctx):
    ctx.register_hook('pre_cron_delivery', decide)
    ctx.register_hook('on_cron_run_finished', finished)
""", encoding="utf-8")
    env = hermes_child_env(lambda k: k in {"PATH", "LANG", "TZ"})
    env.update(HOME=str(tmp_path), HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    result = subprocess.run([sys.executable, "-c", """
import json, sqlite3
from contextlib import asynccontextmanager
from cron import delivery_queue, executions, jobs, scheduler_authority as authority
from hermes_cli import gateway_client
job = jobs.create_job(prompt='report', schedule='every 1h', deliver='telegram:12345')
fire = executions.create_execution(job['id'], source='test')['id']
executions.mark_execution_running(fire)
with executions._transaction() as conn:
    conn.execute('UPDATE executions SET process_id=?,pid=? WHERE id=?', ('old-owner', 999999, fire))
journal = authority.journal_path(job['id'], fire)
journal.parent.mkdir(parents=True, exist_ok=True)
journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire, 'extra_prompt': None},
                               'receipt': None}), encoding='utf-8')

class Peer:
    async def rpc(self, method, **params):
        return {'status': 'terminal', 'job': job, 'result': [True, 'document', 'the report', None]}

@asynccontextmanager
async def connected():
    yield Peer()

gateway_client.connect_gateway = connected
enqueued, real_enqueue = [], delivery_queue.enqueue
delivery_queue.enqueue = lambda *a, **kw: enqueued.append(a[0]) or real_enqueue(*a, **kw)
book, faults = executions.recover_receipted_execution, []
def flaky_book(*a, **kw):
    if not faults:
        faults.append(1)
        raise sqlite3.OperationalError('disk I/O error')
    return book(*a, **kw)
executions.recover_receipted_execution = flaky_book
authority.reconcile_pending()
assert journal.exists(), 'a failed ledger write keeps the journal for the retry'
authority.reconcile_pending()
row = executions.get_execution(fire)
print(json.dumps({'fire': fire, 'enqueued': enqueued, 'outcome': row['delivery_outcome'],
                  'journal': journal.exists()}))
"""], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    hooks = [json.loads(line) for line in (plugin / "hooks.jsonl").read_text().splitlines()]

    assert [h["hook"] for h in hooks] == ["pre_cron_delivery", "on_cron_run_finished"]
    assert report["enqueued"] == [] and report["outcome"] == "held" and report["journal"] is False
    assert hooks[1] == {"hook": "on_cron_run_finished", "execution_id": report["fire"],
                        "outcome": "ok", "delivered": "no", "held_by": "receipt-gate"}


def test_script_job_notice_is_held_or_replaced_and_failure_notices_bypass_the_gate(tmp_path):
    home, report, hooks = _run_tick(tmp_path)
    sent = {s["job"]: s["content"] for s in report["sent"]}
    decided = {h["job_id"]: h for h in hooks if h["hook"] == "pre_cron_delivery"}

    assert set(decided) == {"held", "swap"}, "a failure notice must never reach pre_cron_delivery"
    assert decided["held"]["no_agent"] is True and decided["held"]["outcome"] == "ok"
    assert decided["held"]["targets"] == [{"platform": "telegram", "chat_id": "12345", "thread_id": None}]
    assert "held" not in sent
    # A replace is the text the next callback sees; a hold ends the chain.
    assert sent["swap"] == "replaced by probe (checked)"
    assert {h["job_id"] for h in hooks if h["hook"] == "second_opinion"} == {"swap"}
    assert "check is broken" in sent["broken"] or "broken probe" in sent["broken"]

    (held_output,) = (home / "cron" / "output" / "held").glob("*.md")
    assert "Plugin `cron-hooks-probe` held this run's notice: probe says no" in held_output.read_text()
    outcomes = {e["job_id"]: e["delivery_outcome"] for e in report["executions"]}
    assert outcomes == {"held": "held", "swap": "delivered", "broken": "delivered"}


def test_script_job_reports_run_finished_with_outcome_and_delivery(tmp_path):
    _home, report, hooks = _run_tick(tmp_path)
    finished = {h["job_id"]: h for h in hooks if h["hook"] == "on_cron_run_finished"}
    executions = {e["job_id"]: e for e in report["executions"]}

    assert set(finished) == {"held", "swap", "broken"}
    for job_id, event in finished.items():
        assert event["execution_id"] == executions[job_id]["id"]
        assert event["started_at"] == executions[job_id]["started_at"]
        assert event["ended_at"] == executions[job_id]["finished_at"]
        assert event["no_agent"] is True
    assert (finished["held"]["outcome"], finished["held"]["delivered"], finished["held"]["held_by"]) == (
        "ok", "no", "cron-hooks-probe")
    assert (finished["swap"]["outcome"], finished["swap"]["delivered"], finished["swap"]["held_by"]) == (
        "ok", "yes", None)
    assert finished["broken"]["outcome"] == "failed"
    assert finished["broken"]["delivered"] == "yes"
    assert isinstance(finished["broken"]["error_class"], str)


@pytest.mark.parametrize("queue, delivered", [
    ("failed", "failed"),      # the platform refused it: definite
    ("unknown", "unknown"),    # the sender died mid-send: it may have arrived
    ("unreadable", "unknown"),  # queue unreadable: unverified, never a definite failure
])
def test_run_finished_reports_an_uncertain_send_as_unknown(monkeypatch, tmp_path, queue, delivered):
    """The ledger books a cut-off queued send as ``failed``; the finished hook must report what
    the delivery queue knows (cron/delivery_outcome.py reported_outcomes), so a plugin that resends
    failed notices does not resend one that may have arrived (Greptile on #165729)."""
    from cron import delivery_queue, scheduler_hooks
    from hermes_cli import lifecycle

    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", tmp_path / "deliveries.db")
    if queue == "unreadable":
        (tmp_path / "deliveries.db").write_bytes(b"not a sqlite database" * 64)
    else:
        delivery_queue.enqueue("e1", {"id": "j1"}, "the report")
        with delivery_queue._transaction() as conn:
            conn.execute("UPDATE deliveries SET status=? WHERE execution_id='e1'", (queue,))
    calls = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kw: calls.append(kw))
    monkeypatch.setattr(scheduler_hooks, "get_execution", lambda _eid: {
        "id": "e1", "status": "completed", "delivery_outcome": "failed",
        "started_at": "2026-12-07T10:00:00", "finished_at": "2026-12-07T10:00:05"})

    scheduler_hooks.cron_run_finished({"id": "j1"}, "e1", None)

    assert [c["delivered"] for c in calls] == [delivered]


@pytest.mark.parametrize("raised, fires", [
    (KeyboardInterrupt, False), (SystemExit, False), (RuntimeError, True), (asyncio.CancelledError, True)])
def test_run_finished_never_delays_a_shutdown(monkeypatch, raised, fires):
    """The run body's finally reports the run, except while an interrupt or exit is in flight:
    a slow plugin must not hold up shutdown by a hook timeout per callback. A cancelled task is
    not a shutdown; its booked run is still reported."""
    from cron import scheduler_hooks
    from hermes_cli import lifecycle

    calls = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kw: calls.append(name))
    monkeypatch.setattr(scheduler_hooks, "get_execution", lambda _eid: {
        "status": "failed", "started_at": "2026-12-07T10:00:00", "finished_at": "2026-12-07T10:00:05"})

    def run_body():
        try:
            raise raised()
        finally:
            scheduler_hooks.cron_run_finished({"id": "j1"}, "e1", None)

    with pytest.raises(raised):
        run_body()
    assert calls == (["on_cron_run_finished"] if fires else [])
