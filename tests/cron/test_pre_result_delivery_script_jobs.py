"""``pre_result_delivery`` through the scheduler's real call path, per job type.

``tests/cron/test_pre_result_delivery.py`` calls the directive helper directly. These tests drive
``run_one_job`` (real ``run_job`` for script-only jobs, real delivery queue + drain for agent jobs)
with only the outbound send (``_deliver_result``) and the bookkeeping writers replaced, and ask
the question a plugin author asks: does my hook see this job's notice before it leaves?
"""

import pytest

import cron.scheduler as s
from hermes_cli.plugins import get_plugin_manager


@pytest.fixture
def env(monkeypatch, tmp_path):
    home = tmp_path / "hermes-home"
    (home / "scripts").mkdir(parents=True)
    (home / "cron").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    sent, marked, outcomes, ids = [], [], [], iter(range(1, 1000))

    def fake_deliver(job, content, *, adapters=None, loop=None, for_failure=False, **_kw):
        sent.append({"job": job["id"], "content": content, "for_failure": for_failure})
        return None

    monkeypatch.setattr(s, "_deliver_result", fake_deliver)
    from cron import delivery_queue, executions
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", home / "cron" / "deliveries.db")
    monkeypatch.setattr(s, "create_execution", lambda *_a, **_kw: {"id": f"exec-{next(ids)}"})
    monkeypatch.setattr(s, "claim_dispatch", lambda _job_id: True)
    monkeypatch.setattr(s, "mark_execution_running", lambda _execution_id: {})
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **kw: marked.append((a, kw)) or True)
    monkeypatch.setattr(s, "finish_execution", lambda *a, **kw: outcomes.append((a, kw)))
    monkeypatch.setattr(
        executions, "settle_delivery_outcome",
        lambda execution_id, outcome: outcomes.append(((execution_id,), {"delivery_outcome": outcome})) or True)
    monkeypatch.setattr(s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(s, "load_config", dict)

    manager = get_plugin_manager()
    monkeypatch.setattr(manager, "_hooks", {k: list(v) for k, v in manager._hooks.items()})

    def drain():
        return s.drain_delivery_queue(adapters={}, loop=None)

    return {"home": home, "sent": sent, "marked": marked, "outcomes": outcomes, "drain": drain,
            "manager": manager}


def _script_job(env, name, body, **over):
    (env["home"] / "scripts" / f"{name}.sh").write_text(body)
    job = {"id": name, "name": name, "deliver": "slack:D0MAIN", "no_agent": True,
           "script": f"{name}.sh"}
    job.update(over)
    return job


def _agent_job(name, **over):
    job = {"id": name, "name": name, "deliver": "slack:D0MAIN"}
    job.update(over)
    return job


def _fake_agent_run(final="agent brief", ok=True):
    def run(job, **_kw):
        return (ok, "raw", final if ok else "", None if ok else "provider exploded")
    return run


def _recorder(env, action=None, **extra):
    seen = []

    def hook(**payload):
        seen.append(payload)
        return {"action": action, **extra} if action else None

    env["manager"]._hooks.setdefault("pre_result_delivery", []).append(hook)
    return seen


def test_script_only_success_notice_fires_pre_result_delivery(env):
    """RED on the PR head if the script-only send point does not reach the hook."""
    seen = _recorder(env)
    s.run_one_job(_script_job(env, "watch", "echo disk-at-91-percent\n"))
    assert [p["job_id"] for p in seen] == ["watch"]
    assert seen[0]["content"].strip() == "disk-at-91-percent"
    assert [c["content"].strip() for c in env["sent"]] == ["disk-at-91-percent"]


def test_agent_success_notice_fires_pre_result_delivery(env, monkeypatch):
    """Control: the agent path already reaches the hook (the PR's own seam)."""
    seen = _recorder(env)
    monkeypatch.setattr(s, "run_job", _fake_agent_run())
    s.run_one_job(_agent_job("brief"))
    assert [p["job_id"] for p in seen] == ["brief"]


def _held_outcome(env):
    return [kw.get("delivery_outcome") for _a, kw in env["outcomes"] if kw.get("delivery_outcome")]


def test_script_only_hold_is_recorded_held_and_nothing_is_sent(env):
    _recorder(env, "hold", reason="daily-cap")
    s.run_one_job(_script_job(env, "watch", "echo disk-at-91-percent\n"))
    assert env["sent"] == []
    assert _held_outcome(env) == ["held"]
    (_a, kw), = env["marked"]
    assert kw["delivery_error"].startswith("held:") and kw["delivery_error"].endswith(":daily-cap")


def test_script_only_failure_notice_fires_pre_result_delivery(env):
    """A crashing watcher script is the common script-only notice; it must reach the hook too."""
    seen = _recorder(env)
    s.run_one_job(_script_job(env, "watch", "echo boom >&2\nexit 3\n"))
    assert [p["job_id"] for p in seen] == ["watch"]
    assert seen[0]["for_failure"] is True
    assert len(env["sent"]) == 1 and env["sent"][0]["for_failure"] is True


def test_script_only_failure_notice_hold_is_held_not_failed(env):
    _recorder(env, "hold", reason="quiet-hours")
    s.run_one_job(_script_job(env, "watch", "exit 3\n"))
    assert env["sent"] == []
    assert _held_outcome(env) == ["held"]
    (args, _kw), = env["marked"]
    assert args[1] is False  # the run itself still failed; only the notice was held


def test_agent_failure_notice_fires_pre_result_delivery(env, monkeypatch):
    seen = _recorder(env)
    monkeypatch.setattr(s, "run_job", _fake_agent_run(ok=False))
    s.run_one_job(_agent_job("brief"))
    assert [p["job_id"] for p in seen] == ["brief"]
    assert seen[0]["for_failure"] is True
    env["drain"]()
    assert len(env["sent"]) == 1 and env["sent"][0]["for_failure"] is True


def test_success_payload_marks_for_failure_false(env):
    seen = _recorder(env)
    s.run_one_job(_script_job(env, "watch", "echo ok\n"))
    assert seen[0]["for_failure"] is False


class _DailyCapPlugin:
    """Synthetic consumer: at most ``cap`` notices per target per day; the rest are held, then
    released by a later sweep. Needs nothing from core beyond ``pre_result_delivery``."""

    def __init__(self, cap):
        self.cap, self.sent_today, self.held = cap, {}, []

    @staticmethod
    def _target(payload):
        t = payload["targets"]
        return (t[0]["platform"], t[0]["chat_id"]) if t else payload["job"]["deliver"]

    def __call__(self, **payload):
        key = self._target(payload)
        if self.sent_today.get(key, 0) < self.cap:
            self.sent_today[key] = self.sent_today.get(key, 0) + 1
            return None  # deliver
        self.held.append({"job": payload["job"], "content": payload["content"],
                          "for_failure": payload.get("for_failure", False)})
        return {"action": "hold", "reason": "daily-cap"}

    def release_next_day(self, send):
        self.sent_today.clear()
        rows, self.held = self.held, []
        for row in rows:
            send(row["job"], row["content"], for_failure=row["for_failure"])


@pytest.mark.parametrize("first,second", [("script", "agent"), ("agent", "script")])
def test_daily_cap_plugin_holds_then_releases_for_both_job_types(env, monkeypatch, first, second):
    plugin = _DailyCapPlugin(cap=1)
    env["manager"]._hooks.setdefault("pre_result_delivery", []).append(plugin)
    monkeypatch.setattr(s, "run_job", _fake_agent_run(final="agent brief"))

    def fire(kind):
        if kind == "script":
            s.run_one_job(_script_job(env, "watch", "echo script report\n"))
        else:
            s.run_one_job(_agent_job("brief"))
        env["drain"]()  # agent notices leave through the durable queue; script notices are direct

    fire(first)
    assert len(env["sent"]) == 1                      # under the cap: delivered normally
    fire(second)
    assert len(env["sent"]) == 1                      # over the cap: held, nothing left the process
    assert _held_outcome(env)[-1] == "held"
    assert [h["job"]["id"] for h in plugin.held] == [{"script": "watch", "agent": "brief"}[second]]

    plugin.release_next_day(lambda job, content, for_failure: s._deliver_result(
        job, content, for_failure=for_failure))
    assert sorted(c["job"] for c in env["sent"]) == ["brief", "watch"]  # held notice released later
