"""``hermes update`` moves an old dashboard/serve backend to the gateway by itself only when the move's own plan
is clean, and otherwise prints the old-backend notice with why it did not (``update_backend_migration``).

The engine runs as child processes (``gateway migrate --backends --apply --dry-run``, ``--apply --detach``,
``--status``); these tests replace those children with recorded calls, and one test runs the real dry run on
an empty home.
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import update_backend_migration as mig
from hermes_cli import update_backend_notice
from hermes_cli.update_inventory import RuntimeRecord, UpdatePlan

NOTICE = "Found an old Hermes backend for this profile: `hermes dashboard` (PID 7, port 9119)."
TOKEN = "t" * 32


def _plan(**overrides) -> dict:
    plan = {"nothing_to_do": False, "blockers": [], "unsupported": [], "old_address": "0.0.0.0:9119",
            "new_address": "0.0.0.0:9119", "public_url": None, "keep_webapp_address": False,
            "old_backend": {"supervisor": "systemd", "unit": "hermes-dashboard.service"},
            "steps": [{"name": "preflight", "title": "check"}]}
    plan.update(overrides)
    return {"applied": False, "dry_run": True, "steps": plan["steps"], "plan": plan,
            "expect_token": TOKEN if plan["old_backend"] else None}


class Engine:
    """Stands in for the engine's children. The dry run answers *data*; the detached start answers *started*;
    ``--status`` answers *final* (a state, or a payload), after which the real engine's manifest is written."""

    def __init__(self, monkeypatch, home: Path, data=None, final="done", started=None):
        self.home, self.data, self.final = home, data if data is not None else _plan(), final
        self.started = started if started is not None else {"detached": True, "outcome": "started", "log": "L"}
        self.dry_runs, self.applies, self.homes = 0, [], []
        monkeypatch.setattr(mig, "dry_run", self._dry_run)
        monkeypatch.setattr(mig, "_start", self._start)
        monkeypatch.setattr(mig, "_follow", self._follow)
        monkeypatch.setattr(mig, "opted_out", lambda _home: False)
        import hermes_cli.update_receipt as receipt
        monkeypatch.setattr(receipt, "read_latest_receipt", lambda: {"outcome": "success", "followups": []})

    def _dry_run(self, home, timeout=None):
        self.dry_runs += 1
        self.homes.append(home)
        return (self.data, "") if self.data else (None, "the dry run printed no result (exit 1)")

    def _start(self, home, token, budget):
        self.applies.append(token)
        return self.started, ""

    def _follow(self, home, budget, since=None):
        if self.final is None:
            return None
        status: dict = self.final if isinstance(self.final, dict) else {
            "state": self.final, "message": "verify failed", "old_address": "0.0.0.0:9119",
            "new_address": "0.0.0.0:9119"}
        if status["state"] in ("done", "rolled_back", "failed"):
            (Path(home) / "backend_migration.json").write_text(json.dumps({"state": status["state"]}),
                                                                encoding="utf-8")
        return status


def _restart(incomplete=False):
    return SimpleNamespace(incomplete=incomplete)


def _move(home, restart=None, update_complete: bool | None = True, **kw):
    mig.move_or_explain(home, NOTICE, _restart() if restart is None else restart, update_complete=update_complete,
                        **kw)


def _record(home) -> dict:
    return json.loads((Path(home) / "logs" / mig.RECORD_NAME).read_text(encoding="utf-8"))


def test_a_clean_plan_is_moved_once_in_the_background_and_the_next_update_leaves_it_alone(tmp_path, monkeypatch,
                                                                                         capsys):
    engine = Engine(monkeypatch, tmp_path)
    _move(tmp_path)
    assert engine.applies == [TOKEN]
    out = capsys.readouterr().out
    assert NOTICE in out and "Moving it to the gateway now" in out
    assert "✓ Moved: 0.0.0.0:9119 now serves the Webapp" in out and "signs in again" in out
    assert "--backends --restore" in out and _record(tmp_path)["outcome"] == "moved"
    _move(tmp_path)  # a second update that still found a backend: the record says it was moved once
    assert engine.applies == [TOKEN] and engine.dry_runs == 1
    out = capsys.readouterr().out
    assert NOTICE in out and "already moved once" in out and "--backends --status" in out


@pytest.mark.parametrize("state, says", [
    ("rolled_back", "failed and was rolled back"),
    ("failed", "rollback did not finish"),
    ("restored", "moved back to the old backend with --restore"),
])
def test_an_earlier_rollback_failure_or_restore_is_never_retried(tmp_path, monkeypatch, capsys, state, says):
    (tmp_path / "backend_migration.json").write_text(json.dumps({"state": state}), encoding="utf-8")
    engine = Engine(monkeypatch, tmp_path)
    _move(tmp_path)
    assert engine.dry_runs == 0 and engine.applies == []
    out = capsys.readouterr().out
    assert NOTICE in out and says in out and "does not try again by itself" in out
    assert "gateway migrate --backends --apply" in out


@pytest.mark.parametrize("text, says", [
    (json.dumps({"state": "running"}), "running or was interrupted"),
    ("{not json", "cannot be read"),
    (json.dumps({"state": "mystery"}), "unrecognized state"),
])
def test_a_running_interrupted_or_unreadable_record_blocks_the_move(tmp_path, monkeypatch, capsys, text, says):
    (tmp_path / "backend_migration.json").write_text(text, encoding="utf-8")
    engine = Engine(monkeypatch, tmp_path)
    _move(tmp_path)
    assert engine.dry_runs == 0 and engine.applies == []
    assert says in capsys.readouterr().out


def test_a_running_chat_turn_is_never_forced(tmp_path, monkeypatch, capsys):
    blocker = "1 turn(s) are running on the old backend. Wait for them to finish, or re-run with --force-interrupt."
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=[blocker], steps=[]))
    _move(tmp_path)
    assert engine.applies == []
    out = capsys.readouterr().out
    assert NOTICE in out and "1 turn(s) are running on the old backend" in out
    assert "To move it yourself:" in out and "--force-interrupt\n" not in out.split("To move it yourself:")[1]


def test_every_blocker_is_counted_and_the_first_is_named(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=["first problem.", "second problem."], steps=[]))
    _move(tmp_path)
    assert engine.applies == []
    assert "Not moved automatically: first problem (and 1 more; the dry run lists them)." in capsys.readouterr().out


def test_a_refusal_about_where_the_command_runs_is_left_to_the_background_run(tmp_path, monkeypatch):
    """An update started inside the old backend's unit (the dashboard's Update button) or the gateway's (its
    /update) gets the engine's 'runs inside ... --detach' refusal from the dry run; the detached run is not."""
    inside = ("This command runs inside hermes-gateway.service, which the migration restarts and a rollback "
              "stops. Run it from a terminal, or with --detach.")
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=[inside], steps=[]))
    _move(tmp_path)
    assert engine.applies == [TOKEN]


def test_a_backend_the_plan_moves_by_hand_is_left_to_the_user(tmp_path, monkeypatch, capsys):
    unsupported = [{"supervisor": "s6", "instructions": "The backend is an s6 slot declared by the container image."}]
    engine = Engine(monkeypatch, tmp_path, _plan(unsupported=unsupported, steps=[]))
    _move(tmp_path)
    assert engine.applies == []
    out = capsys.readouterr().out
    assert "moved by hand, not by `hermes update`: The backend is an s6 slot" in out
    assert "--apply --dry-run" in out


def test_a_loopback_backend_without_sign_in_is_moved_and_opens_through_hermes_webapp(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path, _plan(old_address="127.0.0.1:9200", new_address="127.0.0.1:9200"))
    _move(tmp_path)
    assert engine.applies == [TOKEN] and "webapp` (a one-use link)" in capsys.readouterr().out


def test_only_a_target_without_the_sign_in_gate_opens_through_hermes_webapp(tmp_path):
    assert mig.launch_link_only(_plan(new_address="127.0.0.1:9200")["plan"]) is True
    assert mig.launch_link_only(_plan(new_address="0.0.0.0:9200")["plan"]) is False  # sign-in gate engages
    assert mig.launch_link_only(_plan(new_address="127.0.0.1:9200", keep_webapp_address=True)["plan"]) is False


def test_nothing_to_move_prints_the_notice_as_before(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path, _plan(nothing_to_do=True, steps=[], old_backend=None))
    _move(tmp_path)
    assert engine.applies == [] and capsys.readouterr().out == f"\n{NOTICE}\n"


def test_a_dry_run_without_a_plan_names_the_command_and_promises_no_retry(tmp_path, monkeypatch, capsys):
    """A later update may end before this step (same code, restart skipped): the line names what to run now."""
    engine = Engine(monkeypatch, tmp_path, data={})
    engine.data = None
    _move(tmp_path)
    out = capsys.readouterr().out
    assert engine.applies == [] and "tries again" not in out
    assert "Not moved automatically: the dry run printed no result (exit 1)." in out
    assert "To move it yourself:" in out and "gateway migrate --backends --apply\n" in out
    assert _record(tmp_path)["outcome"] == "deferred"


def test_the_opt_out_moves_nothing_and_says_so(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path)
    monkeypatch.setattr(mig, "opted_out", lambda _home: True)
    _move(tmp_path)
    assert engine.dry_runs == 0 and engine.applies == []
    assert "gateway.auto_old_backend_migration is false on the default profile" in capsys.readouterr().out


@pytest.mark.parametrize("value, out", [("false", True), ("'false'", True), ("true", False), (None, False)])
def test_the_opt_out_is_read_from_the_default_profiles_config(tmp_path, monkeypatch, value, out):
    if value is not None:
        (tmp_path / "config.yaml").write_text(f"gateway:\n  auto_old_backend_migration: {value}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert mig.opted_out(tmp_path) is out


@pytest.mark.parametrize("restart, complete", [(_restart(incomplete=True), True), (_restart(), False)])
def test_an_unfinished_update_moves_nothing(tmp_path, monkeypatch, capsys, restart, complete):
    engine = Engine(monkeypatch, tmp_path)
    _move(tmp_path, restart=restart, update_complete=complete)
    assert engine.dry_runs == 0 and engine.applies == []
    out = capsys.readouterr().out
    assert "the update did not finish on the new code (see the follow-ups above)." in out
    assert "To move it yourself:" in out and "tries again" not in out
    assert _record(tmp_path)["outcome"] == "deferred"


_FALSE_ALARM = ("gateways may still run pre-update code or were stopped without a successor; recover with "
                "`hermes gateway restart`")


@pytest.mark.parametrize("receipt_data, complete, moves", [
    ({"outcome": "success", "followups": []}, None, True),
    ({"outcome": "success", "followups": []}, True, True),
    ({"outcome": "success", "followups": [{"step": "gateway_restart", "reason": _FALSE_ALARM}]}, None, False),
    ({"outcome": "success", "followups": [{"step": "build", "reason": "x"}]}, None, False),
    ({"outcome": "success", "followups": [{"step": "desktop", "reason": "x"}]}, None, False),
    ({"outcome": "success", "followups": [{"step": "sqlite_runtime",
                                           "reason": "the selected Python links an unsafe SQLite runtime"}]},
     None, False),
    ({"outcome": "success", "followups": [{"step": "bytecode_sweep", "reason": "x"}]}, True, False),
    ({"outcome": "partial", "followups": []}, None, False),
    (None, None, False),
])
def test_the_update_counts_as_finished_only_with_no_follow_up(tmp_path, monkeypatch, receipt_data, complete, moves):
    """The update's own receipt, finalized before this step, decides; a call with no completion flag (``None``)
    is judged by the receipt alone. Any follow-up (an owed gateway restart, the unsafe SQLite one) does not move."""
    import hermes_cli.update_receipt as receipt
    engine = Engine(monkeypatch, tmp_path)
    monkeypatch.setattr(receipt, "read_latest_receipt", lambda: receipt_data)
    _move(tmp_path, update_complete=complete)
    assert bool(engine.applies) is moves


@pytest.mark.parametrize("final, says, outcome", [
    ("rolled_back", "rolled back, so the old backend serves 0.0.0.0:9119 again", "rolled_back"),
    ("failed", "rollback did not finish", "failed"),
    ({"state": "failed", "refused": True, "message": "the background migration did not start (exit 3): busy"},
     "Not moved: the background migration did not start", "not_moved"),
])
def test_a_failed_move_says_what_state_it_left(tmp_path, monkeypatch, capsys, final, says, outcome):
    Engine(monkeypatch, tmp_path, final=final)
    _move(tmp_path)
    out = capsys.readouterr().out
    assert says in out and _record(tmp_path)["outcome"] == outcome


def test_a_move_that_did_not_start_names_the_command(tmp_path, monkeypatch, capsys):
    Engine(monkeypatch, tmp_path, started={"detached": False, "outcome": "refused", "message": "no systemd-run"})
    _move(tmp_path)
    out = capsys.readouterr().out
    assert "Not moved: no systemd-run. Nothing changed. To move it yourself: " in out and "tries again" not in out
    assert "gateway migrate --backends --apply\n" in out
    assert _record(tmp_path)["outcome"] == "deferred"


@pytest.mark.parametrize("why", ["starting the move did not finish within 90 s",
                                 "starting the move printed no result (exit 1)"])
def test_a_start_that_did_not_answer_leaves_the_outcome_unknown(tmp_path, monkeypatch, capsys, why):
    """The start call may hand off to its background run and then be cut: nothing proves that nothing changed."""
    engine = Engine(monkeypatch, tmp_path)
    monkeypatch.setattr(mig, "_start", lambda home, token, budget: (engine.applies.append(token), (None, why))[1])
    _move(tmp_path)
    out = capsys.readouterr().out
    assert "Nothing changed" not in out and "not known yet" in out and "--backends --status" in out
    assert _record(tmp_path)["outcome"] == "unknown"


@pytest.mark.parametrize("why", ["the update's time for this step ran out before starting the move",
                                 "starting the move could not start ([Errno 2] No such file)"])
def test_a_start_that_never_ran_says_nothing_changed(tmp_path, monkeypatch, capsys, why):
    Engine(monkeypatch, tmp_path)
    monkeypatch.setattr(mig, "_start", lambda home, token, budget: (None, why))
    _move(tmp_path)
    out = capsys.readouterr().out
    assert "Nothing changed. To move it yourself: " in out and "tries again" not in out
    assert _record(tmp_path)["outcome"] == "deferred"


@pytest.mark.parametrize("final", [None, {"state": "none", "message": "no backend migration has run here"},
                                   {"state": "unexpected"}])
def test_a_status_that_does_not_say_how_it_ended_is_not_a_failure(tmp_path, monkeypatch, capsys, final):
    Engine(monkeypatch, tmp_path, final=final,
           started={"detached": True, "outcome": "unconfirmed", "confirmed": False, "log": "L"})
    _move(tmp_path)
    out = capsys.readouterr().out
    assert "rollback did not finish" not in out and "Nothing changed" not in out and "not known yet" in out
    assert _record(tmp_path)["outcome"] == "unknown"


def test_a_move_past_the_budget_is_left_running_and_recorded(tmp_path, monkeypatch, capsys):
    Engine(monkeypatch, tmp_path, final="running")
    _move(tmp_path)
    assert "still running in the background" in capsys.readouterr().out
    assert _record(tmp_path)["outcome"] == "running"


def test_the_budget_bounds_every_child_and_the_status_wait(tmp_path, monkeypatch):
    """The real follow loop with a status that never finishes: it stops at the budget, and the children it
    starts get no more time than is left."""
    timeouts = []
    assert mig._run_json(tmp_path, ("x",), 0, "the dry run")[1].startswith("the update's time")
    monkeypatch.setattr(mig, "time", _Clock())  # the budget and the polls on a clock the test drives
    budget = mig.Budget(10.0)

    def run_json(home, args, timeout, what):
        timeouts.append((timeout, budget.left()))
        return {"state": "running"}, ""
    monkeypatch.setattr(mig, "_run_json", run_json)
    assert mig._follow(tmp_path, budget) == {"state": "running"}
    assert budget.left() <= mig._POLL_SECONDS and len(timeouts) >= 2
    assert all(t == min(mig._STATUS_TIMEOUT_SECONDS, left) for t, left in timeouts)


_REAL_FOLLOW = mig._follow


class _EngineStatus:
    """The engine's own ``--status`` reader over a real home, advanced one stage per poll: a refusal an earlier
    detached attempt left (no manifest), then this run's manifest while it runs, then its finished manifest."""

    def __init__(self, home: Path, stages):
        from hermes_cli.gateway_migrate_backends_detach import record_refusal
        self.home, self.stages, self.polls = home, list(stages), 0
        self.host = SimpleNamespace(home=home, now=lambda: self.clock, same_process=lambda *_a: True)
        self.clock = 1000.0  # the earlier attempt, long before this update
        record_refusal(self.host, mode="apply", reason="1 turn(s) are running on the old backend", exit_code=3,
                       old_address="0.0.0.0:9119", new_address="0.0.0.0:9119")
        self.clock = 5000.0  # this update's start

    def run_json(self, home, args, timeout, what):
        from hermes_cli.backend_migration_marker import MANIFEST_NAME
        from hermes_cli.gateway_migrate_backends_apply import status_payload
        assert tuple(args) == mig._STATUS_ARGS
        stage = self.stages[min(self.polls, len(self.stages) - 1)]
        self.polls += 1
        if stage != "refusal":  # the new run's manifest, as its worker writes it (started after this update began)
            (self.home / MANIFEST_NAME).write_text(json.dumps({
                "state": stage, "step": "verify", "steps": [], "started_at": 5001.0, "old_backend": {},
                "gateway": {}, "backups": {}, "dial": {},
                "finished_at": None if stage == "running" else 5002.0, "old_address": "0.0.0.0:9119",
                "new_address": "0.0.0.0:9119"}), encoding="utf-8")
        return status_payload(self.host), ""


@pytest.mark.parametrize("stages, says, outcome", [
    (["refusal", "running", "done"], "✓ Moved: 0.0.0.0:9119 now serves the Webapp", "moved"),
    (["refusal"], "not known yet", "unknown"),
])
def test_an_earlier_attempts_refusal_is_not_this_moves_result(tmp_path, monkeypatch, capsys, stages, says, outcome):
    """The new background run holds its lock before it plans and clears the earlier refusal only when it writes
    its manifest: a status read in between still answers with the old refusal. Only a result that started after
    this update started the move counts; an older one is still pending."""
    Engine(monkeypatch, tmp_path)
    status = _EngineStatus(tmp_path, stages)
    monkeypatch.setattr(mig, "_follow", _REAL_FOLLOW)
    monkeypatch.setattr(mig, "_run_json", status.run_json)
    monkeypatch.setattr(mig, "time", _Clock())  # the polls and the budget on a clock the test drives
    monkeypatch.setattr(mig, "_now", lambda: status.clock)
    mig.move_one(tmp_path, NOTICE, mig.Budget(mig.BUDGET_SECONDS))
    out = capsys.readouterr().out
    assert says in out and "did not start" not in out and "Not moved" not in out
    assert _record(tmp_path)["outcome"] == outcome


def test_a_background_move_that_died_is_reported_at_once_not_as_still_running(tmp_path, monkeypatch, capsys):
    """The engine's own status for a manifest whose worker is gone: still ``running``, with its "interrupted"
    message. The follow loop stops at the first such answer instead of waiting out the budget."""
    from hermes_cli.gateway_migrate_backends_apply import status_payload_from
    Engine(monkeypatch, tmp_path)
    clock, polls = _Clock(), []
    dead = SimpleNamespace(home=tmp_path, same_process=lambda *_a: False)

    def run_json(home, args, timeout, what):
        polls.append(clock.now)
        return status_payload_from(dead, {"state": "running", "step": "old_stop", "steps": [], "pid": 4242,
                                          "pid_start_time": 1.0, "started_at": 5001.0,
                                          "old_address": "0.0.0.0:9119", "new_address": "0.0.0.0:9119"}), ""
    monkeypatch.setattr(mig, "_follow", _REAL_FOLLOW)
    monkeypatch.setattr(mig, "_run_json", run_json)
    monkeypatch.setattr(mig, "time", clock)
    monkeypatch.setattr(mig, "_now", lambda: 5000.0)
    mig.move_one(tmp_path, NOTICE, mig.Budget(mig.BUDGET_SECONDS))
    out = capsys.readouterr().out
    assert len(polls) == 1 and clock.now == 1000.0  # no wait
    assert "still running" not in out and "stopped before it finished (at step old_stop;" in out
    assert "gateway migrate --backends --apply\n" in out and "rolls it back" in out
    assert _record(tmp_path)["outcome"] == "interrupted"


def test_without_an_update_outcome_only_the_notice_is_printed(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path)
    mig.move_or_explain(tmp_path, NOTICE, None, update_complete=None)
    assert engine.dry_runs == 0 and capsys.readouterr().out == f"\n{NOTICE}\n"


def test_a_sibling_profiles_backend_is_planned_in_its_own_home_and_named(tmp_path, monkeypatch, capsys):
    """After the multiplex fold the sibling is served by the default home's gateway: the engine's owner check
    blocks its plan, and the update names it and why."""
    work = tmp_path / "profiles" / "work"
    work.mkdir(parents=True)
    owner = ("Profile work is served by another home's gateway (/h), whose Webapp settings are that home's, so "
             "this dry run does not plan the move.")
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=[owner], steps=[]))
    mig.move_or_explain(tmp_path, None, _restart(), update_complete=True, siblings=(("work", work),))
    assert engine.homes == [work] and engine.applies == []
    out = capsys.readouterr().out
    assert "old Hermes backend of profile work" in out and "served by another home's gateway" in out
    assert "-p work gateway migrate --backends --apply" in out


def test_a_sibling_whose_dry_run_fails_gets_its_own_command(tmp_path, monkeypatch, capsys):
    work = tmp_path / "profiles" / "work"
    work.mkdir(parents=True)
    engine = Engine(monkeypatch, tmp_path)
    engine.data = None
    mig.move_or_explain(tmp_path, None, _restart(), update_complete=True, siblings=(("work", work),))
    out = capsys.readouterr().out
    assert "To move it yourself:" in out and "-p work gateway migrate --backends --apply\n" in out
    assert "tries again" not in out


def test_a_sibling_with_nothing_left_to_move_prints_nothing(tmp_path, monkeypatch, capsys):
    work = tmp_path / "w"
    work.mkdir()
    Engine(monkeypatch, tmp_path, _plan(nothing_to_do=True, steps=[], old_backend=None))
    mig.move_or_explain(tmp_path, None, _restart(), update_complete=True, siblings=(("w", work),))
    assert capsys.readouterr().out == ""


def test_one_profiles_failure_does_not_hide_the_next(tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    engine = Engine(monkeypatch, tmp_path)
    real = engine._dry_run

    def flaky(home, timeout=None):
        if home == a:
            raise RuntimeError("boom")
        return real(home, timeout)
    monkeypatch.setattr(mig, "dry_run", flaky)
    mig.move_or_explain(tmp_path, None, _restart(), update_complete=True, siblings=(("a", a), ("b", b)))
    out = capsys.readouterr().out
    assert "profile a" in out and "boom" in out and engine.applies == [TOKEN]
    assert "tries again" not in out and "To move it yourself:" in out.split("boom")[1].split("profile b")[0]


def _ledger(monkeypatch, *rows):
    """The spawn ledger's live rows: ``(purpose, pid, port, home[, host[, create_time]])``; *home* is the
    process's real HERMES_HOME."""
    from hermes_cli import process_identity
    from hermes_constants import hermes_home_key
    monkeypatch.setattr(process_identity, "ledger_entries", lambda **_kw: [
        {"purpose": purpose, "pid": pid, "port": port, "hermes_home": hermes_home_key(home),
         "host": (extra + ("",))[0], "create_time": (extra + (None, None))[1]}
        for purpose, pid, port, home, *rest in rows for extra in [tuple(rest)]])


def _profiles(monkeypatch, tmp_path, *names):
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "default")
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: tmp_path / name)
    for name in names:
        (tmp_path / name).mkdir()


def test_the_update_names_sibling_backends_it_saw(tmp_path, monkeypatch):
    _profiles(monkeypatch, tmp_path, "work")
    work = tmp_path / "work"
    _ledger(monkeypatch, ("dashboard", 7, 9300, work), ("dashboard", 8, 9400, tmp_path / "gone"))
    plan = UpdatePlan(profiles=["default", "work", "gone"],
                      runtimes=[RuntimeRecord("dashboard", "default", 7, "systemd"),
                                RuntimeRecord("dashboard", "default", 8, "systemd")])
    assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == (("work", work),)
    assert update_backend_notice.update_saw_old_backend(plan, _restart()) is False
    seen = {}
    monkeypatch.setattr(mig, "move_or_explain", lambda home, notice, restart, **kw: seen.update(kw, notice=notice))
    update_backend_notice.print_old_backend_notice(plan, _restart(), update_complete=True)
    assert seen == {"update_complete": True, "siblings": (("work", work),), "notice": None, "unconfirmed": (),
                    "own_confirmed": False}


def test_a_backend_is_attributed_to_the_home_it_runs_in_not_its_open_profile_label(tmp_path, monkeypatch):
    """`hermes -p work dashboard` (no --isolated) re-execs as `-p default dashboard --open-profile work`: the
    machine dashboard runs in the default home and the ledger labels it `work`. The update met THAT backend,
    so it is this (default) profile's; `work`, whose home the update met nothing in, is not planned."""
    from hermes_constants import get_hermes_home
    _profiles(monkeypatch, tmp_path, "work")
    plan = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord(
        "dashboard", "work", 7, "manual-serve", detail={"port": 9119})])
    _ledger(monkeypatch, ("dashboard", 7, 9119, get_hermes_home()))
    assert update_backend_notice.update_saw_old_backend(plan, _restart()) is True
    assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == ()
    # The update restarted it: a new PID on the same port is the same backend.
    _ledger(monkeypatch, ("dashboard", 70, 9119, get_hermes_home()), ("serve", 71, 9119, tmp_path / "work"))
    assert update_backend_notice.update_saw_old_backend(plan, _restart()) is True
    assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == ()


def test_an_isolated_profiles_backend_is_its_own_whatever_the_label_says(tmp_path, monkeypatch):
    """`hermes -p work dashboard --isolated` runs in work's home with no label (read as `default`)."""
    _profiles(monkeypatch, tmp_path, "work")
    plan = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord(
        "dashboard", "default", 7, "manual-serve", detail={"port": 9300})])
    _ledger(monkeypatch, ("dashboard", 7, 9300, tmp_path / "work"))
    assert update_backend_notice.update_saw_old_backend(plan, _restart()) is False
    assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == (("work", tmp_path / "work"),)


def test_a_label_alone_never_picks_another_profile_to_move(tmp_path, monkeypatch):
    """No live ledger row says where the backend runs: its label names no home, so the profile it names is
    not one whose backend is moved (the engine would move whatever old backend that home has, met or not). It
    is still looked at, as before, and handed over as unconfirmed; this profile's own read-only detection
    still runs for a backend the label does not give to another profile."""
    _profiles(monkeypatch, tmp_path, "work")
    labeled = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord("dashboard", "work", 7, "manual-serve")])
    assert update_backend_notice.sibling_profiles_with_old_backend(labeled, _restart()) == ()
    assert update_backend_notice.update_saw_old_backend(labeled, _restart()) is False
    plain = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord("dashboard", "default", 7, "manual-serve")])
    assert update_backend_notice.update_saw_old_backend(plain, _restart()) is True
    seen = {}
    monkeypatch.setattr(mig, "move_or_explain", lambda home, notice, restart, **kw: seen.update(kw))
    update_backend_notice.print_old_backend_notice(labeled, _restart(), update_complete=True)
    assert seen == {"update_complete": True, "siblings": (), "unconfirmed": (("work", tmp_path / "work"),),
                    "own_confirmed": False}


def test_an_unconfirmed_profile_is_planned_and_named_but_never_moved(tmp_path, monkeypatch, capsys):
    work = tmp_path / "profiles" / "work"
    work.mkdir(parents=True)
    engine = Engine(monkeypatch, tmp_path)  # a clean plan: a confirmed profile would be moved
    mig.move_or_explain(tmp_path, None, _restart(), update_complete=True, unconfirmed=(("work", work),))
    out = capsys.readouterr().out
    assert engine.homes == [work] and engine.applies == []
    assert "old Hermes backend of profile work" in out and "could not confirm" in out
    assert "To move it yourself:" in out and "-p work gateway migrate --backends --apply\n" in out
    engine.data = _plan(nothing_to_do=True, steps=[], old_backend=None)  # its home has no old backend: silence
    for restart, complete in ((_restart(), True), (_restart(incomplete=True), None)):
        mig.move_or_explain(tmp_path, None, restart, update_complete=complete, unconfirmed=(("work", work),))
    assert capsys.readouterr().out == ""


_GONE = RuntimeRecord("dashboard", "default", 7, "manual-serve", detail={"port": 9300, "create_time": 100.0})
_HERE = RuntimeRecord("dashboard", "default", 8, "manual-serve", detail={"port": 9119, "create_time": 100.0})


@pytest.mark.parametrize("runtimes, here_is_live, units, moved", [
    ([_GONE], False, [], False),  # met only a backend that is gone: it may have been another profile's
    ([_HERE], True, [], True),  # the ledger places the met backend in this home
    ([_GONE, _HERE], True, [], True),  # one confirmed backend is enough
    ([_GONE], False, ["user/hermes-dashboard"], True),  # this profile's own unit was restarted
])
def test_this_homes_backend_is_moved_only_when_a_met_backend_is_known_to_run_in_it(
        tmp_path, monkeypatch, capsys, runtimes, here_is_live, units, moved):
    """Another profile's isolated dashboard carries no label and is read as `default`. Gone after the update
    with no successor, its home is not known: the dashboard this home runs is named, never moved for it."""
    from hermes_constants import get_hermes_home
    _profiles(monkeypatch, tmp_path, "work")
    _ledger(monkeypatch, *([("dashboard", 8, 9119, get_hermes_home(), "", 100.0)] if here_is_live else []))
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: NOTICE)
    engine = Engine(monkeypatch, get_hermes_home())
    plan = UpdatePlan(profiles=["default", "work"], runtimes=runtimes)
    restart = SimpleNamespace(incomplete=False, restarted_services=units)
    assert update_backend_notice.update_saw_old_backend(plan, restart) is True  # the detection still runs
    update_backend_notice.print_old_backend_notice(plan, restart, update_complete=True)
    out = capsys.readouterr().out
    assert engine.applies == ([TOKEN] if moved else []) and NOTICE in out
    assert ("Moving it to the gateway now" in out) is moved and ("could not confirm" in out) is not moved
    assert moved or ("To move it yourself:" in out and "gateway migrate --backends --apply\n" in out)


def test_an_unconfirmed_home_does_not_stop_other_profiles_and_adds_no_reason_of_its_own(tmp_path, monkeypatch,
                                                                                         capsys):
    from hermes_constants import get_hermes_home
    _profiles(monkeypatch, tmp_path, "work", "other")
    work, other, home = tmp_path / "work", tmp_path / "other", get_hermes_home()
    _ledger(monkeypatch, ("dashboard", 9, 9400, work, "", 100.0))
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: NOTICE)
    engine = Engine(monkeypatch, home)
    plan = UpdatePlan(profiles=["default", "work", "other"], runtimes=[
        _GONE, RuntimeRecord("dashboard", "default", 9, "manual-serve", detail={"port": 9400, "create_time": 100.0}),
        RuntimeRecord("dashboard", "other", 10, "manual-serve")])
    update_backend_notice.print_old_backend_notice(plan, _restart(), update_complete=True)
    out = capsys.readouterr().out
    assert engine.homes == [home, work, other] and engine.applies == [TOKEN]  # only work's, the confirmed one
    assert json.loads((work / "backend_migration.json").read_text(encoding="utf-8")) == {"state": "done"}
    assert out.count("could not confirm") == 2 and out.count("Moving it to the gateway now") == 1
    # Where nothing would be moved anyway, the reason printed is that one, as for a confirmed home.
    update_backend_notice.print_old_backend_notice(UpdatePlan(runtimes=[_GONE]), None)
    assert capsys.readouterr().out == f"\n{NOTICE}\n"
    monkeypatch.setattr(mig, "opted_out", lambda _home: True)
    for restart, complete, why in ((_restart(incomplete=True), None, "did not finish"),
                                   (_restart(), True, f"gateway.{mig.OPT_OUT_KEY} is false")):
        update_backend_notice.print_old_backend_notice(UpdatePlan(runtimes=[_GONE]), restart, update_complete=complete)
        out = capsys.readouterr().out
        assert NOTICE in out and why in out and "could not confirm" not in out
    engine.data = _plan(nothing_to_do=True, steps=[], old_backend=None)  # no old backend left in this home
    monkeypatch.setattr(mig, "opted_out", lambda _home: False)
    update_backend_notice.print_old_backend_notice(UpdatePlan(runtimes=[_GONE]), _restart(), update_complete=True)
    assert capsys.readouterr().out == f"\n{NOTICE}\n" and engine.applies == [TOKEN]
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: None)  # nor found by the detection
    update_backend_notice.print_old_backend_notice(UpdatePlan(runtimes=[_GONE]), _restart(), update_complete=True)
    assert capsys.readouterr().out == "" and engine.applies == [TOKEN]


def _two_isolated_dashboards(work_label):
    """Two profiles' isolated dashboards on different addresses with the same port number."""
    return UpdatePlan(profiles=["default", "work"], runtimes=[
        RuntimeRecord("dashboard", "default", 11, "launchd",
                      detail={"host": "127.0.0.1", "port": 9119, "create_time": 100.0}),
        RuntimeRecord("dashboard", work_label, 12, "launchd",
                      detail={"host": "127.0.0.2", "port": 9119, "create_time": 100.0})])


@pytest.mark.parametrize("work_label", ["default", "work"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("work_restarted", [True, False])
def test_two_profiles_backends_on_one_port_are_both_found_whatever_the_ledger_order(tmp_path, monkeypatch, work_label,
                                                                                   reverse, work_restarted):
    """A restarted backend's successor is the one live row with the same kind, bind address AND port: the port
    alone gave both backends to whichever row came first and dropped the other home."""
    from hermes_constants import get_hermes_home
    _profiles(monkeypatch, tmp_path, "work")
    work = tmp_path / "work"
    rows = [("dashboard", 111, 9119, get_hermes_home(), "127.0.0.1", 200.0),
            ("dashboard", 112, 9119, work, "127.0.0.2", 200.0) if work_restarted else
            ("dashboard", 12, 9119, work, "127.0.0.2", 100.0)]
    _ledger(monkeypatch, *(reversed(rows) if reverse else rows))
    plan = _two_isolated_dashboards(work_label)
    assert update_backend_notice.update_saw_old_backend(plan, _restart()) is True
    assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == (("work", work),)


def test_a_reused_pid_is_not_the_backend_the_update_met(tmp_path, monkeypatch):
    """Another profile's process now holds the PID (another creation time, another address): the met backend's
    home is not known, so it is judged as before the ledger was read: this profile's, by its label."""
    _profiles(monkeypatch, tmp_path, "work")
    plan = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord(
        "dashboard", "default", 7, "manual-serve", detail={"host": "127.0.0.1", "port": 9119, "create_time": 100.0})])
    _ledger(monkeypatch, ("dashboard", 7, 9300, tmp_path / "work", "127.0.0.2", 500.0))
    assert update_backend_notice.update_saw_old_backend(plan, _restart()) is True
    assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == ()


def test_two_possible_successors_are_not_guessed_between(tmp_path, monkeypatch):
    """Two live rows on the met backend's address and port: neither is taken, whichever comes first."""
    from hermes_constants import get_hermes_home
    _profiles(monkeypatch, tmp_path, "work")
    plan = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord(
        "dashboard", "default", 7, "manual-serve", detail={"host": "0.0.0.0", "port": 9119, "create_time": 100.0})])
    rows = [("dashboard", 71, 9119, tmp_path / "work", "0.0.0.0", 200.0),
            ("dashboard", 70, 9119, get_hermes_home(), "0.0.0.0", 200.0)]
    for ordered in (rows, rows[::-1]):
        _ledger(monkeypatch, *ordered)
        assert update_backend_notice.update_saw_old_backend(plan, _restart()) is True
        assert update_backend_notice.sibling_profiles_with_old_backend(plan, _restart()) == ()


@pytest.mark.parametrize("error", [RuntimeError("boom"), SystemExit(3)])
def test_a_failing_move_never_fails_the_update_and_still_prints_the_notice(monkeypatch, capsys, error):
    monkeypatch.setattr(update_backend_notice, "update_saw_old_backend", lambda plan, restart: True)
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: NOTICE)

    def broken(*args, **kwargs):
        raise error
    monkeypatch.setattr(mig, "move_or_explain", broken)
    update_backend_notice.print_old_backend_notice(UpdatePlan(runtimes=[RuntimeRecord("serve", "default", 7,
                                                                                      "manual-serve")]),
                                                   _restart(), update_complete=True)
    out = capsys.readouterr().out
    assert NOTICE in out and "Not moved automatically:" in out


def test_the_tail_passes_the_update_outcome(monkeypatch):
    seen = {}
    monkeypatch.setattr(update_backend_notice, "update_saw_old_backend", lambda plan, restart: True)
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: NOTICE)
    monkeypatch.setattr(mig, "move_or_explain", lambda home, notice, restart, **kw: seen.update(kw, notice=notice))
    plan = UpdatePlan()
    update_backend_notice.print_old_backend_notice(plan, _restart(), update_complete=False)
    assert seen == {"update_complete": False, "siblings": (), "notice": NOTICE, "unconfirmed": (),
                    "own_confirmed": False}


def test_the_plan_json_is_found_after_other_output():
    assert mig._parse("note: something\n" + json.dumps({"plan": {"a": 1}}, indent=2)) == {"plan": {"a": 1}}
    assert mig._parse("no json here") is None


def test_the_real_dry_run_on_a_home_without_a_backend_has_nothing_to_move(tmp_path, monkeypatch):
    from tests.gateway.fixtures.local_recovery_probe import child_env
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    code = ("import json, sys; from pathlib import Path; from hermes_cli import update_backend_migration as m; "
            "print('RESULT ' + json.dumps(m.dry_run(Path(sys.argv[1]))))")
    res = subprocess.run([sys.executable, "-c", code, str(home)], env=env, capture_output=True, text=True,
                         timeout=180, check=False)
    line = next((ln for ln in res.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert line is not None, res.stderr[-2000:]
    data, why = json.loads(line[len("RESULT "):])
    assert why == "" and data["plan"]["nothing_to_do"] is True
    assert mig.plan_refusal(data, home) == ("", None)
    assert not (home / "backend_migration.json").exists()


def _status_child(tmp_path, sticky: str, target: str) -> dict:
    """The real ``--status --json`` child the hook runs for *target* (``default`` or a profile name) in a root whose
    sticky active profile is *sticky*; each profile's manifest names its own profile."""
    from tests.gateway.fixtures.local_recovery_probe import child_env
    user, root = tmp_path / "user", tmp_path / "user" / ".hermes"
    root.mkdir(parents=True)
    homes = {"default": root}
    for name in {sticky, target} - {"default"}:
        homes[name] = root / "profiles" / name
        homes[name].mkdir(parents=True)
        (homes[name] / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n", encoding="utf-8")
    (root / "active_profile").write_text(f"{sticky}\n", encoding="utf-8")
    for name, home in homes.items():
        if name != target:
            (home / "backend_migration.json").write_text(json.dumps({
                "state": "restored", "message": f"manifest of {name}", "steps": [], "old_backend": {}, "gateway": {},
                "backups": {}, "dial": {}}), encoding="utf-8")
    env = child_env()
    for key in ("HERMES_SUPERVISED_CHILD", "HERMES_S6_SUPERVISED_CHILD", "HERMES_GATEWAY_EXTERNAL_SUPERVISOR",
                "HERMES_GATEWAY_PROFILE_PIN", "INVOCATION_ID"):
        env.pop(key, None)
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(root), XDG_CONFIG_HOME=str(user / "cfg"),
               XDG_STATE_HOME=str(user / "state"), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    code = ("import json, sys; from pathlib import Path; from hermes_cli import update_backend_migration as m; "
            "print('RESULT ' + json.dumps(m._run_json(Path(sys.argv[1]), m._STATUS_ARGS, 120, 'the status')))")
    res = subprocess.run([sys.executable, "-c", code, str(homes[target])], env=env, capture_output=True, text=True,
                         timeout=180, check=False)
    line = next((ln for ln in res.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert line is not None, res.stderr[-2000:]
    data, why = json.loads(line[len("RESULT "):])
    assert why == "", why
    return data


@pytest.mark.parametrize("sticky, target", [("work", "default"), ("other", "work")])
def test_every_child_acts_on_its_own_profile_whatever_profile_is_sticky(tmp_path, sticky, target):
    """Only the target has no manifest: a child that followed the sticky profile would read that one's."""
    assert _status_child(tmp_path, sticky, target)["state"] == "none"


def test_children_name_the_profile_the_way_the_printed_steps_do(tmp_path, monkeypatch):
    import hermes_constants
    root = tmp_path / "root"
    (root / "profiles" / "work").mkdir(parents=True)
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)
    assert mig._target(root) == (str(root), ("-p", "default"))
    assert mig._target(root / "profiles" / "work") == (str(root), ("-p", "work"))
    loose = tmp_path / "loose"
    assert mig._target(loose) == (str(loose), ())
    assert mig._child_env(root / "profiles" / "work")["HERMES_HOME"] == str(root)
    cmd = mig._command(root, mig._STATUS_ARGS)
    assert cmd[-len(mig._STATUS_ARGS) - 2:] == ["-p", "default", *mig._STATUS_ARGS]
    named = mig._command(root, ("-p", "work", *mig._STATUS_ARGS))
    assert named.count("-p") == 1


def test_another_profiles_child_sees_none_of_this_profiles_env_file(tmp_path, monkeypatch):
    """The update loaded its own profile's .env at startup: a child for another profile sees what a standalone
    `hermes -p NAME` would (the engine reads HERMES_DASHBOARD_BASIC_AUTH_SECRET from its environment), while
    this profile's own child keeps it."""
    import hermes_constants
    root = tmp_path / "root"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / ".env").write_text("HERMES_DASHBOARD_BASIC_AUTH_SECRET=launch-secret\n", encoding="utf-8")
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_SECRET", "launch-secret")
    assert "HERMES_DASHBOARD_BASIC_AUTH_SECRET" not in mig._child_env(work)
    assert mig._child_env(root)["HERMES_DASHBOARD_BASIC_AUTH_SECRET"] == "launch-secret"


_STARTING = ("The old backend runs but does not return a usable GET /api/health response on 127.0.0.1:9230, so its "
             "working state cannot be recorded before a move.")


class _Clock:
    """``time`` for the module under test: ``sleep`` advances ``monotonic``, so waits are measured, not slept."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    time = monotonic  # write_record's timestamp

    def sleep(self, seconds):
        self.now += seconds


def test_a_backend_the_update_just_restarted_is_given_time_to_answer(tmp_path, monkeypatch, capsys):
    """The update's cleanup restarts the backend it stopped just before this step (Windows: about 20 s to
    answer): a plan that names only the health check is asked again instead of read as a refusal."""
    engine = Engine(monkeypatch, tmp_path)
    answers = [_plan(blockers=[_STARTING], steps=[]), _plan(blockers=[_STARTING], steps=[]), _plan()]

    def dry_run(home, timeout=None):
        engine.dry_runs += 1
        return answers.pop(0), ""

    monkeypatch.setattr(mig, "dry_run", dry_run)
    monkeypatch.setattr(mig, "time", _Clock())
    _move(tmp_path)
    assert engine.applies == [TOKEN] and engine.dry_runs == 3
    assert "Moving it to the gateway now" in capsys.readouterr().out


def test_a_backend_that_never_answers_is_not_moved_after_the_wait(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=[_STARTING], steps=[]))
    clock = _Clock()
    monkeypatch.setattr(mig, "time", clock)
    _move(tmp_path, budget=mig.Budget(10_000))
    assert engine.applies == []
    assert engine.dry_runs == 1 + int(mig._STARTING_WAIT_SECONDS / mig._POLL_SECONDS)
    assert clock.now - 1000.0 == pytest.approx(mig._STARTING_WAIT_SECONDS)
    assert "does not return a usable GET /api/health" in capsys.readouterr().out


def test_any_other_blocker_is_not_waited_for(tmp_path, monkeypatch):
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=[_STARTING, "1 turn(s) are running"], steps=[]))
    clock = _Clock()
    clock.sleep = lambda s: pytest.fail("waited for a real blocker")
    monkeypatch.setattr(mig, "time", clock)
    _move(tmp_path)
    assert engine.applies == [] and engine.dry_runs == 1


def _a_dashboard_the_update_met(monkeypatch):
    """An update that met this profile's dashboard, with a clean plan: on an ordinary install it is moved."""
    from hermes_constants import get_hermes_home
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: NOTICE)
    _ledger(monkeypatch, ("dashboard", 7, 9119, get_hermes_home()))  # it runs in this home
    return UpdatePlan(profiles=["default"], runtimes=[RuntimeRecord("dashboard", "default", 7, "systemd")])


@pytest.mark.parametrize("stamp", ["nous_cloud", " NOUS_CLOUD "])
def test_an_agent_hermes_cloud_runs_is_left_exactly_as_it_is(tmp_path, monkeypatch, capsys, stamp):
    """The Cloud Portal talks to the agent's `hermes dashboard`: the update neither moves it nor tells the
    user to. Nothing is looked for, planned, started, printed or recorded, on the first update or a later one."""
    monkeypatch.setenv("HERMES_HOSTING", stamp)
    engine = Engine(monkeypatch, tmp_path)
    plan = _a_dashboard_the_update_met(monkeypatch)
    monkeypatch.setattr(update_backend_notice, "old_backend_notice", lambda: pytest.fail("looked for a backend"))
    monkeypatch.setattr(mig, "_run_json", lambda *a, **kw: pytest.fail("started a child"))
    monkeypatch.setattr(mig, "opted_out", lambda home: pytest.fail("read the opt-out"))
    for _update in range(2):
        update_backend_notice.print_old_backend_notice(plan, _restart(), update_complete=True)
        update_backend_notice.print_old_backend_notice(plan, _restart(incomplete=True))
        mig.move_or_explain(tmp_path, NOTICE, _restart(), update_complete=True, siblings=(("work", tmp_path),))
    assert capsys.readouterr().out == ""
    assert engine.dry_runs == 0 and engine.applies == []
    assert not (tmp_path / "logs").exists() and not (tmp_path / "backend_migration.json").exists()


@pytest.mark.parametrize("stamp", ["self_hosted", "", None, "nous_cloud_staging"])
def test_any_other_install_is_moved_as_before(tmp_path, monkeypatch, capsys, stamp):
    if stamp is None:
        monkeypatch.delenv("HERMES_HOSTING", raising=False)
    else:
        monkeypatch.setenv("HERMES_HOSTING", stamp)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    engine = Engine(monkeypatch, tmp_path)
    plan = _a_dashboard_the_update_met(monkeypatch)
    update_backend_notice.print_old_backend_notice(plan, _restart(), update_complete=True)
    out = capsys.readouterr().out
    assert engine.applies == [TOKEN] and NOTICE in out and "✓ Moved:" in out
    assert _record(tmp_path)["outcome"] == "moved"


def test_declining_fresh_gateway_service_install_does_not_block_replacing_an_old_backend_service(
    tmp_path, monkeypatch, capsys,
):
    """Replacing an already-installed serve/dashboard background service during `hermes update` is a 1-for-1
    service swap governed by `gateway.auto_old_backend_migration: false`, not fresh-install
    `gateway.service_install_choice: decline`."""
    import hermes_constants

    (tmp_path / "config.yaml").write_text("gateway:\n  service_install_choice: decline\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    real_opted_out = mig.opted_out
    engine = Engine(monkeypatch, tmp_path)
    monkeypatch.setattr(mig, "opted_out", real_opted_out)

    assert mig.opted_out(tmp_path) is False
    _move(tmp_path)
    assert engine.applies == [TOKEN]
    assert "✓ Moved:" in capsys.readouterr().out
    assert _record(tmp_path)["outcome"] == "moved"

    # Opting out of automatic backend migration still holds the swap even with the same service choice.
    (tmp_path / "backend_migration.json").unlink()
    (tmp_path / "config.yaml").write_text(
        "gateway:\n  service_install_choice: decline\n  auto_old_backend_migration: false\n", encoding="utf-8",
    )
    assert mig.opted_out(tmp_path) is True
    _move(tmp_path)
    assert engine.applies == [TOKEN]
    assert "gateway.auto_old_backend_migration is false" in capsys.readouterr().out


def test_system_unit_gateway_blocker_leaves_the_backend_alone(tmp_path, monkeypatch, capsys):
    """When a systemd system unit runs this home's gateway (#167164), the engine's dry run blocks the move
    with by-hand steps; `hermes update` refuses without starting `--apply` and prints the blocker."""
    blocker = (
        "This home's gateway runs as the systemd system unit hermes@agent.service (pid 123), and this "
        "command changes no system unit. Move by hand: remove the old backend from hermes@agent.service "
        "(or stop it), set webapp.enabled/host/port to its address, then run `sudo systemctl "
        "restart hermes@agent.service`. Nothing changed."
    )
    engine = Engine(monkeypatch, tmp_path, _plan(blockers=[blocker], steps=[]))
    _move(tmp_path)
    assert engine.applies == []
    out = capsys.readouterr().out
    assert NOTICE in out and "systemd system unit hermes@agent.service" in out
    assert _record(tmp_path)["outcome"] == "not_moved"
