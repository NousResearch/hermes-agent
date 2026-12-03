"""``hermes update`` moves an old dashboard/serve backend to the gateway by itself only when the move's own plan
is clean, and otherwise prints the old-backend notice with why it did not (``update_backend_migration``).

The engine is a child process (``gateway migrate --backends --apply ...``); these tests replace that child
with recorded calls, and one test runs the real dry run on an empty home.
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
            "steps": [{"name": "preflight", "title": "check"}]}
    plan.update(overrides)
    return {"applied": False, "dry_run": True, "steps": plan["steps"], "plan": plan,
            "expect_token": TOKEN if plan["steps"] else None}


class Engine:
    """Stands in for the two engine children: the dry run answers *data*, the apply exits *code* and, on 0,
    writes the ``done`` record the real engine writes."""

    def __init__(self, monkeypatch, home: Path, data=None, code: int | None = 0):
        self.home, self.data, self.code = home, data if data is not None else _plan(), code
        self.dry_runs, self.applies = 0, []
        monkeypatch.setattr(mig, "dry_run", self._dry_run)
        monkeypatch.setattr(mig, "_apply", self._apply)
        monkeypatch.setattr(mig, "opted_out", lambda _home: False)

    def _dry_run(self, home):
        self.dry_runs += 1
        return (self.data, "") if self.data else (None, "the dry run printed no plan (exit 1)")

    def _apply(self, home, token):
        self.applies.append(token)
        if self.code == 0:
            (Path(home) / "backend_migration.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
        return self.code


def _restart(incomplete=False):
    return SimpleNamespace(incomplete=incomplete)


def _move(home, restart=None, update_complete: bool | None = True):
    mig.move_or_explain(home, NOTICE, _restart() if restart is None else restart, update_complete=update_complete)


def test_a_clean_plan_is_applied_once_with_its_token_and_the_next_update_leaves_it_alone(tmp_path, monkeypatch,
                                                                                         capsys):
    engine = Engine(monkeypatch, tmp_path)
    _move(tmp_path)
    assert engine.applies == [TOKEN]
    out = capsys.readouterr().out
    assert "Moving the old backend on 0.0.0.0:9119 to the gateway" in out
    assert "gateway.auto_old_backend_migration: false" in out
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


def test_a_backend_the_plan_moves_by_hand_is_left_to_the_user(tmp_path, monkeypatch, capsys):
    unsupported = [{"supervisor": "s6", "instructions": "The backend is an s6 slot declared by the container image."}]
    engine = Engine(monkeypatch, tmp_path, _plan(unsupported=unsupported, steps=[]))
    _move(tmp_path)
    assert engine.applies == []
    out = capsys.readouterr().out
    assert "moved by hand, not by `hermes update`: The backend is an s6 slot" in out
    assert "To move it yourself" not in out  # the dry run's steps, named in the notice, are the way


def test_nothing_to_move_prints_the_notice_as_before(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path, _plan(nothing_to_do=True, steps=[]))
    _move(tmp_path)
    assert engine.applies == [] and capsys.readouterr().out == f"\n{NOTICE}\n"


def test_a_dry_run_without_a_plan_moves_nothing(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path, data={})
    engine.data = None
    _move(tmp_path)
    assert engine.applies == [] and "the dry run printed no plan" in capsys.readouterr().out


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
    assert "the update did not finish on the new code" in capsys.readouterr().out


@pytest.mark.parametrize("followups, moves", [([], True), ([{"step": "gateway_restart"}], False),
                                               ([{"step": "build"}], False), ([{"step": "desktop"}], True)])
def test_an_older_release_tail_is_judged_by_its_receipt(tmp_path, monkeypatch, followups, moves):
    import hermes_cli.update_receipt as receipt
    monkeypatch.setattr(receipt, "read_latest_receipt", lambda: {"followups": followups})
    engine = Engine(monkeypatch, tmp_path)
    _move(tmp_path, update_complete=None)
    assert bool(engine.applies) is moves


@pytest.mark.parametrize("code, says", [
    (4, "rolled back"), (5, "rollback did not finish"), (3, "refused when it checked again"),
    (8, "changed while the update checked it"), (9, "exited 9"),
])
def test_a_failed_move_says_what_state_it_left(tmp_path, monkeypatch, capsys, code, says):
    Engine(monkeypatch, tmp_path, code=code)
    _move(tmp_path)
    out = capsys.readouterr().out
    assert says in out and "--backends --status" in out


def test_a_move_past_the_wait_is_left_running(tmp_path, monkeypatch, capsys):
    Engine(monkeypatch, tmp_path, code=None)
    _move(tmp_path)
    assert "still running" in capsys.readouterr().out


def test_without_an_update_outcome_only_the_notice_is_printed(tmp_path, monkeypatch, capsys):
    engine = Engine(monkeypatch, tmp_path)
    mig.move_or_explain(tmp_path, NOTICE, None, update_complete=None)
    assert engine.dry_runs == 0 and capsys.readouterr().out == f"\n{NOTICE}\n"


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
    update_backend_notice.print_old_backend_notice(UpdatePlan(), _restart(), update_complete=False)
    assert seen == {"update_complete": False, "notice": NOTICE}


def test_the_plan_json_is_found_after_other_output():
    assert mig._parse("note: something\n" + json.dumps({"plan": {"a": 1}}, indent=2)) == {"plan": {"a": 1}}
    assert mig._parse("no json here") is None


def test_the_real_dry_run_on_a_home_without_a_backend_has_nothing_to_move(tmp_path, monkeypatch):
    from tests.gateway.fixtures.local_recovery_probe import child_env
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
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
