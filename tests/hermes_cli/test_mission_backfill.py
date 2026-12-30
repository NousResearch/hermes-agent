"""C20 tests: owner-run mission back-fill tool (hermes_cli/mission_backfill.py) on scratch stores."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import mission_backfill as bf
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, TitleSource


def _store(tmp_path, profile):
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "profiles" / profile
    home.mkdir(parents=True, exist_ok=True)
    return open_persistence(profile_scope(home=home), eager=True), home / "state.db"


def _mission(tmp_path, slug, verdict=None, log_verdict=None):
    root = tmp_path / "plans" / "2026-12"
    mdir = root / f"2026-12-20_1000_{slug}"
    (mdir / "run").mkdir(parents=True, exist_ok=True)
    state = {"cycle": 1}
    if verdict:
        state["verdict"] = verdict
    (mdir / "run" / "state.json").write_text(json.dumps(state), encoding="utf-8")
    if log_verdict:
        (mdir / "run" / "supervisor.log").write_text(
            f"[2026-12-20 10:00] verdict | {log_verdict} (directive 0001 <- x.md)\n", encoding="utf-8")
    return mdir


def test_slug_and_label_derivation_rules():
    assert bf.slug_from_cwd("/home/u/plans/2026-12/2026-12-20_1000_demo-mission/run") == "demo-mission"
    assert bf.slug_from_cwd("/tmp/elsewhere") is None
    assert bf.slug_from_cwd(None) is None
    assert bf.role_for("mission-executor", "oneshot") == "executor"
    assert bf.role_for("mission-evaluator", "oneshot") == "evaluator"
    assert bf.role_for("mission-executor", "subagent") == "subagent"
    assert bf.role_for("default", "oneshot") is None
    assert bf.derive_label("demo", "executor") == "mission demo — executor"
    assert bf.derive_label("demo", "evaluator") == "mission demo — evaluator"
    assert bf.derive_label("demo", "subagent", "Audit the router table") == "mission demo — Audit the router table"
    assert bf.derive_label("demo", "subagent") == "mission demo — subagent"
    long = bf.derive_label("demo", "subagent", "x" * 300, max_length=60)
    assert len(long) == 60


def test_verdict_sources_state_json_and_supervisor_log(tmp_path):
    m1 = _mission(tmp_path, "m1", verdict="GOAL_MET")
    m2 = _mission(tmp_path, "m2", log_verdict="BLOCKED")
    m3 = _mission(tmp_path, "m3", log_verdict="CONTINUE")
    assert bf.read_verdict(m1) == "GOAL_MET"
    assert bf.read_verdict(m2) == "BLOCKED"
    assert bf.read_verdict(m3) == "CONTINUE"
    found = bf.discover_missions(tmp_path / "plans")
    assert set(found) == {"m1", "m2", "m3"}
    assert found["m1"].verdict == "GOAL_MET"


def test_plan_derivation_over_a_synthetic_mission_tree(tmp_path):
    mdir = _mission(tmp_path, "demo", verdict="GOAL_MET")
    exec_store, exec_db = _store(tmp_path, "mission-executor")
    exec_store.sessions.create(NewSession(session_id="ex-1", source="oneshot", cwd=str(mdir / "run")))
    exec_store.sessions.create(NewSession(session_id="ex-2", source="oneshot", cwd=str(mdir / "run")))
    exec_store.sessions.set_title("ex-2", "Operator title")
    exec_store.sessions.create(NewSession(session_id="kid-1", source="subagent", parent_session_id="ex-1",
                                           cwd=str(mdir / "run")))
    exec_store.messages.append("kid-1", NewMessage(role="user", content="Audit the router table\nmore"))
    exec_store.sessions.create(NewSession(session_id="stray-1", source="oneshot", cwd="/tmp/elsewhere"))
    exec_store.close()

    ev_store, ev_db = _store(tmp_path, "mission-evaluator")
    ev_store.sessions.create(NewSession(session_id="ev-1", source="oneshot", cwd=str(mdir)))
    ev_store.close()

    missions = bf.discover_missions(tmp_path / "plans")
    rows, handle = bf.plan_store(exec_db, missions)
    handle.close()
    by_id = {r.session_id: r for r in rows}
    assert by_id["ex-1"].action == "title" and by_id["ex-1"].label == "mission demo — executor"
    assert by_id["ex-2"].action == "skip-titled"
    assert by_id["kid-1"].action == "title" and by_id["kid-1"].label == "mission demo — Audit the router table"
    assert by_id["stray-1"].action == "report-unattributed" and by_id["stray-1"].label is None
    ev_rows, ev_handle = bf.plan_store(ev_db, missions)
    ev_handle.close()
    ev = {r.session_id: r for r in ev_rows}
    assert ev["ev-1"].action == "title" and ev["ev-1"].label == "mission demo — evaluator"


def test_dry_run_writes_nothing(tmp_path):
    mdir = _mission(tmp_path, "demo", verdict="GOAL_MET")
    store, db = _store(tmp_path, "mission-executor")
    store.sessions.create(NewSession(session_id="ex-1", source="oneshot", cwd=str(mdir)))
    store.close()
    rc = bf.main(["--store", str(db), "--missions-root", str(tmp_path / "plans")])
    assert rc == 0
    store, _ = _store(tmp_path, "mission-executor")
    assert store.sessions.get("ex-1").title is None
    assert store.sessions.get("ex-1").archived is False
    store.close()


def test_apply_writes_derived_titles_and_is_idempotent(tmp_path):
    mdir = _mission(tmp_path, "demo", verdict="GOAL_MET")
    store, db = _store(tmp_path, "mission-executor")
    store.sessions.create(NewSession(session_id="ex-1", source="oneshot", cwd=str(mdir)))
    store.sessions.create(NewSession(session_id="ex-2", source="oneshot", cwd=str(mdir)))
    store.sessions.set_title("ex-2", "Operator title")
    store.close()

    args = ["--store", str(db), "--missions-root", str(tmp_path / "plans"), "--apply"]
    assert bf.main(args) == 0
    store, _ = _store(tmp_path, "mission-executor")
    r1 = store.sessions.get("ex-1")
    assert r1.title == "mission demo — executor"
    assert r1.title_source is TitleSource.DERIVED
    assert r1.display_name is None
    assert store.sessions.get("ex-2").title == "Operator title"
    store.close()

    # second run: nothing to write (idempotent)
    missions = bf.discover_missions(tmp_path / "plans")
    rows, handle = bf.plan_store(db, missions)
    assert [r.action for r in rows if r.session_id == "ex-1"] == ["skip-titled"]
    done = bf.apply_titles(rows, handle)
    assert done == []
    handle.close()


def test_sweep_archives_only_completed_missions_and_restores(tmp_path):
    done_dir = _mission(tmp_path, "done", verdict="GOAL_MET")
    esc_dir = _mission(tmp_path, "esc", log_verdict="ESCALATE")
    run_dir = _mission(tmp_path, "running", log_verdict="CONTINUE")
    store, db = _store(tmp_path, "mission-executor")
    store.sessions.create(NewSession(session_id="d-1", source="oneshot", cwd=str(done_dir)))
    store.messages.append("d-1", NewMessage(role="user", content="hello"))
    store.sessions.create(NewSession(session_id="e-1", source="oneshot", cwd=str(esc_dir)))
    store.sessions.create(NewSession(session_id="r-1", source="oneshot", cwd=str(run_dir)))
    store.close()

    assert bf.main(["--store", str(db), "--missions-root", str(tmp_path / "plans"), "--archive-completed"]) == 0
    store, _ = _store(tmp_path, "mission-executor")
    assert store.sessions.get("d-1").archived is True
    assert store.sessions.get("e-1").archived is False
    assert store.sessions.get("r-1").archived is False
    # transcript still readable after archive
    msgs = store.messages.read_conversation("d-1")
    assert any((m.as_openai_message() if hasattr(m, "as_openai_message") else m).get("role") == "user" for m in msgs)
    # restore round-trip (the rollback path)
    store.sessions.set_archived("d-1", False)
    assert store.sessions.get("d-1").archived is False
    store.close()

    # second sweep: d-1 already archived -> not flipped again
    missions = bf.discover_missions(tmp_path / "plans")
    rows, handle = bf.plan_store(db, missions)
    done = bf.sweep_archived(rows, handle)
    assert [s for s, _v, _c in done] == ["d-1"]  # skipped: archived
    handle.close()


def test_missing_store_is_non_fatal(tmp_path, capsys):
    rc = bf.main(["--store", str(tmp_path / "nope" / "state.db"), "--missions-root", str(tmp_path / "plans")])
    assert rc == 0
    err = capsys.readouterr().err
    assert "missing" in err
