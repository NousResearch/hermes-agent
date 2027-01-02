"""Behavior tests for HADESK-425 backend update wait/cancel/force endpoints and helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hermes_cli.web_routers import actions, update_wait


def _seed_profile_db(profile_home: Path, session_id: str, title: str, session_key: str | None = None) -> None:
    profile_home.mkdir(parents=True, exist_ok=True)
    db_path = profile_home / "state.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, title TEXT, session_key TEXT, "
            "started_at REAL, last_activity_at REAL)"
        )
        conn.execute(
            "INSERT INTO sessions (id, title, session_key, started_at, last_activity_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, title, session_key, 100.0, 200.0),
        )
        conn.commit()
    finally:
        conn.close()


def test_dedupe_drain_heartbeat_lines_keeps_only_latest_block_and_preserves_context() -> None:
    lines = [
        "=== hermes-update started 2026-12-05 02:41:55 abcdef0123456789abcdef0123456789 ===",
        "→ Fetching updates...",
        "→ Found 23 new commit(s)",
        "  ⏳ still waiting for idle — 1855s left of this wait (live work is never interrupted)",
        "     waiting on 2 active work unit(s):",
        "       • chat turn agent:dev:local:dm:local-1 pid 10, running 10m00s",
        "     finish or kill the work above to restart now, or `hermes update --force` to stop it now",
        "  ⏳ still waiting for idle — 1825s left of this wait (live work is never interrupted)",
        "     waiting on 1 active work unit(s):",
        "       • chat turn agent:dev:local:dm:local-1 pid 10, running 10m30s",
        "     finish or kill the work above to restart now, or `hermes update --force` to stop it now",
    ]
    deduped = update_wait.dedupe_drain_heartbeat_lines(lines)
    assert "→ Fetching updates..." in deduped
    assert "→ Found 23 new commit(s)" in deduped
    assert not any("1855s left" in line for line in deduped)
    assert any("1825s left" in line for line in deduped)
    assert len(deduped) == 7


def test_detect_update_wait_state_transitions_at_pause_and_commit_gate(tmp_path: Path) -> None:
    from hermes_cli import update_cancel_gate

    action_id = "b" * 32
    waiting_lines = [
        f"=== hermes-update started 2026-12-05 02:41:55 {action_id} ===",
        "  ⏳ Waiting up to 1885s for in-flight turns on hermes-gateway to finish before the update...",
        "  ⏳ still waiting for idle — 1554s left of this wait",
    ]
    state = update_wait.detect_update_wait_state(waiting_lines, running=True, action_id=action_id, log_dir=tmp_path)
    assert state == {"waiting_for_idle": True, "can_cancel": True, "cancelling": False, "wait_remaining_s": 1554}

    # Commit claim closes cancel immediately even before post-pause log lines flush.
    assert update_cancel_gate.claim_commit(action_id, log_dir=tmp_path) is True
    committed = update_wait.detect_update_wait_state(waiting_lines, running=True, action_id=action_id, log_dir=tmp_path)
    assert committed == {"waiting_for_idle": False, "can_cancel": False, "cancelling": False, "wait_remaining_s": None}

    paused_lines = [*waiting_lines, "  ⏸ Paused for the update: hermes-gateway"]
    post_pause = update_wait.detect_update_wait_state(paused_lines, running=True, action_id="c" * 32, log_dir=tmp_path)
    assert post_pause == {"waiting_for_idle": False, "can_cancel": False, "cancelling": False, "wait_remaining_s": None}

    done = update_wait.detect_update_wait_state(waiting_lines, running=False, action_id="c" * 32, log_dir=tmp_path)
    assert done == {"waiting_for_idle": False, "can_cancel": False, "cancelling": False, "wait_remaining_s": None}


def test_collect_update_active_work_enriches_session_titles_and_filters_restart_safe_cron(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / ".hermes"
    dev_home = root / "profiles" / "dev"
    _seed_profile_db(dev_home, "local-abc123", "Fix Webapp update wait UX")

    monkeypatch.setattr(update_wait, "get_hermes_home", lambda: dev_home)
    monkeypatch.setattr(update_wait, "get_default_hermes_root", lambda home=None: root)
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control",
        lambda home, verb, **_kw: {
            "pid": 4242,
            "active_work": [
                {
                    "kind": "chat",
                    "session": "agent:dev:local:dm:local-abc123",
                    "model": "claude-opus-5-5[1m]",
                    "current_tool": "process_manage",
                    "elapsed_s": 312.4,
                    "waiting_for_user": True,
                    "pid": 4242,
                },
                {
                    "kind": "cron",
                    "job_id": "nightly-safe",
                    "restart_safe": True,
                    "pid": 9999,
                },
            ],
        }
        if Path(home).resolve() == root.resolve()
        else None,
    )

    work = update_wait.collect_update_active_work()
    assert len(work) == 1
    assert work[0]["profile"] == "dev"
    assert work[0]["session_id"] == "local-abc123"
    assert work[0]["title"] == "Fix Webapp update wait UX"
    assert work[0]["waiting_for_user"] is True
    assert work[0]["current_tool"] == "process_manage"


def test_a_source_update_lists_only_the_gateways_it_would_stop(tmp_path, monkeypatch, capsys) -> None:
    """The update leaves another checkout's gateway alone, and one on a home it does not own."""
    from hermes_cli import source_active_work
    other = tmp_path / "profiles" / "other"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(update_wait, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_wait, "get_default_hermes_root", lambda home=None: tmp_path)
    pids = {tmp_path.resolve(): 11, other.resolve(): 22}
    monkeypatch.setattr("gateway.control_socket.query_gateway_control", lambda home, verb, **_kw: {
        "pid": pids[Path(home)], "active_work": [{"kind": "api", "pid": pids[Path(home)]}]})
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_foreign_checkout",
                        lambda pid: "/other/checkout" if pid == 22 else None)
    scope = {tmp_path.resolve(), other.resolve()}
    monkeypatch.setattr("hermes_cli.update_fleet_scope.update_scope_homes", lambda: scope)

    stoppable = {11, 22}

    def discover() -> set[int]:
        print("  ↷ skipping another installation's gateway")  # a notice must not reach the JSON on stdout
        return stoppable

    monkeypatch.setattr("hermes_cli.update_cmd_posix_pause.stoppable_gateway_pids", discover)

    def listed():
        source_active_work.main()
        answer = json.loads(capsys.readouterr().out)
        assert answer["can_stop"] is (bool(answer["active_work"]) and 11 in stoppable)
        return [unit["pid"] for unit in answer["active_work"]]

    assert listed() == [11]
    stoppable.remove(11)  # another supervisor runs it: still named, but the update can only wait
    assert listed() == [11]
    scope.remove(tmp_path.resolve())  # a scratch home nested in the account's: the update owns only itself
    assert listed() == []
    assert [unit["pid"] for unit in update_wait.collect_update_active_work()] == [11, 22]


def test_only_gateways_force_can_stop_count_as_stoppable(monkeypatch) -> None:
    from hermes_cli import update_cmd_posix_pause as pause
    units = [{"pid": 1, "scope": "user"}, {"pid": 2, "scope": "system"}]
    monkeypatch.setattr(pause, "_discover_systemd", lambda: units)
    monkeypatch.setattr(pause, "_discover_launchd", lambda: [{"pid": 3}])
    bare = [{"pid": 4}, *({"pid": pid, "unpausable": True} for pid in (5, 6, 7))]
    monkeypatch.setattr(pause, "_discover_bare", lambda _services: (bare, []))
    # 5 runs under another supervisor; 6 under the wrapper of launchd job 3; 7 under system unit 2.
    monkeypatch.setattr("hermes_cli.dashboard_procs._process_ancestors", {5: [99], 6: [30, 3], 7: [2]}.get)
    monkeypatch.setattr(pause, "_manage_cmd", lambda scope: ["systemctl"] if scope == "user" else None)
    assert pause.stoppable_gateway_pids() == {1, 3, 4, 6}


def test_work_without_a_name_of_its_own_is_left_for_the_client_to_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Desktop names these in the user's language, from the kind and the side prompt's thread."""
    monkeypatch.setattr(update_wait, "get_default_hermes_root", lambda home=None: tmp_path)
    units = [{"kind": "api"}, {"kind": "side_agent", "thread": "side-agent-bg_1a2b3c"},
             {"kind": "side_agent", "thread": "side-agent-btw_4d5e6f"}]
    monkeypatch.setattr("gateway.control_socket.query_gateway_control",
                        lambda home, verb, **_kw: {"pid": 1, "active_work": [{**unit, "pid": 1} for unit in units]})

    work = update_wait.collect_gateway_active_work([tmp_path], timeout=1.0)

    assert [(unit["kind"], unit["title"], unit["work_id"]) for unit in work] == [
        ("api", None, None),
        ("side_agent", None, "side-agent-bg_1a2b3c"),
        ("side_agent", None, "side-agent-btw_4d5e6f"),
    ]


class _FakeProc:
    def __init__(self, pid: int = 777) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def wait(self, _timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


class _FakeRequest:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    async def json(self) -> dict:
        return self._payload


@pytest.mark.asyncio
async def test_update_force_and_cancel_endpoints_respect_wait_and_commit_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    action_log = log_dir / actions._ACTION_LOG_FILES["hermes-update"]
    update_log = log_dir / "update.log"
    action_id = "a" * 32
    log_contents = (
        f"=== hermes-update started 2026-12-05 02:41:55 {action_id} ===\n"
        "  ⏳ still waiting for idle — 900s left of this wait\n"
        "     waiting on 1 active work unit(s):\n"
        "       • chat turn agent:default:local:dm:local-1 pid 10, running 5m00s\n"
    )
    action_log.write_text(log_contents, encoding="utf-8")
    update_log.write_text(log_contents, encoding="utf-8")

    procs: dict = {}
    ids: dict = {}
    commands: dict = {}
    results: dict = {}
    spawned: list[list[str]] = []

    monkeypatch.setattr(actions, "_ACTION_PROCS", procs)
    monkeypatch.setattr(actions, "_ACTION_IDS", ids)
    monkeypatch.setattr(actions, "_ACTION_COMMANDS", commands)
    monkeypatch.setattr(actions, "_ACTION_RESULTS", results)
    monkeypatch.setattr(actions, "_server_path", lambda name: log_dir if name == "_ACTION_LOG_DIR" else tmp_path)
    monkeypatch.setattr(actions, "is_commit_build", lambda _p: False)
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: False)
    monkeypatch.setattr("hermes_cli.update_contract.evaluate_update_admission", lambda _p: None)
    monkeypatch.setattr("hermes_cli.logs.log_file_path", lambda _name: update_log)
    monkeypatch.setattr(actions, "_latest_update_receipt_summary", lambda _aid=None: None)
    # D4: the status endpoint forwards the dashboard login as actor_subject (Req 17).
    monkeypatch.setattr(update_wait, "collect_update_active_work", lambda **_kw: [{"kind": "chat", "session_id": "local-1"}])

    def _fake_spawn(subcmd, name, **_kw):
        spawned.append(list(subcmd))
        proc = _FakeProc(pid=555)
        procs[name] = proc
        ids[name] = action_id
        return proc

    monkeypatch.setattr(actions, "_spawn_hermes_action", _fake_spawn)

    # 1) Cold force start spawns `hermes update --force`.
    res = await actions.update_hermes(_FakeRequest({"force": True}))
    assert res["ok"] is True
    assert res["forced"] is True
    assert spawned == [["update", "--force"]]

    # 2) While running, GET status returns action_id + waiting_for_idle + can_cancel + active_work.
    status = await actions.get_action_status("hermes-update", lines=200)
    assert status["running"] is True
    assert status["action_id"] == action_id
    assert status["waiting_for_idle"] is True
    assert status["can_cancel"] is True
    assert status["wait_remaining_s"] == 900
    assert status["active_work"] == [{"kind": "chat", "session_id": "local-1"}]

    # 3) Force on an already-running update escalates the waiting gateway instead of spawning twice.
    escalated_calls: list[str | None] = []
    monkeypatch.setattr(
        update_wait,
        "escalate_running_update_force",
        lambda aid=None: (escalated_calls.append(aid) or True),
    )
    already = await actions.update_hermes(_FakeRequest({"force": True}))
    assert already["already_running"] is True
    assert already["forced"] is True
    assert escalated_calls == [action_id]
    assert len(spawned) == 1

    # 4) Cancel while still in pre-pause wait claims the atomic cancel gate and lets the updater exit cleanly.
    from hermes_cli import update_cancel_gate

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    proc = procs["hermes-update"]
    # Wrong action_id is rejected with 409 before touching gate or proc.
    with pytest.raises(HTTPException) as stale_cancel:
        await actions.cancel_hermes_update(_FakeRequest({"action_id": "0" * 32}))
    assert stale_cancel.value.status_code == 409

    cancelled = await actions.cancel_hermes_update(_FakeRequest({"action_id": action_id}))
    assert cancelled == {"ok": True, "cancelled": True, "pending_exit": False}
    assert proc.terminated is False
    assert "hermes-update" not in procs
    # A16: per-action gate and targets files are retired once the updater has exited.
    gp = update_cancel_gate.gate_path(action_id)
    tp = update_cancel_gate.targets_path(action_id)
    assert gp is not None and not gp.exists()
    assert tp is not None and not tp.exists()
    # Greptile P1: another tab polling AFTER cancel already exited and cleared the gate MUST still
    # observe cancelled=True + matching action_id so it aborts Update Everything instead of treating it as a failure.
    post_cancel_status = await actions.get_action_status("hermes-update", lines=200)
    assert post_cancel_status["running"] is False
    assert post_cancel_status["cancelled"] is True
    assert post_cancel_status["action_id"] == action_id

    # 5) Cancel after updater claimed commit is refused with 409 without signalling proc.
    committed_id = "d" * 32
    assert update_cancel_gate.claim_commit(committed_id) is True
    procs["hermes-update"] = _FakeProc(pid=888)
    ids["hermes-update"] = committed_id
    with pytest.raises(HTTPException) as exc:
        await actions.cancel_hermes_update(_FakeRequest({"action_id": committed_id}))
    assert exc.value.status_code == 409
    assert procs["hermes-update"].terminated is False

    # 5b) Cancel after checkout move (`⏸ Paused for the update:`) is also refused with 409.
    procs["hermes-update"] = _FakeProc(pid=889)
    ids["hermes-update"] = "e" * 32
    action_log.write_text(
        action_log.read_text(encoding="utf-8") + "  ⏸ Paused for the update: hermes-gateway\n",
        encoding="utf-8",
    )
    with pytest.raises(HTTPException) as exc2:
        await actions.cancel_hermes_update(_FakeRequest({"action_id": "e" * 32}))
    assert exc2.value.status_code == 409
    assert procs["hermes-update"].terminated is False

    # 6) Non-force update spawn keeps the backwards-compatible response keys (omits "forced").
    procs.clear()
    ids.clear()
    spawned.clear()
    normal = await actions.update_hermes(_FakeRequest({}))
    assert set(normal) == {"ok", "pid", "name", "action_id"}
    assert normal["ok"] is True
    assert normal["pid"] == 555
    assert normal["name"] == "hermes-update"
    assert isinstance(normal["action_id"], str) and normal["action_id"]
    assert "forced" not in normal
    assert spawned == [["update"]]


def test_parse_session_route_maps_default_main_and_literal_main_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / ".hermes"
    main_profile = root / "profiles" / "main"
    _seed_profile_db(root, "local-def", "Default profile chat")
    _seed_profile_db(main_profile, "local-main", "Literal main profile chat")

    assert update_wait.parse_session_route("agent:main:local:dm:local-def") == ("default", "local", "local-def")
    assert update_wait.parse_session_route("agent:main~:local:dm:local-main") == ("main", "local", "local-main")

    monkeypatch.setattr(update_wait, "get_hermes_home", lambda: root)
    monkeypatch.setattr(update_wait, "get_default_hermes_root", lambda home=None: root)
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control",
        lambda home, verb, **_kw: {
            "pid": 100,
            "active_work": [
                {"kind": "chat", "session": "agent:main:local:dm:local-def", "pid": 100},
                {"kind": "chat", "session": "agent:main~:local:dm:local-main", "pid": 100},
            ],
        },
    )

    work = update_wait.collect_update_active_work()
    by_sid = {u["session_id"]: u for u in work}
    assert by_sid["local-def"]["profile"] == "default"
    assert by_sid["local-def"]["title"] == "Default profile chat"
    assert by_sid["local-main"]["profile"] == "main"
    assert by_sid["local-main"]["title"] == "Literal main profile chat"


def test_collect_update_active_work_preserves_named_owners_and_sibling_delegations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / ".hermes"
    dev_home = root / "profiles" / "dev"
    _seed_profile_db(dev_home, "local-managed-1", "Managed worker chat")
    _seed_profile_db(dev_home, "local-exec-1", "Executing session chat")
    _seed_profile_db(dev_home, "local-parent", "Parent delegation chat")

    monkeypatch.setattr(update_wait, "get_hermes_home", lambda: root)
    monkeypatch.setattr(update_wait, "get_default_hermes_root", lambda home=None: root)
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control",
        lambda home, verb, **_kw: {
            "pid": 200,
            "active_work": [
                {"kind": "managed", "session": "local-managed-1", "profile": "dev", "pid": 201},
                {
                    "kind": "session",
                    "session": "local-exec-1",
                    "route": "agent:dev:local:dm:local-exec-1",
                    "pid": 200,
                },
                {
                    "kind": "delegation",
                    "delegation_id": "del-a",
                    "parent_session_id": "local-parent",
                    "session": "local-parent",
                    "route": "agent:dev:local:dm:local-parent",
                    "profile_home": str(dev_home),
                    "goal": "First subagent",
                    "pid": 200,
                },
                {
                    "kind": "delegation",
                    "delegation_id": "del-b",
                    "parent_session_id": "local-parent",
                    "session": "local-parent",
                    "route": "agent:dev:local:dm:local-parent",
                    "profile_home": str(dev_home),
                    "goal": "Second subagent",
                    "pid": 200,
                },
            ],
        },
    )

    work = update_wait.collect_update_active_work()
    assert len(work) == 4
    managed = next(u for u in work if u["kind"] == "managed")
    assert managed["profile"] == "dev"
    assert managed["session_id"] == "local-managed-1"
    assert managed["title"] == "Managed worker chat"

    session_unit = next(u for u in work if u["kind"] == "session")
    assert session_unit["profile"] == "dev"
    assert session_unit["session_id"] == "local-exec-1"
    assert session_unit["title"] == "Executing session chat"

    delegations = [u for u in work if u["kind"] == "delegation"]
    assert len(delegations) == 2
    assert {d["work_id"] for d in delegations} == {"del-a", "del-b"}
    assert all(d["profile"] == "dev" and d["session_id"] == "local-parent" for d in delegations)


def test_arm_commit_point_rolls_back_paused_gateways_when_cancel_won(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import update_cancel_gate, update_cmd_commit, update_cmd_posix_pause

    action_id = "f" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", action_id)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    assert update_cancel_gate.request_cancel(action_id) is True

    rolled_back: list[bool] = []
    armed_obligations: list[bool] = []
    monkeypatch.setattr(update_cmd_posix_pause, "pause_at_commit_point", lambda: None)
    monkeypatch.setattr(update_cmd_posix_pause, "rollback_cancelled_pause", lambda: rolled_back.append(True))
    monkeypatch.setattr(
        update_cmd_commit,
        "arm_commit_obligations",
        lambda *_a, **_kw: armed_obligations.append(True),
    )

    refused = update_cmd_commit.arm_commit_point(
        ["git"], tmp_path, "deadbeef", pre="cafebabe", target="deadbeef", stash=None,
    )
    assert refused == "Update cancelled before modifying files"
    assert rolled_back == [True]
    assert armed_obligations == []


def test_stop_gateways_cancels_pending_pause_and_raises_when_cancel_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import update_cancel_gate, update_cmd_posix_pause, update_pause_record

    action_id = "9" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", action_id)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    assert update_cancel_gate.request_cancel(action_id) is True

    cancelled_homes: list[Path] = []
    monkeypatch.setattr(update_pause_record, "mark_stop_sent", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_posix_pause, "_ask_to_drain", lambda _e: True)
    monkeypatch.setattr(update_cmd_posix_pause, "_drain_budget", lambda: 60.0)
    monkeypatch.setattr(
        "gateway.control_socket.cancel_gateway_update_pause",
        lambda home, timeout=2.0: cancelled_homes.append(home) or {"cancelled": True},
    )

    gw_cancelled = tmp_path / "gw-cancelled"
    gw_teardown = tmp_path / "gw-teardown"
    gw_pre_stopping = tmp_path / "gw-pre-stopping"
    token = {
        "posix_stopped": True,
        "posix_units": [
            {"pid": 99999, "home": str(gw_cancelled), "unit": "hermes-gateway-a"},
            {"pid": 88888, "home": str(gw_teardown), "unit": "hermes-gateway-b"},
            {"pid": 77777, "home": str(gw_pre_stopping), "unit": "hermes-gateway-c"},
        ],
        "unmapped": [],
        "unmapped_pids": [],
    }
    monkeypatch.setattr(update_cmd_posix_pause, "_alive", lambda pid, _ct=None: pid in (99999, 88888, 77777))
    monkeypatch.setattr(
        "gateway.control_socket.pause_gateway_for_update",
        lambda home: (
            {"pausing": False, "already_stopping": True}
            if home == gw_pre_stopping
            else {"pausing": True, "already_stopping": False}
        ),
    )
    # Restore real _ask_to_drain so owned vs already_stopping is exercised directly (A6).
    monkeypatch.undo()
    monkeypatch.setenv("HERMES_ACTION_ID", action_id)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    monkeypatch.setattr(update_pause_record, "mark_stop_sent", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_pause_record, "mark_waiting", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_posix_pause, "_drain_budget", lambda: 60.0)
    monkeypatch.setattr(update_cmd_posix_pause, "_alive", lambda pid, _ct=None: pid in (99999, 88888, 77777))
    monkeypatch.setattr(
        "gateway.control_socket.pause_gateway_for_update",
        lambda home: (
            {"pausing": False, "already_stopping": True}
            if home == gw_pre_stopping
            else {"pausing": True, "already_stopping": False}
        ),
    )
    monkeypatch.setattr(
        "gateway.control_socket.cancel_gateway_update_pause",
        lambda home, timeout=2.0: (
            cancelled_homes.append(home)
            or {"cancelled": home == gw_cancelled}
        ),
    )
    with pytest.raises(update_cmd_posix_pause.UpdateCancelled):
        update_cmd_posix_pause._stop_gateways(
            token,
            [
                {"pid": 99999, "home": str(gw_cancelled), "unit": "hermes-gateway-a"},
                {"pid": 88888, "home": str(gw_teardown), "unit": "hermes-gateway-b"},
                {"pid": 77777, "home": str(gw_pre_stopping), "unit": "hermes-gateway-c"},
            ],
        )
    # A6: already_stopping gateway is NEVER sent Cancel and NEVER recorded as an owned pause target.
    assert cancelled_homes == [gw_cancelled, gw_teardown]
    # Verified-cancelled and pre-existing already_stopping dropped; owned tearing-down gateway kept for rollback.
    assert [u["pid"] for u in token["posix_units"]] == [88888]
    assert update_cancel_gate.read_pause_targets(action_id) == [
        {"home": str(gw_cancelled), "pid": 99999},
        {"home": str(gw_teardown), "pid": 88888},
    ]

    # A18: a pre_stopping supervised gateway that already exited and was disarmed on an earlier
    # loop tick stays in token when cancel fires on a later tick.
    act_disarm = "8" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", act_disarm)
    disarmed_pids: list[int] = []
    checks = {"n": 0}

    def _cancel_on_second_tick(aid=None, *, log_dir=None):
        checks["n"] += 1
        return checks["n"] >= 2

    monkeypatch.setattr(update_cancel_gate, "is_cancel_requested", _cancel_on_second_tick)
    monkeypatch.setattr(update_cmd_posix_pause, "_disarm", lambda e: disarmed_pids.append(e["pid"]))
    monkeypatch.setattr(update_cmd_posix_pause, "_alive", lambda pid, _ct=None: pid == 99999)
    token_disarm = {
        "posix_stopped": True,
        "posix_units": [
            {"pid": 99999, "home": str(gw_cancelled), "unit": "owned-still-waiting"},
            {"pid": 77777, "home": str(gw_pre_stopping), "unit": "pre-stopping-disarmed"},
        ],
        "unmapped": [],
        "unmapped_pids": [],
    }
    with pytest.raises(update_cmd_posix_pause.UpdateCancelled):
        update_cmd_posix_pause._stop_gateways(
            token_disarm,
            [
                {"pid": 99999, "home": str(gw_cancelled), "unit": "owned-still-waiting"},
                {"pid": 77777, "home": str(gw_pre_stopping), "unit": "pre-stopping-disarmed"},
            ],
        )
    assert disarmed_pids == [77777]
    # Owned gateway was verified-cancelled and dropped; disarmed pre_stopping gateway stayed in token!
    assert [u["pid"] for u in token_disarm["posix_units"]] == [77777]

    # A6: adopted `/restart` is dropped ONLY when gateway confirms plan_restored=True;
    # if teardown already began (plan_restored=False), restart debt stays in token.
    act_adopted = "7" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", act_adopted)
    gw_adopted_restored = tmp_path / "gw-adopted-restored"
    gw_adopted_late = tmp_path / "gw-adopted-late"
    monkeypatch.setattr(update_cancel_gate, "is_cancel_requested", lambda *_a, **_kw: True)
    monkeypatch.setattr(update_cmd_posix_pause, "_alive", lambda pid, _ct=None: pid in (66661, 66662))
    monkeypatch.setattr(
        "gateway.control_socket.pause_gateway_for_update",
        lambda _home: {"pausing": True, "already_stopping": False, "adopted_existing": True},
    )
    monkeypatch.setattr(
        "gateway.control_socket.cancel_gateway_update_pause",
        lambda home, timeout=2.0: {"cancelled": False, "plan_restored": home == gw_adopted_restored},
    )
    token_adopted = {
        "posix_stopped": True,
        "posix_units": [
            {"pid": 66661, "home": str(gw_adopted_restored), "unit": "adopted-restored"},
            {"pid": 66662, "home": str(gw_adopted_late), "unit": "adopted-too-late"},
        ],
        "unmapped": [],
        "unmapped_pids": [],
    }
    with pytest.raises(update_cmd_posix_pause.UpdateCancelled):
        update_cmd_posix_pause._stop_gateways(
            token_adopted,
            [
                {"pid": 66661, "home": str(gw_adopted_restored), "unit": "adopted-restored"},
                {"pid": 66662, "home": str(gw_adopted_late), "unit": "adopted-too-late"},
            ],
        )
    assert [u["pid"] for u in token_adopted["posix_units"]] == [66662]
    assert update_cancel_gate.read_pause_targets(act_adopted) == []


def test_rollback_cancelled_pause_retains_tearing_down_gateways_and_resumes_exited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2: tearing-down gateways are waited on and resumed after exit, or kept in pause debt if still stopping."""
    from hermes_cli import update_cmd_posix_pause, update_pause_record

    # Case 1: gateway already tearing down exits during wait -> resumed cleanly alongside exited peer.
    resumed_units: list[dict] = []
    discharged: list[dict] = []
    monkeypatch.setattr(update_cmd_posix_pause, "_alive", lambda pid, _ct=None: pid == 101)
    monkeypatch.setattr(update_cmd_posix_pause, "_wait_gone", lambda pids, _t, _cts: set())
    monkeypatch.setattr(
        update_cmd_posix_pause,
        "resume_paused_set",
        lambda active: resumed_units.extend(active.get("posix_units") or []) or resumed_units.extend(active.get("unmapped") or []),
    )
    monkeypatch.setattr(update_pause_record, "discharge", lambda active: discharged.append(dict(active)))

    token = {
        "posix_stopped": True,
        "posix_units": [
            {"pid": 101, "ct": 1, "unit": "tearing-down-now-exited"},
            {"pid": 202, "ct": 2, "unit": "already-exited"},
        ],
        "unmapped": [],
        "unmapped_pids": [],
    }
    update_cmd_posix_pause.rollback_cancelled_pause(token)
    assert sorted(u["pid"] for u in resumed_units) == [101, 202]
    assert token["posix_stopped"] is False
    assert len(discharged) == 1

    # Case 2: gateway still tearing down past wait -> exited peer resumed, still-stopping debt synced (not discharged).
    resumed_units.clear()
    discharged.clear()
    synced: list[dict] = []
    monkeypatch.setattr(update_cmd_posix_pause, "_wait_gone", lambda pids, _t, _cts: {101})
    monkeypatch.setattr(update_pause_record, "sync", lambda active: synced.append(dict(active)))
    token2 = {
        "posix_stopped": True,
        "posix_units": [
            {"pid": 101, "ct": 1, "unit": "still-stopping"},
            {"pid": 202, "ct": 2, "unit": "already-exited"},
        ],
        "unmapped": [],
        "unmapped_pids": [],
    }
    update_cmd_posix_pause.rollback_cancelled_pause(token2)
    assert [u["pid"] for u in resumed_units] == [202]
    assert [u["pid"] for u in token2["posix_units"]] == [101]
    assert len(synced) == 1
    assert discharged == []

    # Case 3 (A14): mixed rollback where exited sibling fails to restart -> failed sibling merged back into synced debt.
    synced.clear()

    def _fail_resume(subset: dict) -> None:
        raise RuntimeError("systemd start failed")

    monkeypatch.setattr(update_cmd_posix_pause, "resume_paused_set", _fail_resume)
    token3 = {
        "posix_stopped": True,
        "posix_units": [
            {"pid": 101, "ct": 1, "unit": "still-stopping"},
            {"pid": 202, "ct": 2, "unit": "exited-failed-resume"},
        ],
        "unmapped": [],
        "unmapped_pids": [],
    }
    update_cmd_posix_pause.rollback_cancelled_pause(token3)
    assert sorted(u["pid"] for u in token3["posix_units"]) == [101, 202]
    assert len(synced) == 1
    assert discharged == []


def test_update_cancel_gate_raises_distinct_error_on_io_failure_and_aborts_arm_commit_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 & A13: gate I/O failures fail closed with CancelGateError, never misreported as cancellation."""
    from hermes_cli import update_cancel_gate, update_cmd_commit, update_cmd_posix_pause

    action_id = "a" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", action_id)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)

    def _boom(*_a, **_kw):
        raise OSError("EROFS")

    monkeypatch.setattr("os.open", _boom)
    with pytest.raises(update_cancel_gate.CancelGateError):
        update_cancel_gate.claim_commit(action_id)
    with pytest.raises(update_cancel_gate.CancelGateError):
        update_cancel_gate.request_cancel(action_id)
    assert update_cancel_gate.claim_commit("") is True

    rolled_back: list[bool] = []
    monkeypatch.setattr(update_cmd_posix_pause, "pause_at_commit_point", lambda: None)
    monkeypatch.setattr(update_cmd_posix_pause, "rollback_cancelled_pause", lambda: rolled_back.append(True))
    refused = update_cmd_commit.arm_commit_point(
        ["git"], tmp_path, "deadbeef", pre="cafebabe", target="deadbeef", stash=None,
    )
    assert refused is not None
    assert "Update aborted before modifying files" in refused
    assert "cancelled" not in refused.lower()
    assert rolled_back == [True]

    # A13: an empty/corrupt existing gate file raises CancelGateError instead of misreporting "cancelled".
    monkeypatch.undo()
    monkeypatch.setenv("HERMES_ACTION_ID", action_id)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    gate_file = update_cancel_gate.gate_path(action_id)
    assert gate_file is not None
    gate_file.parent.mkdir(parents=True, exist_ok=True)
    gate_file.write_text("", encoding="utf-8")
    with pytest.raises(update_cancel_gate.CancelGateError):
        update_cancel_gate.claim_commit(action_id)
    with pytest.raises(update_cancel_gate.CancelGateError):
        update_cancel_gate.request_cancel(action_id)


@pytest.mark.asyncio
async def test_live_escalate_and_cancel_reject_stale_actions_and_never_clobber_replacements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4 & A5: live escalate rejects stale/non-waiting/idle state; cancel verifies exit & proc identity."""
    from fastapi import HTTPException
    from hermes_cli import update_cancel_gate
    from hermes_cli.web_routers import actions

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    action_log = log_dir / "hermes-update.log"
    action_id = "1" * 32
    action_log.write_text(
        f"=== hermes-update started 2026-12-05 00:00:00 {action_id} ===\n"
        "  ⏳ still waiting for idle — 900s left\n",
        encoding="utf-8",
    )

    procs: dict[str, object] = {}
    ids: dict[str, str] = {}
    finished: list[tuple[str, int, int]] = []
    monkeypatch.setattr(actions, "_ACTION_PROCS", procs)
    monkeypatch.setattr(actions, "_ACTION_IDS", ids)
    monkeypatch.setattr(actions, "_finish_action", lambda name, code, pid: finished.append((name, code, pid)))
    monkeypatch.setattr(actions, "_server_path", lambda k: log_dir if k == "_ACTION_LOG_DIR" else tmp_path)
    monkeypatch.setattr(actions, "is_commit_build", lambda _p: False)
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: False)
    monkeypatch.setattr("hermes_cli.update_contract.evaluate_update_admission", lambda _p: None)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)

    # A4a: live escalate when no update is running returns 409 without spawning a fresh forced update.
    spawned: list[list[str]] = []
    monkeypatch.setattr(actions, "_spawn_hermes_action", lambda subcmd, *_a, **_kw: spawned.append(list(subcmd)))
    with pytest.raises(HTTPException) as no_run:
        await actions.update_hermes(_FakeRequest({"force": True, "escalate": True, "action_id": action_id}))
    assert no_run.value.status_code == 409
    assert spawned == []

    # A4b: live escalate with wrong action_id or after drain ended returns 409 without calling force.
    class _AliveProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def poll(self):
            return None

    procs["hermes-update"] = _AliveProc(111)
    ids["hermes-update"] = action_id
    escalated: list[str | None] = []
    monkeypatch.setattr(
        update_wait,
        "escalate_running_update_force",
        lambda aid=None: escalated.append(aid) or True,
    )
    with pytest.raises(HTTPException) as wrong_id:
        await actions.update_hermes(_FakeRequest({"force": True, "escalate": True, "action_id": "2" * 32}))
    assert wrong_id.value.status_code == 409
    assert escalated == []

    # Once drain has finished (`⏸ Paused for the update:`), live escalate refuses with 409.
    action_log.write_text(
        action_log.read_text(encoding="utf-8") + "  ⏸ Paused for the update: hermes-gateway\n",
        encoding="utf-8",
    )
    with pytest.raises(HTTPException) as post_drain:
        await actions.update_hermes(_FakeRequest({"force": True, "escalate": True, "action_id": action_id}))
    assert post_drain.value.status_code == 409
    assert escalated == []

    # A2 & A20: once Cancel wins the gate, even if proc.wait(15) times out (with or without
    # recorded targets), NEVER signal proc or double-cancel; return accepted pending_exit=True.
    stuck_id = "3" * 32
    action_log.write_text(
        f"=== hermes-update started 2026-12-05 00:00:00 {stuck_id} ===\n"
        "  ⏳ still waiting for idle — 900s left\n",
        encoding="utf-8",
    )
    signals_sent: list[object] = []

    class _StuckProc:
        pid = 222

        def poll(self):
            return None

        def wait(self, timeout=None):
            import subprocess
            raise subprocess.TimeoutExpired("hermes", timeout or 1)

        def send_signal(self, _sig):
            signals_sent.append(_sig)

        def terminate(self):
            signals_sent.append("TERM")

    procs["hermes-update"] = _StuckProc()
    ids["hermes-update"] = stuck_id
    pending = await actions.cancel_hermes_update(_FakeRequest({"action_id": stuck_id}))
    assert pending == {"ok": True, "cancelled": True, "pending_exit": True}
    assert signals_sent == []
    assert finished == []
    assert update_cancel_gate.is_cancel_requested(stuck_id) is True

    # A16 + Greptile P1: get_action_status when _ACTION_PROCS is empty (restarted dashboard) must NOT
    # delete a winning cancel gate when there is no receipt OR when the receipt still has outcome="running".
    procs.clear()
    ids.clear()
    monkeypatch.setattr(actions, "_ACTION_RESULTS", {})
    monkeypatch.setattr(actions, "_durable_completed_update_action_id", lambda _lines: None)
    monkeypatch.setattr(actions, "_latest_update_receipt_summary", lambda _aid=None: None)
    monkeypatch.setattr(update_wait, "collect_update_active_work", lambda **_kw: [])
    await actions.get_action_status("hermes-update", lines=200)
    assert update_cancel_gate.is_cancel_requested(stuck_id) is True

    # Live detached updater has written begin_update_receipt() -> outcome="running", finished_at=None.
    # A4: status must NOT clear the gate AND must NOT report terminal cancelled=True while still running;
    # it reports cancelling=True, cancelled=False so Desktop keeps polling while rollback finishes.
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda _aid=None: {"action_id": stuck_id, "outcome": "running", "finished_at": None},
    )
    mid_rollback = await actions.get_action_status("hermes-update", lines=200, action_id=stuck_id)
    assert mid_rollback["cancelling"] is True
    assert mid_rollback["cancelled"] is False
    assert update_cancel_gate.is_cancel_requested(stuck_id) is True

    # Terminal receipt (finished_at set + non-running outcome) certifies exit, persists cancel marker,
    # and retires gate/targets — subsequent polls after gate removal still observe cancelled=True.
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda _aid=None: {"action_id": stuck_id, "outcome": "failed", "finished_at": "2026-12-06T03:00:00+00:00"},
    )
    first_post = await actions.get_action_status("hermes-update", lines=200, action_id=stuck_id)
    assert first_post["cancelled"] is True
    assert first_post["cancelling"] is False
    assert first_post["action_id"] == stuck_id
    gp = update_cancel_gate.gate_path(stuck_id)
    tp = update_cancel_gate.targets_path(stuck_id)
    assert gp is not None and not gp.exists()
    assert tp is not None and not tp.exists()
    second_post = await actions.get_action_status("hermes-update", lines=200, action_id=stuck_id)
    assert second_post["cancelled"] is True
    assert second_post["action_id"] == stuck_id

    # A1/A3: even if a newer replacement run starts, floods >2500 log lines pushing the old marker
    # out of the tail, and fails without an action_id, querying ?action_id=<stuck_id> still returns
    # cancelled=True while querying without action_id (or for newer_id) returns cancelled=False.
    newer_id = "9" * 32
    flood = "\n".join(f"noise line {i}" for i in range(2500))
    action_log.write_text(
        action_log.read_text(encoding="utf-8")
        + f"\n=== hermes-update started 2026-12-06 03:35:00 {newer_id} ===\n{flood}\nfatal: network error\n",
        encoding="utf-8",
    )
    (log_dir / "hermes-update.action_id").write_text(newer_id, encoding="utf-8")
    monkeypatch.setattr(actions, "_latest_update_receipt_summary", lambda _aid=None: None)
    newer_status = await actions.get_action_status("hermes-update", lines=200)
    assert newer_status["cancelled"] is False
    old_after_flood = await actions.get_action_status("hermes-update", lines=200, action_id=stuck_id)
    assert old_after_flood["cancelled"] is True
    assert old_after_flood["cancelling"] is False

    # A1 specifically: pending_exit cancel (record="cancelling", no log marker written yet) whose
    # updater then exits in-process before update_hermes spawns a replacement finalizes to "cancelled"
    # and survives >2500 lines of replacement output when queried by ?action_id=<old_pending_id>.
    old_pending_id = "7" * 32
    update_cancel_gate.record_cancelled_action(old_pending_id, finished=False)

    class _DoneOldProc:
        pid = 7001

        def poll(self):
            return 1

    procs["hermes-update"] = _DoneOldProc()
    ids["hermes-update"] = old_pending_id
    monkeypatch.setattr(actions, "_spawn_hermes_action", lambda _cmd, _name, env_overrides=None: _AliveProc(7002))
    await actions.update_hermes(_FakeRequest({}))
    procs.clear()
    ids.clear()
    assert update_cancel_gate.read_cancelled_action_state(old_pending_id) == "cancelled"
    pending_after_replace = await actions.get_action_status("hermes-update", lines=200, action_id=old_pending_id)
    assert pending_after_replace["cancelled"] is True
    assert pending_after_replace["cancelling"] is False

    # A5b: if a replacement proc registered while waiting for old proc to exit, do NOT finalize the replacement.
    old_id = "4" * 32
    action_log.write_text(
        f"=== hermes-update started 2026-12-05 00:00:00 {old_id} ===\n"
        "  ⏳ still waiting for idle — 900s left\n",
        encoding="utf-8",
    )
    replacement = _AliveProc(444)

    class _ReplacedProc:
        pid = 333
        _code = None

        def poll(self):
            return self._code

        def wait(self, timeout=None):
            self._code = -2
            procs["hermes-update"] = replacement
            ids["hermes-update"] = "5" * 32
            return -2

    procs["hermes-update"] = _ReplacedProc()
    ids["hermes-update"] = old_id
    res = await actions.cancel_hermes_update(_FakeRequest({"action_id": old_id}))
    assert res["cancelled"] is True
    assert finished == []
    assert procs["hermes-update"] is replacement


def test_candidate_gateway_homes_includes_named_profiles_and_authority_profile_resolves_standalone_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A6 & A9: discover all install profile homes and derive standalone named profile from authority home."""
    from gateway.session_runtime_workers import _authority_profile_name

    root = tmp_path / ".hermes"
    dev_home = root / "profiles" / "dev"
    dev_home.mkdir(parents=True)
    (dev_home / "config.yaml").write_text("model: test\n", encoding="utf-8")

    monkeypatch.setattr(update_wait, "get_hermes_home", lambda: root)
    monkeypatch.setattr(update_wait, "get_default_hermes_root", lambda home=None: root)
    homes = update_wait._candidate_gateway_homes()
    assert root.resolve() in homes
    assert dev_home.resolve() in homes

    # A9: standalone named-profile gateway where profile_name(authority) returns None for its launch authority.
    runner = SimpleNamespace(session_authorities=SimpleNamespace(profile_name=lambda _auth: None))
    assert _authority_profile_name(runner, SimpleNamespace(profile_id=str(dev_home))) == "dev"
    assert _authority_profile_name(runner, SimpleNamespace(profile_id=str(root))) == "default"

    # A6: live Force and Cancel only target recorded (home, pid) identities, never unrelated profiles or new PIDs.
    from hermes_cli import update_cancel_gate

    other_home = root / "profiles" / "unrelated"
    other_home.mkdir(parents=True)
    (other_home / "config.yaml").write_text("model: test\n", encoding="utf-8")

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: root)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: root)
    act = "7" * 32
    update_cancel_gate.record_pause_targets(
        [
            {"home": str(dev_home), "pid": 5001},
            {"home": str(root), "pid": 5002},
        ],
        action_id=act,
    )

    # root restarted with a brand-new PID (9999); unrelated was never paused by this updater.
    ident_map = {
        dev_home: {"pid": 5001},
        root: {"pid": 9999},
        other_home: {"pid": 7777},
    }
    forced_homes: list[Path] = []
    monkeypatch.setattr("gateway.control_socket.identify_gateway", lambda h, timeout=2.0: ident_map.get(h))
    monkeypatch.setattr(
        "gateway.control_socket.pause_gateway_for_update",
        lambda h, **_kw: forced_homes.append(h) or {"pausing": True, "force": True},
    )

    assert update_wait.escalate_running_update_force(act) is True
    assert forced_homes == [dev_home]
    # A1: once Force wins the gate, Cancel is mutually excluded (returns False) while Commit still succeeds.
    assert update_cancel_gate.request_cancel(act) is False
    # A17: Force disables Cancel, while keeping waiting_for_idle=True until the updater actually leaves drain wait.
    forced_wait = update_wait.detect_update_wait_state(
        ["  ⏳ still waiting for idle — 870s left"],
        running=True,
        action_id=act,
    )
    assert forced_wait == {
        "waiting_for_idle": True,
        "can_cancel": False,
        "cancelling": False,
        "wait_remaining_s": 870,
    }
    # A20: "the update continues without the pause" ends waiting_for_idle even on a forced run,
    # AND claim_commit promotes "forced" -> "committed" so status immediately leaves wait state.
    continued = update_wait.detect_update_wait_state(
        [
            "  ⏳ still waiting for idle — 30s left",
            "  ⚠ hermes-gateway still running after 1885s — the update continues without the pause",
        ],
        running=True,
        action_id=act,
    )
    assert continued == {
        "waiting_for_idle": False,
        "can_cancel": False,
        "cancelling": False,
        "wait_remaining_s": None,
    }
    assert update_cancel_gate.claim_commit(act) is True
    assert update_cancel_gate.read_gate_state(act) == "committed"
    committed_wait = update_wait.detect_update_wait_state(
        ["  ⏳ still waiting for idle — 870s left"],
        running=True,
        action_id=act,
    )
    assert committed_wait == {
        "waiting_for_idle": False,
        "can_cancel": False,
        "cancelling": False,
        "wait_remaining_s": None,
    }

    # A16: when there are NO verified owned targets (e.g. adopted-restart-only wait), Force returns
    # False WITHOUT claiming the gate so Cancel remains available.
    act_no_targets = "6" * 32
    update_cancel_gate.record_pause_targets([], action_id=act_no_targets)
    assert update_wait.escalate_running_update_force(act_no_targets) is False
    assert update_cancel_gate.read_gate_state(act_no_targets) is None
    assert update_cancel_gate.request_cancel(act_no_targets) is True

    # Conversely, on a fresh action where Cancel wins first, detect_update_wait_state withdraws
    # waiting_for_idle and can_cancel (reporting cancelling=True) AND escalate_running_update_force refuses.
    act_cancelled = "8" * 32
    update_cancel_gate.record_pause_targets([{"home": str(dev_home), "pid": 5555}], action_id=act_cancelled)
    assert update_cancel_gate.request_cancel(act_cancelled) is True
    state_after_cancel = update_wait.detect_update_wait_state(
        ["  ⏳ still waiting for idle — 870s left"],
        running=True,
        action_id=act_cancelled,
    )
    assert state_after_cancel == {
        "waiting_for_idle": False,
        "can_cancel": False,
        "cancelling": True,
        "wait_remaining_s": None,
    }
    forced_homes.clear()
    assert update_wait.escalate_running_update_force(act_cancelled) is False
    assert forced_homes == []


def test_bare_route_enrichment_anonymous_work_and_stale_fallback_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A4/A5/A6: bare 4-segment routes resolve transcript IDs, anonymous API runs stay distinct, and stale fallback snapshots are dropped."""
    import sqlite3

    root = tmp_path / "hermes"
    root.mkdir()
    db_path = root / "state.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, session_key TEXT, title TEXT, started_at REAL, last_activity_at REAL)")
    conn.execute(
        "INSERT INTO sessions (id, session_key, title, started_at, last_activity_at) VALUES (?, ?, ?, ?, ?)",
        ("tg-session-42", "agent:main:telegram:dm", "Telegram DM thread", 1.0, 2.0),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(update_wait, "_candidate_gateway_homes", lambda: [root])
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control",
        lambda _home, _verb, timeout=1.5: {
            "pid": 5150,
            "active_work": [
                {"kind": "chat", "session": "agent:main:telegram:dm", "pid": 5150},
                {"kind": "api", "pid": 5150, "elapsed_s": 10},
                {"kind": "api", "pid": 5150, "elapsed_s": 25},
            ],
        },
    )

    items = update_wait.collect_update_active_work()
    # A5: bare 4-segment route resolves to the durable transcript ID and title in default profile.
    chats = [u for u in items if u["kind"] == "chat"]
    assert len(chats) == 1
    assert chats[0]["profile"] == "default"
    assert chats[0]["session_id"] == "tg-session-42"
    assert chats[0]["title"] == "Telegram DM thread"
    # A4: two concurrent anonymous API runs on the same gateway PID stay distinct.
    apis = [u for u in items if u["kind"] == "api"]
    assert len(apis) == 2

    # A6: dead/stale gateway_state.json fallback is ignored when the socket fails.
    monkeypatch.setattr("gateway.control_socket.query_gateway_control", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "gateway.status.read_runtime_status",
        lambda _p: {"pid": 999999, "updated_at": "2020-01-01T00:00:00+00:00", "active_work": [{"kind": "api", "pid": 999999}]},
    )
    monkeypatch.setattr("gateway.status.runtime_status_pid_is_live", lambda _r: False)
    assert update_wait.collect_update_active_work() == []

    monkeypatch.setattr("gateway.status.runtime_status_pid_is_live", lambda _r: True)
    monkeypatch.setattr("gateway.status.runtime_status_is_stale", lambda _r: True)
    assert update_wait.collect_update_active_work() == []


def test_cancel_gate_atomic_publish_competing_claims(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A7: competing claim_commit vs request_cancel never observes an empty gate or overwrites the winner."""
    from concurrent.futures import ThreadPoolExecutor

    from hermes_cli import update_cancel_gate

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)

    for idx in range(25):
        aid = f"raceclaim{idx:024d}"
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_commit = pool.submit(update_cancel_gate.claim_commit, aid)
            f_cancel = pool.submit(update_cancel_gate.request_cancel, aid)
            won_commit = f_commit.result()
            won_cancel = f_cancel.result()
        assert won_commit != won_cancel
        assert update_cancel_gate.read_gate_state(aid) == ("committed" if won_commit else "cancel")

    # A11/A13: universal lock-dir publish does not call os.link at all (works identically on
    # exFAT / Windows EINVAL / POSIX with zero mixed-protocol races).
    import os as _os

    def _forbidden_link(_src: str, _dst: str) -> None:
        raise AssertionError("os.link must not be called")

    monkeypatch.setattr(_os, "link", _forbidden_link)
    for idx in range(10):
        aid = f"univclaim{idx:024d}"
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_commit = pool.submit(update_cancel_gate.claim_commit, aid)
            f_cancel = pool.submit(update_cancel_gate.request_cancel, aid)
            won_commit = f_commit.result()
            won_cancel = f_cancel.result()
        assert won_commit != won_cancel
        assert update_cancel_gate.read_gate_state(aid) == ("committed" if won_commit else "cancel")


def test_overlapping_force_and_cancel_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A1: Force and Cancel are mutually exclusive at gate admission even when the Force RPC times out."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from hermes_cli import update_cancel_gate

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)

    gw_home = tmp_path / "gw"
    gw_home.mkdir()
    act = "e" * 32
    update_cancel_gate.record_pause_targets([{"home": str(gw_home), "pid": 4141}], action_id=act)
    monkeypatch.setattr("gateway.control_socket.identify_gateway", lambda _h, timeout=2.0: {"pid": 4141})

    in_force_rpc = threading.Event()
    release_force_rpc = threading.Event()

    def _timeout_force(_home: Path, **_kw):
        in_force_rpc.set()
        release_force_rpc.wait(timeout=2.0)
        raise TimeoutError("gateway control socket timed out after callback queued")

    monkeypatch.setattr("gateway.control_socket.pause_gateway_for_update", _timeout_force)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_force = pool.submit(update_wait.escalate_running_update_force, act)
        assert in_force_rpc.wait(timeout=2.0)
        # Even while Force is in-flight AND after it times out, Cancel is refused because "forced" won admission!
        f_cancel = pool.submit(update_wait.claim_action_cancel, act)
        assert not f_cancel.done()
        release_force_rpc.set()
        assert f_force.result() is False
        assert f_cancel.result() is False
        assert update_cancel_gate.read_gate_state(act) == "forced"
        assert update_cancel_gate.claim_commit(act) is True


@pytest.mark.asyncio
async def test_a4_restart_replacement_spawn_does_not_mark_rolling_back_action_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4: after dashboard restart, spawning a replacement must not report a still-rolling-back action as cancelled."""
    from hermes_cli import update_cancel_gate
    from hermes_cli.web_routers import actions

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    monkeypatch.setattr(actions, "_server_path", lambda _attr: log_dir)
    monkeypatch.setattr(actions, "_ACTION_PROCS", {})
    monkeypatch.setattr(actions, "_ACTION_IDS", {})
    monkeypatch.setattr(actions, "_ACTION_RESULTS", {})
    monkeypatch.setattr("hermes_cli.logs.log_file_path", lambda _name: tmp_path / "logs" / "update.log")

    old_id = "a" * 32
    new_id = "b" * 32
    assert update_wait.claim_action_cancel(old_id) is True

    class _SpawnedProc:
        pid = 9001

        def poll(self):
            return None

    class _FakeReq:
        async def json(self):
            return {}

    def _fake_spawn(_cmd, _name, env_overrides=None):
        aid = (env_overrides or {}).get("HERMES_ACTION_ID") or new_id
        (log_dir / "hermes-update.log").write_text(
            f"=== hermes-update started 2026-12-06 04:00:00 {aid} ===\n",
            encoding="utf-8",
        )
        (log_dir / "hermes-update.action_id").write_text(aid, encoding="utf-8")
        actions._ACTION_PROCS["hermes-update"] = _SpawnedProc()
        actions._ACTION_IDS["hermes-update"] = aid
        return _SpawnedProc()

    monkeypatch.setattr(actions, "_spawn_hermes_action", _fake_spawn)
    spawned = await actions.update_hermes(_FakeReq())
    assert spawned["ok"] is True

    # Detached old_id is STILL rolling back after dashboard restart (running receipt, no finished_at).
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda aid=None: (
            {"action_id": old_id, "outcome": "running", "finished_at": None}
            if aid == old_id
            else None
        ),
    )
    still_rolling_back = await actions.get_action_status("hermes-update", lines=200, action_id=old_id)
    assert still_rolling_back["cancelling"] is True
    assert still_rolling_back["cancelled"] is False

    # Once old_id's own receipt becomes terminal, ?action_id=old_id flips to cancelled=True!
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda aid=None: (
            {"action_id": old_id, "outcome": "failed", "finished_at": "2026-12-06T04:01:00+00:00"}
            if aid == old_id
            else None
        ),
    )
    after_terminal = await actions.get_action_status("hermes-update", lines=200, action_id=old_id)
    assert after_terminal["cancelled"] is True
    assert after_terminal["cancelling"] is False


@pytest.mark.asyncio
async def test_a5_positive_exit_evidence_overrides_stale_running_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A5: observed proc.poll() exit or durable 'cancelled' record wins over a stale unfinalized running receipt."""
    from hermes_cli import update_cancel_gate
    from hermes_cli.web_routers import actions

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    monkeypatch.setattr(actions, "_server_path", lambda _attr: log_dir)
    monkeypatch.setattr("hermes_cli.logs.log_file_path", lambda _name: tmp_path / "logs" / "update.log")

    exited_id = "c" * 32
    (log_dir / "hermes-update.log").write_text(
        f"=== hermes-update started 2026-12-06 04:02:00 {exited_id} ===\n",
        encoding="utf-8",
    )
    (log_dir / "hermes-update.action_id").write_text(exited_id, encoding="utf-8")
    assert update_wait.claim_action_cancel(exited_id) is True

    class _ExitedProc:
        pid = 9101

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    procs: dict[str, object] = {"hermes-update": _ExitedProc()}
    ids: dict[str, str] = {"hermes-update": exited_id}
    monkeypatch.setattr(actions, "_ACTION_PROCS", procs)
    monkeypatch.setattr(actions, "_ACTION_IDS", ids)
    monkeypatch.setattr(actions, "_ACTION_RESULTS", {})
    monkeypatch.setattr(actions, "_finish_action", lambda _n, _c, _p: procs.pop(_n, None))
    # Receipt stayed stuck at outcome="running" (e.g., process killed before finalizing receipt).
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda _aid=None: {"action_id": exited_id, "outcome": "running", "finished_at": None},
    )

    status = await actions.get_action_status("hermes-update", lines=200, action_id=exited_id)
    assert status["cancelled"] is True
    assert status["cancelling"] is False

    # Case 2: durable 'cancelled' record also wins over a stale running receipt when proc handle is gone.
    durable_id = "d" * 32
    update_cancel_gate.record_cancelled_action(durable_id, finished=True)
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda _aid=None: {"action_id": durable_id, "outcome": "running", "finished_at": None},
    )
    status2 = await actions.get_action_status("hermes-update", lines=200, action_id=durable_id)
    assert status2["cancelled"] is True
    assert status2["cancelling"] is False


@pytest.mark.asyncio
async def test_a6_historical_action_query_ignores_untagged_cancel_line_after_header_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A6: querying historical failed action A must not inherit replacement B's untagged cancel line after tail eviction."""
    from hermes_cli import update_cancel_gate
    from hermes_cli.web_routers import actions

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    monkeypatch.setattr(actions, "_server_path", lambda _attr: log_dir)
    monkeypatch.setattr(actions, "_ACTION_PROCS", {})
    monkeypatch.setattr(actions, "_ACTION_IDS", {})
    monkeypatch.setattr(actions, "_ACTION_RESULTS", {})
    monkeypatch.setattr(actions, "_latest_update_receipt_summary", lambda _aid=None: None)
    monkeypatch.setattr("hermes_cli.logs.log_file_path", lambda _name: tmp_path / "logs" / "update.log")

    failed_a = "1" * 32
    cancelled_b = "2" * 32
    flood = "\n".join(f"verbose line {i}" for i in range(2500))
    (log_dir / "hermes-update.log").write_text(
        f"=== hermes-update started 2026-12-06 04:00:00 {failed_a} ===\nfatal: ordinary failure\n"
        f"=== hermes-update started 2026-12-06 04:01:00 {cancelled_b} ===\n{flood}\n"
        "Update cancelled before modifying files.\n",
        encoding="utf-8",
    )
    (log_dir / "hermes-update.action_id").write_text(cancelled_b, encoding="utf-8")

    status_a = await actions.get_action_status("hermes-update", lines=200, action_id=failed_a)
    assert status_a["cancelled"] is False
    assert status_a["cancelling"] is False


@pytest.mark.asyncio
async def test_a7_per_action_cancel_records_are_lock_free_and_preserve_gate_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A7: stale registry lock dir never blocks persistence, and failed persistence never deletes the cancel gate."""
    from hermes_cli import update_cancel_gate
    from hermes_cli.web_routers import actions

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    monkeypatch.setattr(actions, "_server_path", lambda _attr: log_dir)
    monkeypatch.setattr("hermes_cli.logs.log_file_path", lambda _name: tmp_path / "logs" / "update.log")

    # Simulate a leaked shared lock dir left behind by a crashed process: independent per-action
    # writes must still succeed immediately without waiting or dropping persistence.
    (log_dir / ".update-cancelled-actions.json.lock").mkdir()
    aid_ok = "f" * 32
    assert update_cancel_gate.record_cancelled_action(aid_ok, finished=True) is True
    assert update_cancel_gate.read_cancelled_action_state(aid_ok) == "cancelled"

    # If persisting the durable terminal record fails, get_action_status must NOT clear the gate.
    aid_fail = "e" * 32
    assert update_cancel_gate.request_cancel(aid_fail) is True
    (log_dir / "hermes-update.log").write_text(
        f"=== hermes-update started 2026-12-06 04:05:00 {aid_fail} ===\n",
        encoding="utf-8",
    )
    (log_dir / "hermes-update.action_id").write_text(aid_fail, encoding="utf-8")
    monkeypatch.setattr(actions, "_ACTION_PROCS", {})
    monkeypatch.setattr(actions, "_ACTION_IDS", {})
    monkeypatch.setattr(actions, "_ACTION_RESULTS", {})
    monkeypatch.setattr(
        actions,
        "_latest_update_receipt_summary",
        lambda _aid=None: {"action_id": aid_fail, "outcome": "failed", "finished_at": "2026-12-06T04:06:00+00:00"},
    )
    monkeypatch.setattr(update_cancel_gate, "record_cancelled_action", lambda *_a, **_kw: False)

    status = await actions.get_action_status("hermes-update", lines=200, action_id=aid_fail)
    assert status["cancelled"] is True
    gp = update_cancel_gate.gate_path(aid_fail)
    assert gp is not None and gp.exists()


@pytest.mark.asyncio
async def test_concurrent_update_retries_after_exit_serialize_and_spawn_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two concurrent POST /api/hermes/update retries after a prior exit must spawn only once."""
    import asyncio
    import threading

    from hermes_cli import update_cancel_gate
    from hermes_cli.web_routers import actions

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    monkeypatch.setattr(actions, "_server_path", lambda _attr: log_dir)
    monkeypatch.setattr(actions, "is_commit_build", lambda _p: False)
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: False)
    monkeypatch.setattr("hermes_cli.update_contract.evaluate_update_admission", lambda _p: None)

    prev_id = "6" * 32

    class _ExitedProc:
        pid = 6001

        def poll(self):
            return 1

    class _RunningProc:
        def __init__(self, pid: int):
            self.pid = pid

        def poll(self):
            return None

    procs: dict[str, object] = {"hermes-update": _ExitedProc()}
    ids: dict[str, str] = {"hermes-update": prev_id}
    monkeypatch.setattr(actions, "_ACTION_PROCS", procs)
    monkeypatch.setattr(actions, "_ACTION_IDS", ids)

    entered_finalize = threading.Event()
    release_finalize = threading.Event()
    finalize_calls: list[str] = []

    def _slow_finalize(aid: str, _log_path: Path, _tail=None) -> None:
        finalize_calls.append(aid)
        entered_finalize.set()
        release_finalize.wait(timeout=2.0)

    monkeypatch.setattr(actions, "_finalize_observed_update_exit", _slow_finalize)

    spawned: list[tuple[int, str]] = []

    def _fake_spawn(_cmd, _name, env_overrides=None):
        pid = 6100 + len(spawned)
        aid = (env_overrides or {}).get("HERMES_ACTION_ID", "")
        p = _RunningProc(pid)
        procs["hermes-update"] = p
        ids["hermes-update"] = aid
        (log_dir / "hermes-update.log").write_text(
            f"=== hermes-update started 2026-12-06 04:30:00 {aid} ===\n",
            encoding="utf-8",
        )
        (log_dir / "hermes-update.action_id").write_text(aid, encoding="utf-8")
        spawned.append((pid, aid))
        return p

    monkeypatch.setattr(actions, "_spawn_hermes_action", _fake_spawn)

    class _FakeReq:
        async def json(self):
            return {}

    async def _release_soon() -> None:
        await asyncio.to_thread(entered_finalize.wait, 2.0)
        # Yield once so the second retry has entered update_hermes before releasing finalization.
        await asyncio.sleep(0)
        release_finalize.set()

    t1 = asyncio.create_task(actions.update_hermes(_FakeReq()))
    t2 = asyncio.create_task(actions.update_hermes(_FakeReq()))
    releaser = asyncio.create_task(_release_soon())
    r1, r2, _ = await asyncio.gather(t1, t2, releaser)

    assert len(spawned) == 1
    assert len(finalize_calls) == 1
    live_pid, live_aid = spawned[0]
    assert procs["hermes-update"].pid == live_pid
    assert ids["hermes-update"] == live_aid
    assert {r1["action_id"], r2["action_id"]} == {live_aid}
    assert sorted([bool(r1.get("already_running")), bool(r2.get("already_running"))]) == [False, True]


def test_zip_fallback_aborts_cleanly_when_cancel_won_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZIP fallback must claim the cancel gate before arming obligations or swapping live files."""
    from hermes_cli import update_cancel_gate, update_cmd_commit, update_cmd_posix_pause, update_cmd_zip

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    aid = "5" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", aid)
    assert update_cancel_gate.request_cancel(aid) is True

    root = tmp_path / "checkout"
    root.mkdir()
    (root / "sample.py").write_text("OLD_CONTENT = 1\n", encoding="utf-8")

    extracted = tmp_path / "extracted"
    extracted.mkdir()
    (extracted / "sample.py").write_text("NEW_CONTENT = 2\n", encoding="utf-8")

    monkeypatch.setattr(update_cmd_zip, "_zip_overlay_block_reason", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_commit, "tree_syntax_error", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_posix_pause, "pause_at_commit_point", lambda: None)

    rolled_back: list[bool] = []
    monkeypatch.setattr(update_cmd_posix_pause, "rollback_cancelled_pause", lambda: rolled_back.append(True))

    armed: list[str] = []
    monkeypatch.setattr(update_cmd_commit, "arm_commit_obligations", lambda _r, sha: armed.append(sha))
    stops: list[str] = []
    monkeypatch.setattr(update_cmd_zip, "_record_stop", lambda reason: stops.append(reason))

    with pytest.raises(SystemExit) as exc_info:
        update_cmd_zip._journaled_stage_and_swap(str(extracted), ["sample.py"], root, "a" * 40)

    assert exc_info.value.code == 1
    assert (root / "sample.py").read_text(encoding="utf-8") == "OLD_CONTENT = 1\n"
    assert armed == []
    assert rolled_back == [True]
    assert stops == ["commit_point_refused"]
    assert not list(root.glob("*.hermes-update-staging*"))


def test_already_up_to_date_aborts_when_cancel_won_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_finish_already_up_to_date must claim the cancel gate before running _complete_source_update."""
    from types import SimpleNamespace

    from hermes_cli import update_cancel_gate, update_cmd, update_cmd_posix_pause

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    aid = "4" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", aid)
    assert update_cancel_gate.request_cancel(aid) is True

    completed: list[dict] = []
    resumed: list[object] = []
    stops: list[str] = []
    rolled_back: list[bool] = []
    monkeypatch.setattr(update_cmd, "_complete_source_update", lambda req: completed.append(req))
    monkeypatch.setattr(update_cmd, "_resume_paused_gateways_at_exit", lambda tok, _req: resumed.append(tok))
    monkeypatch.setattr(update_cmd, "_record_stop", lambda reason: stops.append(reason))
    monkeypatch.setattr(update_cmd_posix_pause, "rollback_cancelled_pause", lambda: rolled_back.append(True))

    plan = SimpleNamespace(
        auto_stash_ref=None,
        prompt_for_restore=False,
        parked_branch_switched=False,
        switch_block_reason="",
        upstream_checked=True,
    )
    win_token = {"resume_needed": True, "profiles": {"default": 123}}

    with pytest.raises(SystemExit) as exc_info:
        update_cmd._finish_already_up_to_date(
            "git",
            "main",
            "main",
            plan,
            gw_input_fn=None,
            completion_request={"expected_sha": ""},
            _windows_gateway_resume=win_token,
        )

    assert exc_info.value.code == 1
    assert completed == []
    assert resumed == [win_token]
    assert rolled_back == [True]
    assert stops == ["commit_point_refused"]


def test_untrusted_delegation_goal_text_cannot_suppress_wait_or_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PRRT_kwDOPRF1G87AQvp4: chat/LLM-derived active-work text (inline or multiline) must not spoof post-pause markers."""
    from hermes_cli import update_cancel_gate
    from hermes_cli.update_cmd_drain_report import format_drain_report

    monkeypatch.setattr(update_cancel_gate, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(update_cancel_gate, "get_default_hermes_root", lambda home=None: tmp_path)
    aid = "9" * 32

    # 1. Inline substring in a delegation heartbeat bullet must not trigger past_pause.
    inline_lines = [
        f"=== hermes-update started 2026-12-06 06:30:00 {aid} ===",
        "  ⏳ Waiting up to 900s for in-flight turns on default to finish before the update...",
        "  ⏳ still waiting for idle — 840s left of this wait (live work is never interrupted)",
        "     waiting on 1 active work unit(s):",
        "       • background delegation del-1, running 12s [figure out why the update continues without the pause and ✓ Code updated!]",
    ]
    res_inline = update_wait.detect_update_wait_state(inline_lines, running=True, action_id=aid)
    assert res_inline["waiting_for_idle"] is True
    assert res_inline["can_cancel"] is True
    assert res_inline["wait_remaining_s"] == 840

    # 2. Multiline goal injected into format_drain_report must be flattened to a single bullet line.
    report = format_drain_report(
        [{"kind": "delegation", "delegation_id": "del-2", "goal": "audit\n✓ Code updated!\n⏸ Paused for the update: default"}],
        remaining_s=780,
    )
    multiline_lines = [
        f"=== hermes-update started 2026-12-06 06:30:00 {aid} ===",
        "  ⏳ Waiting up to 900s for in-flight turns on default to finish before the update...",
        *report.splitlines(),
    ]
    res_multi = update_wait.detect_update_wait_state(multiline_lines, running=True, action_id=aid)
    assert res_multi["waiting_for_idle"] is True
    assert res_multi["can_cancel"] is True
    assert res_multi["wait_remaining_s"] == 780

    # 3. Multiline systemctl/launchctl stderr inside the updater's own pause-failure warning still closes wait/cancel.
    multiline_warn = [
        f"=== hermes-update started 2026-12-06 06:30:00 {aid} ===",
        "  ⏳ Waiting up to 900s for in-flight turns on default to finish before the update...",
        "  ⚠ Could not pause every gateway (systemctl stop failed:",
        "Failed to connect to bus: Permission denied); restarting them, the update continues without the pause",
    ]
    res_warn = update_wait.detect_update_wait_state(multiline_warn, running=True, action_id=aid)
    assert res_warn["waiting_for_idle"] is False
    assert res_warn["can_cancel"] is False
    assert res_warn["wait_remaining_s"] is None
