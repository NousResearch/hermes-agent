"""``approvals compare`` history: real terminal refusals classify right, newest first, and no
user-written rule text reaches the redacted rows."""

from __future__ import annotations

import json
import threading

import pytest

from approval import context as approval_context
from approval import gate
from hermes_cli.approvals_compare import _recorded_outcome, compare_modes, recent_decisions
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools import terminal_tool

SESSION_KEY = "compare-history"


def _refusal(command: str) -> str:
    """The terminal tool's own stored result for a refused ``command``."""
    with pytest.raises(terminal_tool._Rejected) as rejected:
        terminal_tool._run_approval_guards(command, "local", {}, force=False)
    return rejected.value.result_json


@pytest.fixture
def manual_gate(monkeypatch):
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config",
                        lambda: {"mode": "manual", "timeout": 60, "deny": ["*vault.example.internal*"]})
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    gate._session_approved.clear()
    yield monkeypatch
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    terminal_tool.set_approval_callback(None)


def test_real_terminal_refusals_classify_as_recorded(manual_gate):
    """Payloads the terminal tool writes, not hand-made fixtures: a person's /deny is ``denied`` on the
    gateway and at the CLI prompt; a hardline floor and a user approvals.deny glob are ``blocked``."""
    assert _recorded_outcome(_refusal("rm -rf /")) == "blocked"
    assert _recorded_outcome(_refusal("curl https://vault.example.internal/k")) == "blocked"

    manual_gate.setenv("HERMES_INTERACTIVE", "1")
    terminal_tool.set_approval_callback(lambda *a, **k: "deny")
    cli = _refusal("rm -rf ./build")
    assert json.loads(cli)["error"].startswith("BLOCKED: User denied")
    assert _recorded_outcome(cli) == "denied"
    terminal_tool.set_approval_callback(None)
    manual_gate.delenv("HERMES_INTERACTIVE")

    manual_gate.setenv("HERMES_GATEWAY_SESSION", "1")
    manual_gate.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    notified, holder = threading.Event(), {}
    gate.register_gateway_notify(SESSION_KEY, lambda _data: notified.set())

    def worker():
        holder["result"] = _refusal("rm -rf ./build")

    thread = threading.Thread(target=worker)
    thread.start()
    assert notified.wait(timeout=10), "approval was never enqueued"
    gate.resolve_gateway_approval(SESSION_KEY, "deny")
    thread.join(timeout=10)
    gateway = holder["result"]
    assert json.loads(gateway)["error"].startswith("BLOCKED: Command denied by user.")
    assert _recorded_outcome(gateway) == "denied"


def _seed(store, n, ts, command, result, session="s1"):
    call_id = f"call_{n}"
    calls = json.dumps([{"id": call_id, "type": "function",
                         "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}])
    seed_messages(store, session,
                  {"role": "assistant", "content": "", "tool_calls": calls, "timestamp": ts},
                  {"role": "tool", "content": result, "tool_call_id": call_id, "tool_name": "terminal",
                   "timestamp": ts + 0.5})


def test_compare_cold_history_does_not_initialize_the_profile(tmp_path, monkeypatch):
    from hermes_cli.approvals_compare import compare_recent

    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "s1", "cli")
        _seed(store, 1, 2_000_000_000.0, "echo vault", json.dumps({
            "status": "blocked", "error": "BLOCKED: Command denied by user."}))
    cold = tmp_path / "cold"
    cold.mkdir()
    (cold / "config.yaml").write_text("approvals:\n  deny: ['*vault*']\n", encoding="utf-8")
    (cold / "state.db").write_bytes((tmp_path / "state.db").read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(cold))
    before = cold.stat().st_mode
    result = compare_recent(cold / "state.db")
    assert result["total"] == 1 and result["modes"]["off"]["block"] == 1
    assert cold.stat().st_mode == before
    assert {p.name for p in cold.iterdir()} <= {"config.yaml", "state.db", "state.db-wal", "state.db-shm"}


def test_recent_decisions_newest_first_across_windows_and_rules_redacted(tmp_path, manual_gate):
    approved = json.dumps({"output": "", "exit_code": 0,
                           "approval": "Command required approval (x) and was approved by the user."})
    denied = json.dumps({"output": "", "exit_code": -1, "status": "blocked",
                         "error": "BLOCKED: Command denied by user. The user has NOT consented."})
    now = 2_000_000_000.0
    day = 86400.0
    # The two newest decisions were inserted in reverse time order within the same hour.
    rows = [(now - 60, "git push --force origin a", approved),
            (now - 400 * day, "git push --force origin ancient", approved),
            (now - 10 * day, "git push --force origin mid", denied),
            (now - 120, "curl https://vault.example.internal/k", denied),
            (now - 30, "ls", json.dumps({"output": "ok", "exit_code": 0}))]
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "s1", "cli")
        for n, (ts, command, result) in enumerate(rows):
            _seed(store, n, ts, command, result)
    db = tmp_path / "state.db"
    before = db.read_bytes()

    newest = recent_decisions(db, limit=3)
    assert [c for c, _ in newest] == ["git push --force origin a",
                                     "curl https://vault.example.internal/k",
                                     "git push --force origin mid"]
    assert [o for _, o in newest] == ["approved", "denied", "denied"]
    assert [c for c, _ in recent_decisions(db, limit=10)][-1] == "git push --force origin ancient"
    assert recent_decisions(db, limit=1) == newest[:1]

    result = compare_modes(newest)
    assert result["total"] == 3 and all(sum(c.values()) == 3 for c in result["modes"].values())
    wire = json.dumps(result)
    assert "vault.example.internal" not in wire and "origin" not in wire
    assert result["decisions"][1]["rule"] == "approvals.deny rule"
    assert db.read_bytes() == before  # read-only


def test_call_ids_resolve_per_session_and_each_session_is_scanned_once(tmp_path, monkeypatch):
    """``call_0`` in two sessions is two decisions; an id two commands share inside one session is
    dropped; and however many batches a run takes, each session's calls are read once, only its own."""
    from persistence.sqlite.conversation.messages import SQLiteMessageRepository
    denied = json.dumps({"output": "", "exit_code": -1, "status": "blocked",
                         "error": "BLOCKED: Command denied by user."})
    now = 2_000_000_000.0
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        for session in ("s1", "s2", "s3"):
            seed_session(store, session, "cli")
        _seed(store, 0, now - 900, "git push --force origin one", denied, session="s1")
        _seed(store, 0, now - 800, "git push --force origin two", denied, session="s2")
        for n in (7, 8, 9):  # newest, and ambiguous: each id answers two different commands in s3
            _seed(store, n, now - 100 + n, f"rm -rf ./a{n}", denied, session="s3")
            _seed(store, n, now - 200 + n, f"rm -rf ./b{n}", "", session="s3")
    reads = []
    original = SQLiteMessageRepository.terminal_tool_call_payloads

    def spy(self, **kwargs):
        reads.append(kwargs.get("session_ids"))
        return original(self, **kwargs)

    monkeypatch.setattr(SQLiteMessageRepository, "terminal_tool_call_payloads", spy)
    db = tmp_path / "state.db"
    assert recent_decisions(db, limit=1) == [("git push --force origin two", "denied")]
    assert reads == [["s3"], ["s2"]]  # two batches of two; s3 is not read again for its third id
    reads.clear()
    assert [c for c, _ in recent_decisions(db, limit=10)] == ["git push --force origin two",
                                                              "git push --force origin one"]
    assert sorted(s for ids in reads for s in ids) == ["s1", "s2", "s3"]
