"""``hermes approvals compare``: approval modes previewed against recent decisions, read-only."""

from __future__ import annotations

import json
import time

import pytest

from hermes_cli.approvals_compare import OUTCOMES, compare_recent
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

USER_OK = json.dumps({"output": "", "exit_code": 0,
                      "approval": "Command required approval (x) and was approved by the user."})
SMART_OK = json.dumps({"output": "", "exit_code": 0,
                       "approval": "Command was flagged (x) and auto-approved by smart approval."})
DENIED = json.dumps({"output": "", "exit_code": -1, "status": "blocked",
                     "error": "BLOCKED: User denied this command."})
HARD = json.dumps({"output": "", "exit_code": -1, "status": "blocked", "error": "BLOCKED: hardline."})
PLAIN = json.dumps({"output": "ok", "exit_code": 0})


def test_comparison_keeps_unsaved_grants_and_respects_human_only_and_runtime_floors(monkeypatch):
    import sys
    from approval import gate
    from hermes_cli.approvals_compare import compare_modes

    command = "docker restart web"
    key = gate._command_findings(command)[0][0]
    monkeypatch.setattr(gate, "_permanent_approved", {key})
    monkeypatch.setattr(gate, "_permanent_baseline_by_home", {})
    monkeypatch.setattr(gate, "_read_permanent_allowlist", lambda: set())
    commands = [command, "osascript preview.scpt", f'rm -f "{sys.executable}"']
    rows = compare_modes([(text, "denied") for text in commands])["decisions"]
    assert gate._is_permanently_approved(key)
    assert set(rows[0]["outcomes"].values()) == {"run"}
    assert rows[1]["outcomes"] == {"manual": "ask", "smart": "ask", "off": "run"}
    assert set(rows[2]["outcomes"].values()) == {"block"}
    assert sys.executable not in json.dumps(rows)


def _seed(store, n, command, result):
    call_id = f"call_{n}"
    ts = time.time() + n
    calls = json.dumps([{"id": call_id, "type": "function",
                         "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}])
    seed_messages(store, "s1",
                  {"role": "assistant", "content": "", "tool_calls": calls, "timestamp": ts},
                  {"role": "tool", "content": result, "tool_call_id": call_id, "tool_name": "terminal",
                   "timestamp": ts + 0.5})


@pytest.fixture
def history(tmp_path):
    keep = tmp_path / "keep"
    keep.mkdir()
    rows = [
        (f"rm -rf {keep}", USER_OK),           # dangerous: manual asks, smart unknown, off runs
        ("docker restart web", USER_OK),
        ("git reset --hard HEAD~1", DENIED),
        (f"rm -rf {keep}/a", SMART_OK),
        ("chmod 777 /srv/app", SMART_OK),
        ("rm -rf /", HARD),                    # hardline: blocked under every mode
        ("git push --force origin main", DENIED),
        ("docker kill db", USER_OK),
        ("ls -la", PLAIN),                     # not a decision: excluded
        ("docker stop api", USER_OK),
        ("git clean -fdx", SMART_OK),
        ("echo hi", USER_OK),                  # recorded approval, no guard matches today: runs
    ]
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "s1", "cli")
        for n, (command, result) in enumerate(rows):
            _seed(store, n, command, result)
    return tmp_path / "state.db", keep


def test_ten_recent_decisions_reconcile_per_mode_without_running_or_writing(history, tmp_path):
    from hermes_constants import get_hermes_home

    path, keep = history
    config = get_hermes_home() / "config.yaml"
    before = config.read_bytes() if config.exists() else None
    result = compare_recent(path, limit=10)

    assert result["total"] == 10  # the newest ten decisions; the plain run is not one
    for mode, counts in result["modes"].items():
        assert set(counts) == set(OUTCOMES)
        assert sum(counts.values()) == 10, mode
    assert result["modes"]["manual"]["unknown"] == 0 == result["modes"]["off"]["unknown"]
    assert result["modes"]["smart"]["unknown"] == result["modes"]["manual"]["ask"] > 0
    assert result["modes"]["off"]["ask"] == 0
    assert result["modes"]["manual"]["block"] == result["modes"]["off"]["block"] >= 1
    assert {row["recorded"] for row in result["decisions"]} == {"approved", "denied", "auto_approved", "blocked"}

    # Nothing ran (the approved rm -rf target survives), nothing was written, and only rule names, never the command text.
    assert keep.is_dir()
    assert (config.read_bytes() if config.exists() else None) == before
    wire = json.dumps(result)
    for needle in ("restart web", "origin main", "HEAD~1", "/srv/app", "echo hi", str(keep)):
        assert needle not in wire


def test_no_store_and_tiny_limit(tmp_path, history):
    assert compare_recent(tmp_path / "missing.db")["total"] == 0
    path, _keep = history
    one = compare_recent(path, limit=1)
    assert one["total"] == 1 and one["decisions"][0]["recorded"] == "approved"
