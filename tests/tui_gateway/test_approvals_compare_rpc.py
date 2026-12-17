"""approvals.compare: the Safety page's mode preview reads the requested profile's history, answers
the declared contract, and writes nothing."""

from __future__ import annotations

import json
import time
from pathlib import Path

import hermes_yaml as yaml

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server
from tui_gateway.contracts.config_free_tier_control import ApprovalsCompareResult

APPROVED = json.dumps({"output": "", "exit_code": 0,
                       "approval": "Command required approval (x) and was approved by the user."})


def _seed(home: Path, commands: list[str]) -> None:
    with open_persistence(profile_scope(home=home), eager=True) as store:
        seed_session(store, "s1", "cli")
        for n, command in enumerate(commands):
            calls = json.dumps([{"id": f"call_{n}", "type": "function",
                                 "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}])
            ts = time.time() + n
            seed_messages(store, "s1",
                          {"role": "assistant", "content": "", "tool_calls": calls, "timestamp": ts},
                          {"role": "tool", "content": APPROVED, "tool_call_id": f"call_{n}",
                           "tool_name": "terminal", "timestamp": ts + 0.5})


def test_compare_uses_launch_terminal_when_backend_is_not_configured(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "modal")
    (tmp_path / "config.yaml").write_text("approvals: {mode: manual}\n", encoding="utf-8")
    _seed(tmp_path, ["docker restart web", "docker kill db"])
    result = server._methods["approvals.compare"]("rid", {})["result"]
    assert result["env_type"] == "modal"
    assert result["modes"]["manual"] == {"run": 2, "block": 0, "ask": 0, "unknown": 0}


def test_compare_reads_the_named_profile_and_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "modal")  # secondary profile must not inherit it
    launch, worker = tmp_path / "launch", tmp_path / "profiles" / "code"
    for home in (launch, worker):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(yaml.safe_dump({"approvals": {"mode": "manual"}}), encoding="utf-8")
    monkeypatch.setattr(server, "_hermes_home", launch)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(server, "_profile_home", lambda name: worker if (name or "").strip() == "code" else None)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    _seed(launch, ["docker restart web"])
    _seed(worker, ["docker restart web", "docker kill db", "echo hi"])
    before = (worker / "config.yaml").read_bytes()

    result = server._methods["approvals.compare"]("rid", {"profile": "code", "limit": 10})["result"]

    ApprovalsCompareResult.model_validate(result)
    assert result["total"] == 3
    assert result["modes"]["manual"] == {"run": 1, "ask": 2, "block": 0, "unknown": 0}
    assert result["modes"]["smart"] == {"run": 1, "ask": 0, "block": 0, "unknown": 2}
    assert result["modes"]["off"] == {"run": 3, "ask": 0, "block": 0, "unknown": 0}
    assert (worker / "config.yaml").read_bytes() == before
    assert "restart web" not in json.dumps(result)

    (worker / "config.yaml").write_text(yaml.safe_dump({
        "terminal": {"backend": "modal"}, "approvals": {"deny": ["echo hi"]},
    }), encoding="utf-8")
    scoped = server._methods["approvals.compare"]("rid2", {"profile": "code"})["result"]
    assert scoped["env_type"] == "modal"
    assert scoped["modes"]["manual"] == {"run": 2, "block": 1, "ask": 0, "unknown": 0}
    assert "echo hi" not in json.dumps(scoped)

    def unreadable(**kwargs):
        raise ValueError("private history fragment")

    monkeypatch.setattr("hermes_cli.approvals_compare.compare_recent", unreadable)
    failed = server._methods["approvals.compare"]("rid", {"profile": "code", "limit": 10})
    assert "error" in failed and "private history fragment" not in json.dumps(failed)
