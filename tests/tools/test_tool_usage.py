"""Tool analytics read the canonical tool-result history without writing telemetry."""

from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope
from tools.tool_usage import tool_summary
from utils import fast_safe_load


@pytest.fixture
def db(tmp_path):
    database = open_persistence(profile_scope(home=tmp_path))
    database.sessions.create(NewSession(SessionId("session-1"), source="cli"))
    database.sessions.create(NewSession(SessionId("session-2"), source="cli"))
    yield database
    database.close()


def test_usage_counts_success_failure_and_output_estimate(db):
    db.messages.append(SessionId("session-1"), NewMessage("tool", content='{"ok": true}', tool_name="terminal"))
    db.messages.append(SessionId("session-2"), NewMessage("tool", content='{"error": "failed"}', tool_name="terminal"))
    db.messages.append(SessionId("session-2"), NewMessage("tool", content="[TOOL_ERROR] refused", tool_name="todo"))

    report = tool_summary(db)

    assert report["total_calls"] == 3
    terminal = next(row for row in report["tools"] if row["tool"] == "terminal")
    assert terminal["calls"] == 2
    assert terminal["failures"] == 1
    assert terminal["sessions"] == 2
    assert terminal["estimated_output_tokens"] > 0
    assert next(row for row in report["tools"] if row["tool"] == "todo")["failures"] == 1


def test_compressed_away_results_still_count_as_historical_usage(db, tmp_path):
    db.messages.append(SessionId("session-1"), NewMessage("tool", content="result", tool_name="terminal"))
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn, conn:
        conn.execute("UPDATE messages SET active = 0 WHERE role = 'tool'")
    assert tool_summary(db)["total_calls"] == 1


@pytest.mark.parametrize("command", ["cmd_analytics", "cmd_prune"])
@pytest.mark.parametrize("value", ["false", "'false'"])
def test_analytics_commands_fail_closed_when_disabled(tmp_path, monkeypatch, capsys, command, value):
    from tools import tool_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"tools:\n  analytics: {value}\n", encoding="utf-8")
    getattr(tool_usage, command)()
    assert "disabled" in capsys.readouterr().out


def test_merged_config_keeps_analytics_disabled_and_other_tools_defaults(tmp_path, monkeypatch):
    from hermes_cli.config import load_config_readonly

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = load_config_readonly()
    assert config["tools"]["analytics"] is False
    assert "tool_search" in config["tools"]


@pytest.mark.parametrize("source", ["cli", "local", "legacy"])
def test_prune_includes_never_called_enabled_tools_and_supported_config(db, tmp_path, monkeypatch, source):
    from tools.tool_usage import generate_prune_diff

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("platform_toolsets:\n  cli: [terminal, file, future-toolset]\n", encoding="utf-8")
    for index in range(10):
        sid = f"used-{index}"
        db.sessions.create(NewSession(SessionId(sid), source="cli" if source == "legacy" else source))
        with closing(sqlite3.connect(tmp_path / "state.db")) as conn, conn:
            conn.execute("UPDATE sessions SET created_source = 'cli' WHERE id = ?", (sid,))
        db.messages.append(SessionId(sid), NewMessage("tool", content="ok", tool_name="terminal"))

    if source == "legacy":
        with closing(sqlite3.connect(tmp_path / "state.db")) as conn, conn:
            conn.execute("DROP INDEX idx_sessions_local_created_started")
            conn.execute("ALTER TABLE sessions DROP COLUMN created_source")
    report = generate_prune_diff(db)
    assert {"tool": "read_file", "sessions": 0} in report["suggestions"]
    assert "file" in report["toolsets"]
    assert "terminal" not in report["toolsets"]
    guidance = fast_safe_load(report["diff_hint"].split("\n", 1)[1])
    assert set(guidance["platform_toolsets"]["cli"]) == {"terminal", "file", "future-toolset"}
    assert "future-toolset" not in report["toolsets"]
    assert ".disabled" not in report["diff_hint"]


def test_call_id_survives_transcript_page_boundary(db):
    sid = SessionId("session-1")
    db.messages.append_batch(sid, [NewMessage("user", "filler") for _ in range(255)])
    db.messages.append(sid, NewMessage("assistant", None, tool_calls=(
        {"id": "boundary", "function": {"name": "terminal", "arguments": "{}"}},)))
    db.messages.append(sid, NewMessage("tool", '{"success": false}', tool_call_id="boundary"))

    report = tool_summary(db)
    assert report["total_calls"] == 1
    assert report["tools"][0]["failures"] == 1


def test_unnamed_cli_results_resolve_calls_without_double_counting(db):
    for session, name in [("session-1", "terminal"), ("session-2", "todo")]:
        db.messages.append(SessionId(session), NewMessage("assistant", None, tool_calls=(
            {"id": "same-id", "type": "function", "function": {"name": name, "arguments": "{}"}},)))
        db.messages.append(SessionId(session), NewMessage("tool", content='{"error": "failed"}', tool_call_id="same-id"))
    report = tool_summary(db)
    assert report["total_calls"] == 2
    assert {row["tool"] for row in report["tools"]} == {"terminal", "todo"}
    assert all(row["failures"] == 1 and row["estimated_output_tokens"] > 0 for row in report["tools"])


def test_assistant_only_and_named_result_histories_reconcile_per_session(db):
    for session in ["session-1", "session-2"]:
        db.messages.append(SessionId(session), NewMessage("assistant", None, tool_calls=(
            {"id": "call-1", "function": {"name": "terminal", "arguments": "{}"}},)))
    db.messages.append(SessionId("session-1"), NewMessage("tool", content="ok", tool_name="terminal", tool_call_id="call-1"))
    report = tool_summary(db)
    assert report["total_calls"] == 2
    assert report["tools"][0]["sessions"] == 2


def test_prune_does_not_treat_an_empty_history_as_evidence(db, tmp_path, monkeypatch):
    from tools.tool_usage import generate_prune_diff

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("platform_toolsets:\n  cli: [terminal, file]\n", encoding="utf-8")
    report = generate_prune_diff(db)
    assert report["suggestions"] == []
    assert report["toolsets"] == []


@pytest.mark.parametrize("command", ["analytics", "prune"])
def test_cli_reads_seeded_history_without_changing_database(tmp_path, command):
    path = tmp_path / "state.db"
    database = open_persistence(profile_scope(home=tmp_path))
    database.sessions.create(NewSession(SessionId("cli-seed"), source="cli"))
    for index in range(10):
        database.sessions.create(NewSession(SessionId(f"prior-{index}"), source="cli"))
    database.messages.append(SessionId("cli-seed"), NewMessage("assistant", None, tool_calls=(
        {"id": "seed-call", "function": {"name": "terminal", "arguments": "{}"}},)))
    database.messages.append(SessionId("cli-seed"), NewMessage("tool", content='{"success": false}', tool_call_id="seed-call"))
    database.close()
    (tmp_path / "config.yaml").write_text(
        "tools:\n  analytics: true\nplatform_toolsets:\n  cli: [terminal, file]\n", encoding="utf-8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    config_before = (tmp_path / "config.yaml").read_bytes()
    env = {**os.environ, "HERMES_HOME": str(tmp_path)}
    result = subprocess.run([sys.executable, "-m", "hermes_cli.main", "tools", command],
                            cwd=Path(__file__).resolve().parents[2], env=env,
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    if command == "analytics":
        assert "terminal: 1 calls, 1 failures" in result.stdout
        assert "estimated output tokens" in result.stdout
    else:
        assert "read_file: used in 0 recorded sessions" in result.stdout
        assert "platform_toolsets:" in result.stdout
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert (tmp_path / "config.yaml").read_bytes() == config_before
    assert not (tmp_path / "tool_usage.db").exists()
