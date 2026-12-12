"""Tests: kanban persist boundaries redact only registered secrets.

Regression for #167124: comment bodies, completion summaries/results, block
reasons, review payloads and metadata are authored artifacts. They are
scrubbed against the vault and secret-source registries only — credential-
shaped text (example tokens, test tallies, doc lines) survives byte-exact,
even when security.redact_secrets is off. A value registered in either
registry is still masked before the value reaches the DB. Uses the same
worker_env fixture pattern as test_kanban_tools.py.
"""
from __future__ import annotations

import json

import pytest


# ---------------------------------------------------------------------------
# Shared fixture — mirrors test_kanban_tools.py
# ---------------------------------------------------------------------------

@pytest.fixture
def worker_env(monkeypatch, tmp_path):
    """Isolated HERMES_HOME with a running task; returns the task id."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="worker-test", assignee="test-worker")
        kb.claim_task(conn, tid)
        run_id = kb._current_run_id(conn, tid)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    return tid


@pytest.fixture
def register_vault_value():
    """Register exact vault values for the test's home; clear afterwards."""
    from agent.redact import clear_vault_redaction_values, register_vault_redaction_value

    def _register(value):
        register_vault_redaction_value(value)
        return value

    yield _register
    clear_vault_redaction_values()


# ---------------------------------------------------------------------------
# Positive tests — registered secrets are masked
# ---------------------------------------------------------------------------

def test_kanban_comment_body_scrubbed_github_pat(worker_env, register_vault_value):
    """A registered ghp_ PAT in a comment body must be masked before DB write."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    secret = register_vault_value("ghp_" + "A" * 40)
    kt._handle_comment({"task_id": worker_env, "body": f"token: {secret}"})
    conn = kbc.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
    finally:
        conn.close()
    assert comments, "expected at least one comment"
    stored = comments[-1].body
    assert secret not in stored
    assert "«redacted-vault-secret»" in stored


def test_kanban_block_reason_scrubbed_jwt(worker_env, register_vault_value):
    """A registered JWT in a block reason must be masked before DB write."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    # Minimal valid-ish JWT (header.payload.sig)
    jwt = register_vault_value(
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        ".eyJzdWIiOiIxMjM0NTY3ODkwIn0"
        ".dozjgNryP4J3jVmNHl0w5N_5NjP1-iXkpHgcth826Iw"
    )
    kt._handle_block({"reason": f"Bearer {jwt}"})
    conn = kbc.connect()
    try:
        run = kb.latest_run(conn, worker_env)
    finally:
        conn.close()
    # block_task stores reason as run.summary
    assert run is not None
    assert run.outcome == "blocked"
    stored = run.summary or ""
    assert jwt not in stored


# ---------------------------------------------------------------------------
# Negative test — plain text passes through unchanged
# ---------------------------------------------------------------------------

def test_kanban_comment_no_secret_passthrough(worker_env):
    """Plain text without credential patterns must pass through unchanged."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    plain = "hello from the pipeline — no secrets here"
    kt._handle_comment({"task_id": worker_env, "body": plain})
    conn = kbc.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
    finally:
        conn.close()
    stored = comments[-1].body
    assert stored == plain


# ---------------------------------------------------------------------------
# Registry redaction ignores the redact_secrets preference (#167124)
# ---------------------------------------------------------------------------

def test_registered_value_masked_when_redaction_opted_out(worker_env, monkeypatch, register_vault_value):
    """A registered value is masked even when HERMES_REDACT_SECRETS=false.

    The registries are a hard boundary; the preference only gates the
    credential-shape classifier, which no longer runs at this boundary.
    """
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "false")
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    secret = register_vault_value("ghp_" + "C" * 40)
    kt._handle_comment({"task_id": worker_env, "body": f"token: {secret}"})
    conn = kbc.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
    finally:
        conn.close()
    stored = comments[-1].body
    assert secret not in stored
    assert "«redacted-vault-secret»" in stored


def test_kanban_comment_example_token_survives(worker_env, monkeypatch):
    """Regression for #167124: credential-shaped example text survives persist.

    A runbook usage line and a test tally are authored content, not secrets.
    With security.redact_secrets off they must persist byte-exact — the old
    force=True shape pass masked both.
    """
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "false")
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    body = (
        "Usage: marisa_release_smoke.py --tag v1.0 --pass example-token-123 [--config FILE]\n"
        "bash scripts/approval/tests/run.sh -> PASS=667 FAIL=0"
    )
    kt._handle_comment({"task_id": worker_env, "body": body})
    conn = kbc.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
    finally:
        conn.close()
    stored = comments[-1].body
    assert stored == body


def test_kanban_comment_secret_source_value_masked(worker_env, monkeypatch):
    """A value applied from a secret source is masked at the persist boundary."""
    import os

    from agent.redact_secret_sources import publish_secret_source_values
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    home = os.environ["HERMES_HOME"]
    secret = "pw1longer-value99"
    publish_secret_source_values(home, {"DB_PASSWORD": secret})
    try:
        kt._handle_comment({"task_id": worker_env, "body": f"DB_PASSWORD={secret}"})
    finally:
        publish_secret_source_values(home, {})
    conn = kbc.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
    finally:
        conn.close()
    stored = comments[-1].body
    assert secret not in stored
    assert "«redacted:secret-source»" in stored


# ---------------------------------------------------------------------------
# Negative test — legacy result field is also scrubbed
# ---------------------------------------------------------------------------

def test_kanban_complete_result_field_scrubbed(worker_env, register_vault_value):
    """A registered sk- key in the legacy result field must be scrubbed."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    secret = register_vault_value("sk-" + "D" * 48)
    kt._handle_complete({"result": f"finished with key={secret}"})
    conn = kbc.connect()
    try:
        run = kb.latest_run(conn, worker_env)
    finally:
        conn.close()
    assert run is not None
    assert run.outcome == "completed"
    stored = run.summary or ""
    assert secret not in stored


def test_kanban_create_body_scrubbed_api_key(worker_env, register_vault_value):
    """A registered sk- key in a kanban_create body must be masked before the DB write.

    _handle_create was the only one of the five kanban write paths that
    persisted free text verbatim (#92354) — every other path already
    called the persist redactor. The registered value is replaced by the
    vault sentinel; titles are masked under the same contract.
    """
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    secret = register_vault_value("sk-" + "a" * 30)
    out = json.loads(kt._handle_create({
        "title": f"rotate {secret} now",
        "assignee": "test-worker",
        "body": f"complete using {secret}",
    }))
    assert out["ok"] is True
    conn = kbc.connect()
    try:
        task = kb.get_task(conn, out["task_id"])
    finally:
        conn.close()
    assert task is not None
    assert secret not in (task.body or "")
    assert "«redacted-vault-secret»" in (task.body or "")
    # Titles are free text too and masked under the same contract —
    # a key pasted into a title would otherwise survive in board listings
    # and dispatcher logs (review follow-up on #92354).
    assert secret not in (task.title or "")
    assert "«redacted-vault-secret»" in (task.title or "")


def test_kanban_create_secret_free_body_passthrough(worker_env):
    """A secret-free body must pass through byte-for-byte."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    body = "Investigate the flaky e2e suite and report findings."
    out = json.loads(kt._handle_create({
        "title": "plain task",
        "assignee": "test-worker",
        "body": body,
    }))
    assert out["ok"] is True
    conn = kbc.connect()
    try:
        task = kb.get_task(conn, out["task_id"])
    finally:
        conn.close()
    assert task is not None
    assert task.body == body


def test_kanban_complete_corrupting_metadata_stays_structured(worker_env, register_vault_value):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    secret = register_vault_value("DB_PASSWORD=pw1longer" + "value99")
    response = json.loads(kt._handle_complete({
        "summary": "done",
        "metadata": {"headers": secret, "safe": "keep"},
    }))
    assert response["ok"] is True
    conn = connect()
    try:
        metadata = kb.latest_run(conn, worker_env).metadata
    finally:
        conn.close()
    assert metadata["safe"] == "keep"
    assert secret not in json.dumps(metadata)


def test_kanban_complete_escaped_registered_value_masked(worker_env, monkeypatch, register_vault_value):
    """#167124: a registered value needing JSON escaping (quote, backslash) is
    masked in persisted metadata even with redaction opted out. The registry
    holds raw values, so matching the serialized form alone would miss it."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    monkeypatch.setenv("HERMES_REDACT_SECRETS", "false")
    secret = register_vault_value('sec"ret\\key')
    response = json.loads(kt._handle_complete({
        "summary": "done",
        "metadata": {"headers": secret, "safe": "keep"},
    }))
    assert response["ok"] is True
    conn = connect()
    try:
        metadata = kb.latest_run(conn, worker_env).metadata
    finally:
        conn.close()
    assert metadata["safe"] == "keep"
    assert secret not in json.dumps(metadata)
    assert metadata["headers"] == "«redacted-vault-secret»"


def test_kanban_request_review_corrupting_metadata_stays_structured(worker_env, monkeypatch, register_vault_value):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    secret = register_vault_value("DB_PASSWORD=pw1longer" + "value99")
    conn = connect()
    try:
        run = kb.latest_run(conn, worker_env)
    finally:
        conn.close()
    assert run is not None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run.id))
    response = json.loads(kt._handle_request_review({
        "summary": "ready for review",
        "metadata": {"headers": secret, "safe": "keep"},
    }))
    assert "error" not in response, response
    conn = connect()
    try:
        metadata = kb.latest_run(conn, worker_env).metadata
    finally:
        conn.close()
    assert metadata is not None
    assert metadata["safe"] == "keep"
    assert secret not in json.dumps(metadata)


def test_kanban_complete_list_held_secret_keeps_sibling_fields(worker_env, register_vault_value):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect

    secret = register_vault_value("DB_PASSWORD=pw1longer" + "value99")
    response = json.loads(kt._handle_complete({
        "summary": "done",
        "metadata": {"commands_run": [secret, "ls"], "safe": "keep"},
    }))
    assert response["ok"] is True
    conn = connect()
    try:
        metadata = kb.latest_run(conn, worker_env).metadata
    finally:
        conn.close()
    assert metadata["safe"] == "keep"
    assert metadata["commands_run"][1] == "ls"
    assert secret not in json.dumps(metadata)
