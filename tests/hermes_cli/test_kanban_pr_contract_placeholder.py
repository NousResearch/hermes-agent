"""Regression: a reserved ``OWNER/<repo>`` completion contract must accept the
published PR of that repository instead of failing with "PR acceptance missing".

The card declares the owner only at publication time, so the persisted contract
is the literal ``OWNER/Schulrecht-NDS`` while ``metadata.published_pr`` names
the concrete repository. The placeholder binds a PR of the SAME repository
name — never a different one.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

PR_URL = "https://github.com/ChristianHaake/Schulrecht-NDS/pull/2701"


@pytest.fixture
def github(tmp_path, monkeypatch):
    """A local GitHub HTTP fixture: MERGED PR, required check green."""
    state = {"reads": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            sha = "a" * 40
            if self.path == "/graphql":
                value = {"data": {"repository": {"pullRequest": {
                    "headRefOid": sha, "baseRefName": "stage", "state": "MERGED",
                    "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                        {"context": "required", "app": {"databaseId": 1}}]}}}}}}
            elif "/rules/branches/" in self.path:
                value = [[]]
            elif "/check-runs" in self.path:
                run = {"id": 42, "name": "required", "head_sha": sha,
                       "app": {"id": 1}, "status": "completed", "conclusion": "success",
                       "html_url": "https://github.com/acme/repo/actions/runs/42"}
                value = [{"total_count": 1, "check_runs": [run]}]
            elif "/statuses" in self.path:
                value = [[]]
            elif "/pulls/" in self.path:
                value = {"head": {"sha": sha}, "base": {"ref": "stage"}, "state": "closed",
                         "merged": True}
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport sys,urllib.request\n"
                  f"u='http://127.0.0.1:{server.server_port}/'+sys.argv[2]\n"
                  "print(urllib.request.urlopen(u).read().decode())\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    kb.init_db()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_placeholder_owner_contract_accepts_the_published_pr(github):
    """OWNER/<repo> + a verified PR of that repo completes the card."""
    with connect() as conn:
        tid = kb.create_task(conn, title="Publish", completion_contract="OWNER/Schulrecht-NDS")
        assert kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR_URL})

        task = kb.get_task(conn, tid)
        assert task.status == "done"
        # The contract binds the concrete PR URL once the publication lands.
        contract = conn.execute(
            "SELECT completion_contract FROM tasks WHERE id=?", (tid,),
        ).fetchone()[0]
        assert contract == PR_URL

        receipts = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
        assert len(receipts) == 1
        assert receipts[0]["ok"] is True
        assert receipts[0]["pr_url"] == PR_URL
        # The GitHub readback actually happened (the PR was verified, not waved through).
        assert any("/graphql" in p for p in github["requests"])


def test_placeholder_owner_contract_rejects_a_different_repository(github):
    """The placeholder binds the repository NAME only — another repo stays rejected."""
    with connect() as conn:
        tid = kb.create_task(conn, title="Publish", completion_contract="OWNER/Schulrecht-NDS")
        assert not kb.complete_task(
            conn, tid, result="done",
            metadata={"published_pr": "https://github.com/ChristianHaake/Other/pull/2701"},
        )
        task = kb.get_task(conn, tid)
        assert task.status != "done"
        assert "PR acceptance missing" in (task.last_failure_error or "")


def test_concrete_owner_contract_still_requires_that_owner(github):
    """A concrete owner contract never matches a different owner."""
    with connect() as conn:
        tid = kb.create_task(conn, title="Publish", completion_contract="other-owner/Schulrecht-NDS")
        assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR_URL})
        assert kb.get_task(conn, tid).status != "done"


def test_exact_repo_contract_semantics_are_unchanged(github):
    """The exact ``owner/repo`` contract keeps matching only its own repository."""
    with connect() as conn:
        tid = kb.create_task(conn, title="Publish", completion_contract="ChristianHaake/Schulrecht-NDS")
        assert kb.complete_task(conn, tid, result="done", metadata={"published_pr": PR_URL})
        assert kb.get_task(conn, tid).status == "done"

        sibling = kb.create_task(conn, title="Publish", completion_contract="ChristianHaake/Schulrecht-NDS")
        assert not kb.complete_task(
            conn, sibling, result="done",
            metadata={"published_pr": "https://github.com/ChristianHaake/Other/pull/2701"},
        )
        assert kb.get_task(conn, sibling).status != "done"
