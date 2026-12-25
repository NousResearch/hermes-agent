"""A scripted app behind the real reader, store, job file and execution ledger."""

import json
from types import SimpleNamespace

import pytest

from awareness import consent, feeds, sort
from cron import executions
from hermes_cli.config import save_config
from tools.connectors.read import ConnectorReadError


class FakeApps:
    """Answers ``read_connector`` from a mailbox per source; ``down`` names the sources that fail."""

    def __init__(self):
        self.mail: dict[str, list[dict]] = {}
        self.down: set[str] = set()
        self.signed_out: set[str] = set()
        self.calls: list[tuple] = []

    def add(self, message_id, source="mcp:mail", **mail):
        self.mail.setdefault(source, []).append({"id": message_id, "labelIds": ["INBOX"], "subject": message_id,
                                                 "messageText": "hello", "sender": "Dana <dana@acme.example>", **mail})

    def read(self, source, tool, arguments, *, timeout, account=None):
        self.calls.append((source, tool, account))
        if source in self.signed_out:
            raise ConnectorReadError("AUTH_REQUIRED", "Run `hermes mcp login mail`.", sign_in=True)
        if source in self.down:
            raise ConnectorReadError("MCP_ERROR", "The server is down.")
        box = self.mail.get(source, [])
        if tool == "GMAIL_GET_PROFILE":
            data = {"historyId": str(len(box))}
        elif tool == "GMAIL_LIST_HISTORY":
            data = {"historyId": str(len(box)), "history": [
                {"id": str(n), "messagesAdded": [{"message": {"id": m["id"], "labelIds": m["labelIds"]}}]}
                for n, m in enumerate(box, 1) if n > int(arguments["start_history_id"])]}
        elif tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            data = next(m for m in box if m["id"] == arguments["message_id"])
            if data.get("broken"):
                raise ConnectorReadError("TIMEOUT", "Gmail did not answer.")
        else:
            raise ConnectorReadError("TOOL_NOT_FOUND", tool)
        return {"data": {"data": data}, "data_use": ["no_training"]}


@pytest.fixture
def apps(monkeypatch):
    fake = FakeApps()
    monkeypatch.setattr(feeds, "read_connector", fake.read)
    save_config({"mcp_servers": {"mail": {"command": "x"}, "mail2": {"command": "x"}},
                 "awareness": {"quiet_start": "00:00", "quiet_end": "00:00", "digest_at": "23:59"}})
    return fake


@pytest.fixture
def verdicts(monkeypatch):
    """The sorting model's answer: ``verdicts[subject]``, else needs_now. ``None`` stands for a broken reply."""
    answers: dict[str, str | None] = {}

    def call(task, *, messages, **_):
        rows = json.loads(messages[1]["content"].split("```json\n")[1].split("\n```")[0])
        reply = {row["id"]: [answers.get(row["subject"], "needs_now"), "why"] for row in rows}
        content = "sorry, no" if None in [value for value, _ in reply.values()] else json.dumps(reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(sort, "call_llm", call)
    return answers


@pytest.fixture
def fire():
    """One fire of the job: its pre-check's output as ``(data or None, finish)``."""
    from awareness.check import run_check

    def run():
        job = consent.find_job()
        execution = executions.create_execution(job["id"], source="direct")["id"]
        executions.mark_execution_running(execution)
        body, _, gate = run_check({**job, "execution_id": execution}).rpartition("\n")
        data = json.loads(body) if json.loads(gate)["wakeAgent"] else None
        return data, lambda ok=True: executions.finish_execution(execution, success=ok, error=None if ok else "boom")

    def run_and_finish(ok=True):
        data, finish = run()
        finish(ok)
        return data

    run_and_finish.start = run
    return run_and_finish
