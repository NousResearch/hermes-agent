"""A completed card's attached files reach the subscriber's chat.

A worker in an isolated sandbox hands files over with kanban_attach: the
files live under the board's attachments dir and never show up as paths in
the completion payload or the result, so the artifact upload must read them
from the card itself.
"""
import asyncio
from types import SimpleNamespace

from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


class FileAdapter:
    def __init__(self):
        self.documents = []

    @staticmethod
    def extract_local_files(content):
        return [], content

    async def send_document(self, chat_id, file_path, metadata=None):
        self.documents.append((chat_id, file_path))


def _runner():
    return GatewayRunner.__new__(GatewayRunner)


def _completed_card_with_attachment(data=b"the report\n"):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="write the report", assignee="worker")
        kb.store_attachment_bytes(conn, tid, "report.txt", data, content_type="text/plain", uploaded_by="agent")
        kb.complete_task(conn, tid, summary="attached report.txt to the card")
        return kb.get_task(conn, tid), kb.list_attachments(conn, tid)
    finally:
        conn.close()


def _deliver(adapter, task, payload):
    asyncio.run(_runner()._deliver_kanban_artifacts(
        adapter=adapter, chat_id="chat-1", metadata={}, event_payload=payload, task=task,
    ))


def test_attached_file_is_uploaded_on_completion():
    task, attachments = _completed_card_with_attachment()
    adapter = FileAdapter()

    _deliver(adapter, task, {"summary": "attached report.txt to the card"})

    assert [path for _, path in adapter.documents] == [attachments[0].stored_path]


def test_attached_file_staged_as_artifact_too_is_uploaded_once(tmp_path):
    task, _ = _completed_card_with_attachment()
    staged = tmp_path / "report.txt"
    staged.write_text("the report\n")
    adapter = FileAdapter()

    _deliver(adapter, task, {"artifacts": [str(staged)]})

    assert [path for _, path in adapter.documents] == [str(staged)]


def test_card_without_attachments_uploads_nothing():
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="no files", assignee="worker")
        kb.complete_task(conn, tid, summary="nothing to hand over")
        task = kb.get_task(conn, tid)
    finally:
        conn.close()
    adapter = FileAdapter()

    _deliver(adapter, task, {"summary": "nothing to hand over"})

    assert adapter.documents == []


def test_unreadable_attachments_do_not_block_payload_artifacts(tmp_path, monkeypatch):
    staged = tmp_path / "out.txt"
    staged.write_text("x")
    runner = _runner()
    monkeypatch.setattr(runner, "_kanban_attachment_paths", lambda board, task_id: (_ for _ in ()).throw(OSError("db gone")))
    adapter = FileAdapter()

    asyncio.run(runner._deliver_kanban_artifacts(
        adapter=adapter, chat_id="chat-1", metadata={}, event_payload={"artifacts": [str(staged)]},
        task=SimpleNamespace(id="t_missing", result=None),
    ))

    assert [path for _, path in adapter.documents] == [str(staged)]
