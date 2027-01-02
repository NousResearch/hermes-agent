"""A chat member who holds ``kanban`` but is no admin works on the board in text: nothing they write
through ``/kanban`` makes the gateway attach a file of the machine running Hermes. Admins, platforms
without an admin list and board workers keep their attachments."""

import asyncio
import json
import re

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.session import build_session_key
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from tests.gateway.test_slash_access_dispatch import _make_event, _make_runner, _make_source

GATED = {"allow_admin_from": ["111"], "user_allowed_commands": ["kanban"]}
MEMBER, ADMIN = "999", "111"


class _Adapter(BasePlatformAdapter):
    """A push transport that records what it is asked to send."""

    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.DISCORD)
        self.texts, self.files = [], []

    async def connect(self, **kwargs):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {"name": "fixture", "type": "dm"}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.texts.append(content)
        return SendResult(success=True, message_id="text")

    async def send_document(self, chat_id, file_path, **kwargs):
        self.files.append(file_path)
        return SendResult(success=True, message_id="file")


class _Chat:
    """One gated chat over the real dispatch, reply and notifier paths."""

    def __init__(self, monkeypatch, extra):
        self.monkeypatch = monkeypatch
        self.runner = _make_runner(platform_extra=extra)
        self.adapter = _Adapter()
        self.adapter._message_handler = self.runner._handle_message
        self.runner.adapters = {Platform.DISCORD: self.adapter}
        self.runner._kanban_dispatcher_lock_handle = object()
        self.runner._active_profile_name = lambda: "default"

    async def say(self, text, user_id):
        """Send ``text`` as ``user_id``; returns the reply the chat sees."""
        event = _make_event(text, _make_source(user_id=user_id))
        await self.adapter._process_message_background(event, build_session_key(event.source))
        return self.adapter.texts[-1]

    async def new_card(self, user_id, args="card"):
        return re.search(r"Created (t_[0-9a-f]+)", await self.say(f"/kanban create {args}", user_id)).group(1)

    async def tick(self):
        """One notifier pass; returns the texts it sent."""
        already, real_sleep = len(self.adapter.texts), asyncio.sleep

        async def no_wait(delay, *args):
            if delay != 5:
                self.runner._running = False
            await real_sleep(0)

        self.runner._running = True
        with self.monkeypatch.context() as patch:
            patch.setattr(asyncio, "sleep", no_wait)
            await self.runner._kanban_notifier_watcher(interval=1)
        return self.adapter.texts[already:]


@pytest.fixture
def host_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    kb.init_db()
    path = tmp_path / "host" / "report.txt"
    path.parent.mkdir()
    path.write_text("HOST-FILE", encoding="utf-8")
    return path


HANDOFFS = [
    "complete {card} --metadata '{meta}'",
    "complete {card} --result done --meta '{meta}'",
    "complete {card} --summary 'See {path}'",
    "complete {card} --result 'See {path}'",
    "request-review {card} --summary ready --metadata '{meta}'",
    "request-review {card} --summary 'See {path}'",
]


@pytest.mark.parametrize("extra, user_id, attaches", [(GATED, MEMBER, False), (GATED, ADMIN, True), ({}, MEMBER, True)])
@pytest.mark.parametrize("handoff", HANDOFFS)
@pytest.mark.asyncio
async def test_a_member_handoff_is_announced_without_files(host_file, monkeypatch, handoff, extra, user_id, attaches):
    chat = _Chat(monkeypatch, extra)
    card = await chat.new_card(user_id)
    if "--metadata" in handoff and handoff.startswith("complete"):
        handoff += " --summary done"
    text = handoff.replace("{card}", card).replace("{path}", str(host_file)).replace(
        "{meta}", json.dumps({"artifacts": [str(host_file)]}))
    await chat.say(f"/kanban {text}", user_id)
    chat.adapter.files.clear()  # the reply itself is covered below

    announced = await chat.tick()

    assert any(card in sent for sent in announced)
    assert chat.adapter.files == ([str(host_file)] if attaches else [])


@pytest.mark.parametrize("editor, attaches", [(MEMBER, False), (ADMIN, True)])
@pytest.mark.asyncio
async def test_a_member_edit_adds_no_file_to_a_pending_notice(host_file, monkeypatch, editor, attaches):
    """The notice reads the card's result when it is sent, so an edit made before that counts."""
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(ADMIN)
    with kbc.connect_closing() as conn:
        assert kb.complete_task(conn, card, result="done")  # as a worker does
    await chat.say(f"/kanban edit {card} --result 'See {host_file}'", editor)
    chat.adapter.files.clear()

    assert any(card in sent for sent in await chat.tick())
    assert chat.adapter.files == ([str(host_file)] if attaches else [])


@pytest.mark.asyncio
async def test_an_admin_edit_after_a_member_completion_keeps_its_file(host_file, monkeypatch):
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(MEMBER)
    await chat.say(f"/kanban complete {card} --result typed", MEMBER)
    await chat.say(f"/kanban edit {card} --result 'See {host_file}'", ADMIN)
    chat.adapter.files.clear()

    await chat.tick()

    assert chat.adapter.files == [str(host_file)]


@pytest.mark.asyncio
async def test_a_title_edit_does_not_release_a_member_result(host_file, monkeypatch):
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(ADMIN)
    with kbc.connect_closing() as conn:
        assert kb.complete_task(conn, card, result="done")
    await chat.say(f"/kanban edit {card} --result 'See {host_file}'", MEMBER)
    await chat.say(f"/kanban edit {card} --title renamed", ADMIN)
    chat.adapter.files.clear()

    assert await chat.tick()
    assert chat.adapter.files == []


@pytest.mark.parametrize("member_first", [True, False])
@pytest.mark.asyncio
async def test_a_worker_result_keeps_its_files(host_file, monkeypatch, member_first):
    """Only the text a member wrote is held back: a later worker result, or a title edit by the
    member, leaves the worker's file attached."""
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(MEMBER)
    if member_first:
        await chat.say(f"/kanban complete {card} --result typed", MEMBER)
        with kbc.connect_closing() as conn, kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (card,))
    with kbc.connect_closing() as conn:
        assert kb.complete_task(conn, card, result=f"See {host_file}")
    await chat.say(f"/kanban edit {card} --title renamed", MEMBER)

    await chat.tick()

    assert set(chat.adapter.files) == {str(host_file)}  # once per pending notice, as for any result


@pytest.mark.parametrize("body", [
    "See {path}",
    "MEDIA:{path}",
    "`MEDIA:{path}`",
    "```\\n``` MEDIA:{path}",
    "``[[as_document]]` {path} y",  # the directive is cut before bare paths are looked for
    "MED\u0131A:{path}",  # a dotless i matches the tag regex, which ignores case
])
@pytest.mark.parametrize("extra, user_id, attaches", [(GATED, MEMBER, False), (GATED, ADMIN, True), ({}, MEMBER, True)])
@pytest.mark.asyncio
async def test_a_reply_to_a_member_shows_a_path_as_text(host_file, monkeypatch, body, extra, user_id, attaches):
    chat = _Chat(monkeypatch, extra)
    card = await chat.new_card(user_id)
    with kbc.connect_closing() as conn:
        kb.edit_task(conn, card, body=body.replace("\\n", "\n").format(path=host_file))
    chat.adapter.files.clear()

    reply = await chat.say(f"/kanban show {card}", user_id)

    assert card in reply
    assert chat.adapter.files == ([str(host_file)] if attaches else [])
    assert (str(host_file) in reply) is (not attaches)


@pytest.mark.asyncio
async def test_a_handoff_cannot_register_a_host_file_as_an_attachment(host_file, monkeypatch):
    """``_staged_artifacts`` is the board's own bookkeeping. Read from ``--metadata`` it listed any
    file as an attachment, and removing that attachment deleted the file."""
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(MEMBER)
    meta = json.dumps({"_staged_artifacts": [str(host_file)], "tests": 3})

    await chat.say(f"/kanban complete {card} --summary done --metadata '{meta}'", MEMBER)
    await chat.say("/kanban attach-rm 1", MEMBER)

    assert host_file.read_text(encoding="utf-8") == "HOST-FILE"
    with kbc.connect_closing() as conn:
        assert kb.list_attachments(conn, card) == []
        assert kb.latest_run(conn, card).metadata == {"tests": 3}


@pytest.mark.asyncio
async def test_only_the_copies_a_handoff_made_become_attachments(host_file, monkeypatch):
    """Next to a workspace file that is copied, a path that merely starts with the attachments dir was
    registered as well, and removing that attachment deleted the file it leads to."""
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(MEMBER)
    with kbc.connect_closing() as conn:
        workspace = kbw.resolve_workspace(kb.get_task(conn, card))
        kbw.set_workspace_path(conn, card, workspace)
    (workspace / "out.txt").write_text("made here", encoding="utf-8")
    folder = kb.task_attachments_dir(card).resolve()
    outside = folder.joinpath(*[".."] * (len(folder.parts) - 1), *host_file.resolve().parts[1:])
    meta = json.dumps({"artifacts": [str(workspace / "out.txt"), str(outside)]})

    await chat.say(f"/kanban complete {card} --summary done --metadata '{meta}'", MEMBER)

    with kbc.connect_closing() as conn:
        attached = [a.stored_path for a in kb.list_attachments(conn, card)]
    assert attached == [str(folder / "out.txt")]
    for number in (1, 2):
        await chat.say(f"/kanban attach-rm {number}", MEMBER)
    assert host_file.read_text(encoding="utf-8") == "HOST-FILE"


@pytest.mark.asyncio
async def test_a_result_is_judged_by_the_writer_of_the_text_that_was_read(host_file, monkeypatch):
    """An admin's correction that lands while the notifier reads the card does not vouch for the
    member's text it already holds."""
    chat = _Chat(monkeypatch, GATED)
    card = await chat.new_card(MEMBER)
    await chat.say(f"/kanban complete {card} --result 'See {host_file}'", MEMBER)
    chat.adapter.files.clear()
    get_task, corrected = kb.get_task, []

    def corrected_right_after(conn, task_id):
        task = get_task(conn, task_id)
        if not corrected:
            corrected.append(task.result)
            with kbc.connect_closing() as other:
                assert kb.edit_task(other, card, result="corrected")
        return task

    with monkeypatch.context() as patch:
        patch.setattr(kb, "get_task", corrected_right_after)
        assert await chat.tick()

    assert str(host_file) in corrected[0]
    assert chat.adapter.files == []
