"""A user rewind (/undo, /retry) removes tool results, so a repeat skill reference view must serve text again."""
import json
import threading
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.skills_tool import _skill_view_with_bump
from tools.skills_tool_dedup import reset_skill_view_dedup

NAME, REF = "demo-ref", "references/guide.md"
TURNS = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
         {"role": "user", "content": "read guide"}, {"role": "assistant", "content": "read"}]


def _view(task):
    return json.loads(_skill_view_with_bump({"name": NAME, "file_path": REF}, task_id=task))


@pytest.fixture
def skill(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    d = tmp_path / "skills" / NAME / "references"
    d.mkdir(parents=True)
    (d.parent / "SKILL.md").write_text(f"---\nname: {NAME}\ndescription: Demo.\n---\n# Demo\n", encoding="utf-8")
    (d / "guide.md").write_text("GUIDE TEXT\n", encoding="utf-8")
    reset_skill_view_dedup()
    yield tmp_path
    reset_skill_view_dedup()


def _viewed(task):
    assert "GUIDE TEXT" in _view(task)["content"]
    assert _view(task)["dedup"] is True


@pytest.mark.parametrize("command", ["undo", "retry"])
def test_cli(skill, command):
    from tests.hermes_cli.test_cli_init import _make_cli
    cli = _make_cli()
    cli._session_db, cli.agent = None, SimpleNamespace(session_id=cli.session_id)
    cli.conversation_history = list(TURNS)
    _viewed(cli.session_id)
    assert cli.undo_last(prefill=False) if command == "undo" else cli.retry_last()
    assert "GUIDE TEXT" in _view(cli.session_id).get("content", "")


def test_undo_preserves_patch_warning_after_external_edit(skill, monkeypatch):
    from tests.hermes_cli.test_cli_init import _make_cli
    from tests.tools.builtin.files.test_staleness import _bind_local, patch_tool, read_file_tool

    _bind_local(monkeypatch, skill)
    cli = _make_cli()
    cli._session_db, cli.agent = None, SimpleNamespace(session_id=cli.session_id)
    cli.conversation_history = list(TURNS)
    target = skill / "work.txt"
    target.write_text("one\ntwo\n")
    assert not json.loads(read_file_tool(str(target), task_id=cli.session_id)).get("error")
    target.write_text("external edit\ntwo\n")
    assert cli.undo_last(prefill=False)
    result = json.loads(patch_tool(path=str(target), old_string="two", new_string="three", task_id=cli.session_id))
    assert target.read_text() == "external edit\nthree\n"
    assert "modified since" in result.get("_warning", ""), result


@pytest.mark.parametrize("cut", ["rewind", "submit"])
@pytest.mark.parametrize("refused", [False, True], ids=["cut", "refused"])
def test_tui(skill, cut, refused):
    from persistence_assembly import open_persistence, profile_scope
    from tui_gateway.server import _rewind_active_session_history, _truncate_history_for_submit
    with open_persistence(profile_scope(home=skill)) as store:
        seed_session(store, "s", "cli")
        seed_messages(store, "s", *TURNS)
        warm = [{**m, "_row_id": row["id"]} for m, row in zip(conversation(store, "s"), transcript_rows(store, "s"))]
        session = {"agent": SimpleNamespace(_session_messages=warm, session_id="s"), "history": list(warm),
                   "history_lock": threading.Lock(), "history_version": 0, "session_key": "s"}
        _viewed("s")
        if cut == "submit":  # prompt.submit's own cut (edit / regenerate)
            err, _ = _truncate_history_for_submit("r", "s", session, {
                "truncate_before_row_id": warm[2]["_row_id"], "confirm_truncate": not refused}, None)
            assert bool(err) is refused
        elif refused:
            with pytest.raises(ValueError):
                _rewind_active_session_history(session, -1)
        else:
            _rewind_active_session_history(session, 1)
        if refused:  # nothing was removed: the stub is still right
            assert len(session["history"]) == 4 and _view("s")["dedup"] is True
        else:
            assert "GUIDE TEXT" in _view("s").get("content", "")


@pytest.mark.asyncio
async def test_messaging_retry_resets_before_redispatch(skill):
    from unittest.mock import MagicMock
    from gateway.config import GatewayConfig
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionStore

    gw = GatewayRunner.__new__(GatewayRunner)
    gw.config = GatewayConfig()
    store = gw.session_store = SessionStore(sessions_dir=skill / "sessions", config=gw.config)
    try:
        seed_session(store.persistence, "s", "test")
        for row in TURNS:
            store.append_to_transcript("s", row)
        store.get_or_create_session = MagicMock(return_value=MagicMock(session_id="s"))
        _viewed("s")
        _viewed("other")

        async def replay(event):
            assert event.text == "read guide"
            assert "GUIDE TEXT" in _view("s").get("content", "")
            assert _view("other")["dedup"] is True
            return "resent"

        gw._handle_message = replay
        event = MessageEvent(text="/retry", message_type=MessageType.TEXT, source=MagicMock())
        assert await gw._handle_retry_command(event) == "resent"
    finally:
        store.close_all_db_handles()


def test_messaging_store(skill):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    store = SessionStore(sessions_dir=skill / "sessions", config=GatewayConfig())
    try:
        seed_session(store.persistence, "s", "telegram")
        seed_messages(store.persistence, "s", *TURNS)
        _viewed("s")
        assert store.rewind_session("s")["turns_undone"] == 1
        assert "GUIDE TEXT" in _view("s").get("content", "")
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_gateway_rewind_after_compression(skill, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_local_resume_compression_child import _compressed

    compressed = await _compressed(skill, monkeypatch)
    authority, sid = compressed.warm, compressed.owner
    authority.runner._evict_cached_agent = lambda *a, **kw: None
    store = authority.persistence
    child = store.bindings.receipt(sid).current_target
    assert child != sid
    seed_messages(store, child, *TURNS[2:])
    target = next(m["id"] for m in transcript_rows(store, child) if m["content"] == "read guide")
    row = session_row(store, sid)
    owner = AuthorityConnection(authority, object(), {
        "provider": "local", "user_id": "owner", "profile_id": "fixture", "instance_id": authority.instance_id,
        "capabilities": ["session:create", "session:read", "session:submit", "session:control"]})
    _viewed(child)
    try:
        reply = await owner.dispatch({"id": 1, "method": "session.mutate", "params": {
            "session_id": sid, "request_id": "rewind", "expected_revision": row["runtime_revision"],
            "expected_generation": row["runtime_generation"], "operation": "rewind", "payload": {"target_message_id": target}}})
    finally:
        await owner.close()
    assert reply["result"]["rewound_count"] == 2
    assert "GUIDE TEXT" in _view(child).get("content", "")


@pytest.mark.asyncio
async def test_gateway_mutation(skill):
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.gateway.fixtures.storage_handles import storage_handle
    evicted = []
    with open_persistence(profile_scope(home=skill)) as db:
        seed_session(db, "s", "test")
        seed_messages(db, "s", *TURNS)
        epoch = db.runtime.begin_epoch(instance_id="owner")
        authority = SessionAuthority(SimpleNamespace(_draining=False, _evict_cached_agent=evicted.append),
                                     profile_id="owned", instance_id="owner", epoch=epoch, persistence=storage_handle(skill))
        authority.sessions["s"] = LiveSession(None, "route")
        owner = AuthorityConnection(authority, object(), {"user_id": "human"})
        _viewed("s")
        try:
            reply = await owner.dispatch({"id": 1, "method": "session.mutate", "params": {
                "session_id": "s", "request_id": "rewind", "expected_revision": 0, "expected_generation": 0,
                "operation": "rewind", "payload": {"target_message_id": transcript_rows(db, "s")[2]["id"]}}})
        finally:
            await owner.close()
    assert reply["result"]["rewound_count"] == 2 and evicted == ["route"]
    assert "GUIDE TEXT" in _view("s").get("content", "")
