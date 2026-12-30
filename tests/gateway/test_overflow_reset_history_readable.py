"""A local chat that Hermes itself moved to an empty session, because it no longer fitted its model, still shows
its earlier messages; the model starts from the empty session. A chat its user reset, and a messaging chat's
``/new``, stay cleared (#174173)."""
import pytest
import pytest_asyncio

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from gateway.session_mutations import mutate_session
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence_assembly import close_stores_under
from tests.fixtures.storage_seed import seed_messages


def _texts(messages):
    return [message.content for message in messages]


@pytest_asyncio.fixture
async def runner(monkeypatch):
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    runner.fixture_authority = authority
    yield runner
    close_stores_under(authority.persistence.scope.profile_dir)


def _chat(runner, tmp_path):
    authority = runner.fixture_authority
    user = SessionActor("uid:1000", "default", frozenset({"session:create", "session:read", "session:submit", "session:control"}), "native")
    ref = create_local_session(authority, user, {
        "request_id": "chat", "source": "gui", "cwd": str(tmp_path), "model": "fixture", "toolsets": []})
    return user, ref, authority.sessions[ref.session_id]


def _ran_out_of_room(runner, owner, session_id):
    """Settle a turn of the chat that ran in *session_id* and could not be compressed to fit its model."""
    authority = runner.fixture_authority
    admissions = authority.persistence.admissions
    admissions.admit(epoch=authority.epoch, principal_id="uid:1000", session_id=owner,
                     request_id=f"overflow-{session_id}", payload={"text": "is it done?"})
    turn = admissions.claim(epoch=authority.epoch, session_id=owner)
    admissions.settle(epoch=authority.epoch, admission_id=turn.admission_id, generation=turn.generation, outcome="failed",
                      result={"result": {"session_id": session_id, "failed": True, "compression_exhausted": True}})


@pytest.mark.asyncio
async def test_a_chat_emptied_by_an_overflow_shows_its_earlier_messages_but_the_model_does_not_get_them(runner, tmp_path):
    _user, ref, live = _chat(runner, tmp_path)
    store = runner.fixture_authority.persistence
    seed_messages(store, ref.session_id, {"role": "user", "content": "the thesis"}, {"role": "assistant", "content": "chapter one"})
    entry = runner.session_store.lookup_by_session_key(live.route)
    # Twice: a chat that overflowed again was moved again.
    for prompt in ("continue", "and now?"):
        _ran_out_of_room(runner, ref.session_id, entry.session_id)
        entry = await runner._hmwa_rotate_exhausted_session(entry, live.route, live.source)
        seed_messages(store, entry.session_id, {"role": "user", "content": prompt})

    shown = ["the thesis", "chapter one", "continue", "and now?"]
    opened = store.messages.read_resume_with_prefix(entry.session_id)
    assert _texts(opened.display) == shown
    assert _texts(opened.model) == ["and now?"]
    pages, cursor = [], None
    while True:
        page = store.messages.read_transcript_page(entry.session_id, TranscriptRead(
            view=TranscriptView.DISPLAY, latest=True, limit=1, before_cursor=cursor, include_lineage=True))
        pages = [*_texts(page.rows), *pages]
        if (cursor := page.next_cursor) is None:
            break
    assert pages == shown


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["local", "messaging"])
async def test_a_chat_its_user_reset_stays_cleared(runner, tmp_path, surface):
    store = runner.fixture_authority.persistence
    if surface == "local":
        user, ref, _live = _chat(runner, tmp_path)
        seed_messages(store, ref.session_id, {"role": "user", "content": "the thesis"})
        _ran_out_of_room(runner, ref.session_id, ref.session_id)  # the chat stayed; its user then cleared it
        row = store.sessions.get(ref.session_id)
        reset = await mutate_session(runner.fixture_authority, user, ref, {
            "session_id": ref.session_id, "request_id": "reset", "expected_revision": row.runtime_revision,
            "expected_generation": row.runtime_generation, "operation": "reset", "payload": {}})
        fresh = reset["target_session_id"]
    else:
        source = SessionSource(Platform.TELEGRAM, "42", user_id="7", chat_type="dm")
        entry = runner.session_store.get_or_create_session(source)
        seed_messages(store, entry.session_id, {"role": "user", "content": "the thesis"})
        fresh = runner.session_store.reset_session(entry.session_key).session_id
    seed_messages(store, fresh, {"role": "user", "content": "something else"})
    assert _texts(store.messages.read_resume_conversations(fresh).display) == ["something else"]
