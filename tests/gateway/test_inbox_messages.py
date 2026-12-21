"""The Inbox's message rows (cron/inbox_messages.py through gateway/session_inbox.py): a message a profile
posted into an ongoing chat is listed only to a client that asks for ``message`` items, names the chat's
LIVE tip and the message's row there (none once it is gone), and is marked read by its record."""
from types import SimpleNamespace

import pytest

# Import-time update recovery stats the checkout's git dir; collection runs before the home I/O guard.
import gateway.session_managed_worker
from gateway.session_contract import SessionActor


def _connection(owner):
    actor = SessionActor('desktop-user', owner.profile_id, frozenset({'session:read', 'session:control'}), 't1')
    return SimpleNamespace(authority=owner, actor=actor, transport=SimpleNamespace(desktop_local=True))


def _bot_chat(owner, text):
    """Main Hermes's chat with one message Hermes posted, indexed as the Bot Chat door does."""
    from cron.inbox_messages import record_message
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    store = owner.persistence
    store.sessions.create(NewSession(session_id=SessionId('bot-chat'), source='local'))
    store.sessions.set_title('bot-chat', 'Bot Chat')
    store.messages.append('bot-chat', NewMessage.from_live({'role': 'user', 'content': 'hi'}))
    row_id = store.messages.append('bot-chat', NewMessage.from_live({'role': 'assistant', 'content': text}))
    record_message(store.scope.profile_dir, chat_title='Bot Chat', session_id='bot-chat', anchor_text=text,
                   headline='Dana needs your signature by 5pm', source='From Gmail')
    return int(row_id)


@pytest.mark.asyncio
async def test_an_older_client_sees_only_runs_and_a_new_one_gets_the_message_at_its_row(owner):
    from gateway.session_inbox import list_items, mark_read
    row_id = _bot_chat(owner, 'Hey, Dana sent the contract over and needs your signature by 5pm.')
    connection = _connection(owner)

    assert (await list_items(connection, None, {}))['items'] == []  # what an older Desktop asks for
    listed = await list_items(connection, None, {'kinds': ['run', 'message']})
    [item] = listed['items']
    assert listed['unread_count'] == 1
    assert (item['kind'], item['session_id'], item['message_id'], item['headline'], item['source'], item['unread']) == (
        'message', 'bot-chat', row_id, 'Dana needs your signature by 5pm', 'From Gmail', True)

    read = await mark_read(connection, None, {'session_id': 'bot-chat', 'kind': 'message', 'record_id': item['record_id']})
    assert read == {'session_id': 'bot-chat', 'unread': False, 'record_id': item['record_id']}
    assert (await list_items(connection, None, {'kinds': ['message']}))['unread_count'] == 0


@pytest.mark.asyncio
async def test_after_compression_the_row_opens_the_live_tip_and_says_when_the_message_is_gone(owner):
    """The record names the chat it was posted in, so a compressed chat is opened at its continuation; a message
    compression folded away has no row there (Desktop opens the chat at the bottom and says so)."""
    from gateway.session_inbox import list_items
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId
    _bot_chat(owner, 'Hey, Dana needs you.')
    listed = await list_items(_connection(owner), None, {'kinds': ['message']})
    assert listed['items'][0]['message_id'] is not None  # anchored to its uid and turn time now

    owner.persistence.lineage.publish_compression_child(
        'bot-chat', CompressionChild(session_id=SessionId('bot-chat-2'), source='local'),
        [NewMessage.from_live({'role': 'user', 'content': '[summary of earlier turns]'})], require_compression_lease=False)
    [item] = (await list_items(_connection(owner), None, {'kinds': ['message']}))['items']
    assert (item['session_id'], item['message_id']) == ('bot-chat-2', None)


@pytest.mark.asyncio
async def test_a_renamed_chat_keeps_its_items_when_a_new_bot_chat_takes_the_title(owner):
    """The record's saved session wins over its title: once the user renames the chat (and compression
    continues it) and a new Bot Chat takes the title, the old item still opens its own chat's live tip at
    its row, never the replacement. Only a record with no saved session is found by title."""
    from cron.inbox_messages import record_message
    from gateway.session_inbox import list_items
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession, SessionId
    store = owner.persistence
    _bot_chat(owner, 'Hey, Dana needs you.')
    await list_items(_connection(owner), None, {'kinds': ['message']})  # anchored to its uid and turn time
    store.lineage.publish_compression_child(
        'bot-chat', CompressionChild(session_id=SessionId('bot-chat-2'), source='local'),
        [NewMessage.from_live({'role': 'user', 'content': '[summary of earlier turns]'})], require_compression_lease=False)
    kept = int(store.messages.append('bot-chat-2', NewMessage.from_live({'role': 'assistant', 'content': 'Kept.'})))
    record_message(store.scope.profile_dir, chat_title='Bot Chat', session_id='bot-chat', anchor_text='Kept.',
                   headline='kept after compression', source='From Gmail')
    store.sessions.set_title(store.sessions.get_by_title('Bot Chat').session_id, 'Planning notes')  # the user's rename
    store.sessions.create(NewSession(session_id=SessionId('replacement'), source='local'))
    store.sessions.set_title('replacement', 'Bot Chat')
    fresh = int(store.messages.append('replacement', NewMessage.from_live({'role': 'assistant', 'content': 'Fresh.'})))
    record_message(store.scope.profile_dir, chat_title='Bot Chat', session_id='', anchor_text='Fresh.',
                   headline='no saved session', source='From Gmail')

    items = (await list_items(_connection(owner), None, {'kinds': ['message']}))['items']
    found = {item['headline']: (item['session_id'], item['message_id']) for item in items}
    assert found == {'Dana needs your signature by 5pm': ('bot-chat-2', None),
                     'kept after compression': ('bot-chat-2', kept),
                     'no saved session': ('replacement', fresh)}


@pytest.mark.asyncio
async def test_kinds_is_checked(owner):
    from gateway.session_inbox import list_items
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal):
        await list_items(_connection(owner), None, {'kinds': ['email']})


@pytest.mark.asyncio
async def test_a_full_window_of_runs_and_messages_never_hides_a_counted_unread(owner, monkeypatch):
    """Runs and messages are each read up to LIST_MAX, so together they can pass *limit*: the page keeps
    every counted unread item (an old unread message below many newer read runs included), the badge
    equals the unread items listed, and the read items left out are counted, not silently dropped."""
    import time as clock

    from cron import inbox_messages
    from cron.inbox_messages import mark_read as mark_record
    from cron.inbox_messages import record_message
    from gateway import session_inbox
    from gateway.session_inbox import list_items

    store = owner.persistence
    _bot_chat(owner, 'the oldest: still unread')
    now = clock.time()
    monkeypatch.setattr(inbox_messages.time, 'time', lambda: now)
    for n in range(4):  # four newer messages, read
        now += 10
        record_id = record_message(store.scope.profile_dir, chat_title='Bot Chat', session_id='bot-chat',
                                   anchor_text=f'newer {n}', headline=f'newer {n}', source='From Gmail')
        mark_record(store.scope.profile_dir, record_id, True)
    monkeypatch.setattr(session_inbox, 'LIST_MAX', 5)

    listed = await list_items(_connection(owner), None, {'kinds': ['run', 'message'], 'limit': 2})

    headlines = [item['headline'] for item in listed['items']]
    assert headlines == ['newer 3', 'newer 2', 'Dana needs your signature by 5pm']
    assert listed['unread_count'] == sum(item['unread'] for item in listed['items']) == 1
    assert listed['older_read'] == 2
