"""A reply typed into a scheduled job's chat forks into an ordinary chat (#141348 follow-up).

A fire owns its chat: only its frozen ``{cron_job, extra_prompt, request_id}`` runs there. A person
answering the brief is not that fire, so their turn runs in a new ordinary chat seeded with the
transcript they were reading. The job's own retry and any producer's wake still get the refusal.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

# Import-time update recovery stats the checkout's git dir; collection runs before the home I/O guard.
import gateway.session_managed_worker
from gateway.session_authority import SessionAuthority, admission_row
from gateway.session_contract import SessionActor, SessionRef, Submission
from gateway.session_cron_fork import _REPLY_CLIENTS, reply_payload
from gateway.owner_identity import principal_subject
from gateway.session_inbox import INTERNAL_PROVIDER
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session

_CARD = {'layer': 'gateway', 'code': 'cron_session_read_only', 'retryable': False}
_BRIEF = [('user', 'summarize the inbox'), ('assistant', 'Inbox summary: nothing urgent.')]
_JOB_CHAT = 'cron-session'
# What the Desktop's ``prompt.submit`` carries for an ordinary typed reply, plus the owner's ``client`` stamp.
_DESKTOP_TURN = {'surface': 'desktop', 'clarify_batch': True, 'client': {'name': 'hermes-desktop', 'kind': 'desktop'}}
_DESKTOP_TICKET = {'user_id': 'desktop-user', 'native_bootstrap': True}
_PERSON = principal_subject(_DESKTOP_TICKET)


def _desktop(owner, *, desktop_local=True, identity=_DESKTOP_TICKET):
    """The connection a reply is typed on, as ``prompt.submit`` sees it, with the job's chat open: the
    local Desktop's native ticket by default."""
    from gateway.session_controls import AuthorityConnection
    transport = SimpleNamespace(desktop_local=desktop_local, auth_identity=identity, write=lambda frame: True,
                                close=lambda: None)
    connection = AuthorityConnection(owner, transport, identity, operator=True)
    connection.subscriptions[_JOB_CHAT] = 'viewing'  # session.resume of the job's chat
    return connection


@pytest.fixture
def job_chat(authority_cwd_in_tmp, owner, monkeypatch, tmp_path):
    """A finished job's chat holding ``_BRIEF``, on an owner that can mint ordinary chats."""
    from cron import scheduler
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_local import LocalSessionAdapter

    (tmp_path / 'config.yaml').write_text(json.dumps({'model': {
        'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1', 'default': 'fixture-model'}}))
    workdir = tmp_path / 'job-folder'
    workdir.mkdir()
    seed_session(owner.persistence, _JOB_CHAT, 'local', cwd=str(workdir))
    seed_messages(owner.persistence, _JOB_CHAT, *({'role': role, 'content': content} for role, content in _BRIEF))
    source = SessionSource(platform=Platform.LOCAL, chat_id=_JOB_CHAT, user_id=CRON_PRINCIPAL_ID, profile='default')
    adapter = LocalSessionAdapter(owner)
    adapter.register_source(source)
    owner.runner.adapters = {Platform.LOCAL: adapter}
    owner.runner._adapter_for_source = lambda _source: owner.runner.adapters[_source.platform]
    owner.runner._cached_agent_for = lambda _route: None  # a job chat's refused reply runs no agent (a Stop finds none)
    owner.sessions[_JOB_CHAT] = LiveSession(source, owner.runner.session_store._generate_session_key(source))
    adapter.policies[_JOB_CHAT] = SimpleNamespace(
        source='cron', platform='cron', request_json=json.dumps(
            {'cron_job': {'id': 'job-1', 'workdir': str(workdir)}, 'extra_prompt': '', 'request_id': 'cron:job-1:fire-1'}))
    monkeypatch.setattr(scheduler, 'run_job', lambda *a, **k: pytest.fail('a typed turn must not run the job'))
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    return SimpleNamespace(owner=owner, adapter=adapter, workdir=workdir)


async def _reply(chat, text, *, connection=None, recorded=True, **fields):
    """Send *text* the way a client does (the connection's ``prompt.submit`` record, then the real submit
    path), run the claim and settle it: ``(message.complete payload, the fork's id or None)``."""
    from gateway.session_cron_fork import note_reply_client

    owner, ref = chat.owner, SessionRef(chat.owner.profile_id, _JOB_CHAT)
    connection = connection or _desktop(owner)
    submission = Submission(f'typed:{text}', ref, {'text': text, **fields}, 'queue')
    if recorded:
        note_reply_client(connection, ref, submission.request_id)
    await owner.submit(connection.actor, submission)
    return await _settle(chat)


async def _settle(chat):
    """Claim the job chat's next admission, execute and settle it as the owner's worker does."""
    from gateway.session_results import finish_result, prepare_result
    from gateway.session_settlement_recovery import completion_payload

    owner, ref = chat.owner, SessionRef(chat.owner.profile_id, _JOB_CHAT)
    row = admission_row(owner.persistence.admissions.claim(epoch=owner.epoch, session_id=_JOB_CHAT))
    response, outcome = await SessionAuthority._execute_claimed(owner, ref, owner.sessions[_JOB_CHAT], row)
    captured = owner.pending_results.get(row['admission_id'], {})
    settled, _stored = prepare_result(row, response, outcome, captured)
    complete = completion_payload(row, {'outcome': settled}, response, captured)
    finish_result(owner.persistence, epoch=owner.epoch, row=row, response=response, outcome=outcome, result=captured)
    return complete, complete.get('continued_session_id')


def _transcript(chat, session_id):
    return [(message['role'], message['content']) for message in transcript_rows(chat.owner.persistence, session_id)]


def _admitted(chat, session_id):
    return [(entry.principal_id, entry.payload)
            for entry in chat.owner.persistence.admissions.list(session_id=session_id, pending_only=False)]


@pytest.mark.asyncio
async def test_a_desktop_reply_continues_in_a_new_chat(job_chat):
    quoted = {'author': 'assistant', 'excerpt': 'nothing urgent', 'row_id': 2}
    complete, forked = await _reply(job_chat, 'approve item 2', **_DESKTOP_TURN, reply_to=quoted, title_preview='approve')

    assert complete['status'] == 'complete' and 'error_surface' not in complete
    # An ordinary chat this person owns, in the job's folder, holding what they were reading ...
    row = session_row(job_chat.owner.persistence, forked)
    assert (row['source'], row['cwd']) == ('gui', str(job_chat.workdir))
    assert job_chat.owner.sessions[forked].source.user_id == _PERSON
    assert job_chat.adapter.policies[forked].source == 'gui'
    # The local Desktop typed it, so the fork's turns are work for the local Desktop, as its own chats are.
    assert json.loads(job_chat.adapter.policies[forked].config_json)['desktop_local'] is True
    assert _transcript(job_chat, forked) == _BRIEF
    # ... where their message is admitted with everything their client said about it.
    assert _admitted(job_chat, forked) == [(_PERSON, {
        'text': 'approve item 2', 'surface_v1': {'surface': 'desktop', 'client': _DESKTOP_TURN['client']},
        'display_v1': {'title_preview': 'approve', 'reply_to': quoted}, 'cli_turn_v1': {'clarify_batch': True}})]
    # The job's chat keeps the pointer to it.
    assert _transcript(job_chat, _JOB_CHAT) == [*_BRIEF, ('user', complete['text'])]


@pytest.mark.asyncio
async def test_a_later_reply_carries_the_brief_and_nothing_about_earlier_replies(job_chat):
    """The pointer and the read-only card are about the job's chat: left in, the model would read
    "your message is running there" as part of the brief."""
    seed_messages(job_chat.owner.persistence, _JOB_CHAT, {
        'role': 'assistant', 'content': 'This chat belongs to a scheduled job', 'display_kind': 'failed_turn',
        'display_metadata': {'error': 'x', 'error_surface': _CARD}})
    _complete, first = await _reply(job_chat, 'first', **_DESKTOP_TURN)
    _complete, second = await _reply(job_chat, 'second', **_DESKTOP_TURN)

    assert first != second
    assert _transcript(job_chat, first) == _transcript(job_chat, second) == _BRIEF


@pytest.mark.asyncio
async def test_a_turn_no_person_is_waiting_on_keeps_the_card(job_chat):
    """A Hermes-launched ``chat -q`` would lose the mark that limits it if it ran as a person's turn."""
    before = set(job_chat.owner.sessions)
    complete, forked = await _reply(job_chat, 'push it', finite=True, hermes_launched=True)

    assert forked is None and complete['error_surface'] == _CARD
    assert set(job_chat.owner.sessions) == before


@pytest.mark.asyncio
async def test_an_inbox_run_keeps_its_own_continuation_policy(job_chat):
    """``session_inbox`` continues one in place, so a reply that still reaches the job is refused."""
    job_chat.owner.persistence.sessions.patch_model_config_at_tip(_JOB_CHAT, {'cron_inbox': {'job': 'job-1'}})
    complete, forked = await _reply(job_chat, 'approve', **_DESKTOP_TURN)

    assert forked is None and complete['error_surface'] == _CARD


@pytest.mark.asyncio
async def test_a_chat_that_cannot_be_minted_still_gets_the_card(job_chat, monkeypatch):
    from persistence.core.errors import AuthorityRefusal

    def refuse(*_args, **_kwargs):
        raise AuthorityRefusal('runtime_draining')

    monkeypatch.setattr('gateway.session_local.stage_local_session', refuse)
    complete, forked = await _reply(job_chat, 'approve', **_DESKTOP_TURN)

    assert forked is None and complete['error_surface'] == _CARD


@pytest.mark.asyncio
async def test_a_message_already_running_in_the_fork_is_never_reported_failed(job_chat, monkeypatch):
    """The pointer is history only: once the message is admitted, losing it cannot fail the turn."""
    def broken(*_args, **_kwargs):
        raise RuntimeError('store is closing')

    monkeypatch.setattr('gateway.session_cron_fork._note_pointer', broken)
    complete, forked = await _reply(job_chat, 'approve', **_DESKTOP_TURN)

    assert complete['status'] == 'complete'
    assert [principal for principal, _payload in _admitted(job_chat, forked)] == [_PERSON]


@pytest.mark.asyncio
async def test_the_copied_brief_keeps_each_rows_display_kind(job_chat):
    """Hidden scaffolding, a background notice and a failed fire's card stay what they were: copied as
    plain rows, the card would read as something the assistant said and the hidden row would show."""
    failed = {'error': 'provider down', 'error_surface': {'layer': 'provider', 'code': 'provider_error'}}
    seed_messages(job_chat.owner.persistence, _JOB_CHAT,
                  {'role': 'user', 'content': 'scaffold', 'display_kind': 'hidden'},
                  {'role': 'user', 'content': 'a background job finished', 'display_kind': 'internal_notification'},
                  {'role': 'assistant', 'content': 'The run failed.', 'display_kind': 'failed_turn',
                   'display_metadata': failed})
    _complete, forked = await _reply(job_chat, 'why did it fail?', **_DESKTOP_TURN)

    copied = transcript_rows(job_chat.owner.persistence, forked)
    assert [(row['content'], row.get('display_kind')) for row in copied] == [
        *((content, None) for _role, content in _BRIEF), ('scaffold', 'hidden'),
        ('a background job finished', 'internal_notification'), ('The run failed.', 'failed_turn')]
    assert copied[-1]['display_metadata']['error_surface'] == failed['error_surface']


@pytest.mark.asyncio
@pytest.mark.parametrize('identity', [
    _DESKTOP_TICKET,  # the CLI or TUI on this machine: a native ticket without ``desktop_local``
    {'user_id': 'desktop-user', 'provider': INTERNAL_PROVIDER},  # the dashboard's embedded TUI
], ids=['native-terminal', 'embedded-tui'])
async def test_a_client_that_cannot_follow_the_reply_keeps_the_card(job_chat, identity):
    """The CLI and TUI cannot switch to the new chat, so the message would run where nobody watches
    (approval prompts included). They keep the refusal, as they do on an Inbox run."""
    before = set(job_chat.owner.sessions)
    connection = _desktop(job_chat.owner, desktop_local=False, identity=identity)
    complete, forked = await _reply(job_chat, 'run it', connection=connection, surface='tui')

    assert forked is None and complete['error_surface'] == _CARD
    assert set(job_chat.owner.sessions) == before


@pytest.mark.asyncio
async def test_a_stop_while_the_brief_is_copied_runs_nothing(job_chat, monkeypatch):
    """Stop pressed while the new chat is still being seeded: the reply is admitted nowhere, and the
    job chat's turn ends stopped rather than pointing at a chat where the message runs anyway."""
    import threading

    import gateway.session_cron_fork as cron_fork
    from gateway.session_cron_fork import note_reply_client

    copying, release, seed = threading.Event(), threading.Event(), cron_fork.seed_transcript

    def held_seed(*args):
        copying.set()
        release.wait(30)
        seed(*args)

    monkeypatch.setattr(cron_fork, 'seed_transcript', held_seed)
    owner, ref = job_chat.owner, SessionRef(job_chat.owner.profile_id, _JOB_CHAT)
    connection, before = _desktop(owner), set(owner.sessions)
    submission = Submission('typed:stop', ref, {'text': 'approve', **_DESKTOP_TURN}, 'queue')
    note_reply_client(connection, ref, submission.request_id)
    await owner.submit(connection.actor, submission)
    settling = asyncio.ensure_future(_settle(job_chat))
    assert await asyncio.to_thread(copying.wait, 30)
    await owner.interrupt(connection.actor, ref, owner._handle(ref).execution_generation)
    release.set()
    complete, forked = await asyncio.wait_for(settling, 30)

    assert forked is None and complete['status'] == 'interrupted'
    (new_chat,) = set(owner.sessions) - before  # holds the copy only
    assert _admitted(job_chat, new_chat) == []


@pytest.mark.asyncio
async def test_a_stop_while_the_new_chat_opens_runs_nothing(job_chat, monkeypatch):
    """The open on the typing connection is the last wait before admission: a Stop accepted there
    still keeps the reply from running."""
    import gateway.session_cron_fork as cron_fork
    from gateway.session_cron_fork import note_reply_client

    owner, ref = job_chat.owner, SessionRef(job_chat.owner.profile_id, _JOB_CHAT)
    connection, before, open_for = _desktop(owner), set(owner.sessions), cron_fork._open_for

    async def stopped_while_opening(client, forked):
        await owner.interrupt(connection.actor, ref, owner._handle(ref).execution_generation)
        return await open_for(client, forked)

    monkeypatch.setattr(cron_fork, '_open_for', stopped_while_opening)
    submission = Submission('typed:stop-open', ref, {'text': 'approve', **_DESKTOP_TURN}, 'queue')
    note_reply_client(connection, ref, submission.request_id)
    await owner.submit(connection.actor, submission)
    complete, forked = await _settle(job_chat)

    assert forked is None and complete['status'] == 'interrupted'
    (new_chat,) = set(owner.sessions) - before
    assert _admitted(job_chat, new_chat) == []
    # Its window will never show it: unwatched, so the owner may close it as abandoned.
    assert new_chat not in connection.subscriptions and not owner.sessions[new_chat].subscribers


@pytest.mark.asyncio
async def test_a_stop_while_the_reply_is_admitted_is_carried_to_the_new_chat(job_chat, monkeypatch):
    """A Stop that lands while the reply is being admitted in the new chat: withdrawn there, and the
    job chat's turn ends stopped, not complete with a pointer at a chat where it runs anyway."""
    from gateway.session_cron_fork import note_reply_client

    owner, ref = job_chat.owner, SessionRef(job_chat.owner.profile_id, _JOB_CHAT)
    connection, before, submit = _desktop(owner), set(owner.sessions), owner.submit
    submission = Submission('typed:stop-admit', ref, {'text': 'approve', **_DESKTOP_TURN}, 'queue')
    note_reply_client(connection, ref, submission.request_id)
    await owner.submit(connection.actor, submission)

    async def stopped_while_admitting(actor, request, **kwargs):
        receipt = await submit(actor, request, **kwargs)
        if request.ref.session_id != _JOB_CHAT:
            await owner.interrupt(connection.actor, ref, owner._handle(ref).execution_generation)
        return receipt

    monkeypatch.setattr(owner, 'submit', stopped_while_admitting)
    complete, forked = await _settle(job_chat)

    assert forked is None and complete['status'] == 'interrupted'
    (new_chat,) = set(owner.sessions) - before
    (reply,) = owner.persistence.admissions.list(session_id=new_chat, pending_only=False)
    assert (reply.status, reply.outcome) == ('terminal', 'cancelled')
    assert new_chat not in connection.subscriptions and not owner.sessions[new_chat].subscribers


@pytest.mark.asyncio
@pytest.mark.parametrize('closes', ['before the claim', 'during the open'])
async def test_a_window_closed_before_the_reply_runs_leaves_no_viewer(job_chat, monkeypatch, closes):
    """The window that typed closed: the reply still continues in the new chat, which no dead
    connection holds open (a dropped socket's teardown never saw this attachment)."""
    owner, ref = job_chat.owner, SessionRef(job_chat.owner.profile_id, _JOB_CHAT)
    connection = _desktop(owner)
    await connection.submit(ref, {'text': 'approve', 'input_id': f'typed-{closes}'})
    if closes == 'before the claim':
        await connection.close()
    else:
        resume = connection.resume

        async def closed_while_opening(*args):
            opened = await resume(*args)
            await connection.close()
            return opened

        monkeypatch.setattr(connection, 'resume', closed_while_opening)
    complete, forked = await _settle(job_chat)

    assert complete['status'] == 'complete' and forked is not None
    assert [payload['text'] for _principal, payload in _admitted(job_chat, forked)] == ['approve']
    assert not owner.sessions[forked].subscribers


@pytest.mark.asyncio
async def test_a_job_whose_folder_is_gone_keeps_the_card(job_chat):
    """Never another folder: a reply such as "apply those changes" would edit whatever project the
    profile's default points at. The named folder is kept, so creating the chat refuses it."""
    job_chat.workdir.rmdir()
    before = set(job_chat.owner.sessions)
    complete, forked = await _reply(job_chat, 'apply those changes', **_DESKTOP_TURN)

    assert forked is None and complete['error_surface'] == _CARD
    assert set(job_chat.owner.sessions) == before


@pytest.mark.asyncio
async def test_a_reply_no_client_was_recorded_for_keeps_the_card(job_chat):
    """A restart (or a successor owner) forgets which client typed a queued reply: the card, never a
    chat minted for a client nobody verified."""
    complete, forked = await _reply(job_chat, 'approve', recorded=False, **_DESKTOP_TURN)

    assert forked is None and complete['error_surface'] == _CARD


@pytest.mark.asyncio
async def test_the_desktops_own_prompt_submit_records_its_reply(job_chat, monkeypatch):
    """Through the connection's real ``prompt.submit``: the Desktop's reply forks as this connection's,
    and the new chat is open on it before its first turn runs (a question it asks finds the window)."""
    owner, ref = job_chat.owner, SessionRef(job_chat.owner.profile_id, _JOB_CHAT)
    connection, open_at_submit, submit = _desktop(owner), {}, owner.submit

    async def submitted(actor, submission, **kwargs):
        open_at_submit[submission.ref.session_id] = submission.ref.session_id in connection.subscriptions
        return await submit(actor, submission, **kwargs)

    monkeypatch.setattr(owner, 'submit', submitted)
    await connection.submit(ref, {'text': 'approve', 'input_id': 'typed-1'})
    complete, forked = await _settle(job_chat)

    assert not _REPLY_CLIENTS.get(owner) and complete['status'] == 'complete'
    assert owner.sessions[forked].source.user_id == connection.actor.subject
    assert json.loads(job_chat.adapter.policies[forked].config_json)['desktop_local'] is True
    assert open_at_submit[forked] is True


def test_an_ordinary_chat_records_no_reply_client(owner):
    from gateway.session_cron_fork import note_reply_client
    note_reply_client(_desktop(owner), SessionRef(owner.profile_id, 'not-a-job'), 'typed-1')
    assert not _REPLY_CLIENTS.get(owner)


@pytest.mark.parametrize('row', [
    {'principal_id': CRON_PRINCIPAL_ID},  # the job's own retry
    {'request_id': 'hosted:task-1'},
    {'payload': {'text': '  '}},
    {'payload': {'text': 'x', 'unattended': True}},
    {'payload': {'text': 'x', 'local_automation_v1': {}}},
    {'payload': {'text': 'x', 'attachments_v1': {}}},
    {'payload': {'text': 'x', 'an_envelope_added_later_v1': {}}},
    {'payload': {'text': 'x', 'display_v1': {'kind': 'hidden'}}},
    {'payload': {'text': 'x', 'cli_turn_v1': {'goal_resume': 'goal-1'}}},
    {'payload': {'text': 'x', 'cli_turn_v1': {'turn_author': {'id': 'bot:ops', 'is_bot': True}}}},
], ids=lambda row: json.dumps(row))
def test_only_a_persons_plain_prompt_forks(row):
    assert reply_payload({'principal_id': _PERSON, 'request_id': 'typed-1', 'payload': {'text': 'x'}, **row}) is None
