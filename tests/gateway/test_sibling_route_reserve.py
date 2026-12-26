"""A host-scoped connection's sibling route follows the profile's current authority."""
import asyncio
import sys
from pathlib import Path

import pytest
import pytest_asyncio

from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.gateway.test_ticket_profile_scope import _Transport
from persistence_assembly import close_stores_under


def _link(link, target):
    """*link* as a folder link to *target*; a junction on Windows, which needs no privilege."""
    if sys.platform == 'win32':
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.asyncio
async def test_sibling_route_rebinds_after_the_profile_is_unserved_and_served_again(tmp_path, monkeypatch):
    """The Desktop's shared socket routed ``profile=beta`` once; beta is then removed and hot-served
    again (a new authority). The cached sibling connection must not keep routing to the retired
    authority, which refuses every admission for the rest of the socket's life."""
    from gateway.run_runtime import initialize_gateway_runtime, serve_profile_runtime, unserve_profile_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    beta_home = homes[2][1]
    retired, connection, runner = [], None, None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        store = runner.session_ticket_store
        ticket = store.mint(profile_id=str(root.resolve()), subject='uid:desk', purpose='interactive', scope='host')
        grant = store.redeem(ticket, profile_id=None, purpose='interactive')
        launch = authority_for_profile_id(runner, grant['profile_id'])
        identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                    'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                    'native_bootstrap': True, 'profile_scope': 'host'}
        with owner_scope(launch):
            connection = AuthorityConnection(launch, _Transport(), identity, operator=True)

        async def create():
            with owner_scope(launch):
                return await connection.dispatch({'id': 1, 'method': 'session.create', 'params': {
                    'profile': 'beta', 'request_id': f'c{len(retired)}', 'source': 'cli', 'cwd': str(tmp_path), 'model': 'm',
                    'toolsets': []}})
        assert 'result' in await create()
        old = runner.session_authorities.for_home(beta_home)
        assert await unserve_profile_runtime(runner, beta_home) is True
        runner._profile_adapters.pop('beta', None)  # as GatewayRunner._unserve_profile does
        retired.append(old)
        new = await serve_profile_runtime(runner, 'beta', beta_home)
        assert new is not old
        reply = await create()
        assert 'result' in reply, f'the socket still routes beta to its retired authority: {reply}'
        assert reply['result']['session_id'] in new.sessions
    finally:
        if connection is not None:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in [*retired, *(getattr(runner, 'session_authorities', None) or [])]:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


@pytest.mark.asyncio
@pytest.mark.parametrize('scope, linked', [('host', False), ('host', True), ('profile', False)],
                         ids=['host', 'host-linked-folder', 'profile'])
async def test_a_socket_opened_on_the_profile_itself_follows_it_to_its_new_owner(tmp_path, monkeypatch, scope, linked):
    """The Desktop's window was opened on beta, so its own socket is attached to beta's owner. Beta
    leaves this gateway and comes back: the socket reaches the new owner, whether or not the frame
    names the profile, and the other profiles on it are served all along. A ticket for one profile
    is a grant from the owner that ended, and stays refused. ``profiles/beta`` may be a link to a
    folder of another name."""
    from gateway.run_runtime import initialize_gateway_runtime, serve_profile_runtime, unserve_profile_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    if linked:
        _link(homes[2][1], homes[2][1].rename(tmp_path / 'beta-data'))
    process_ownership.reserve([home for _, home in homes])
    other, beta_home = homes[1][0], homes[2][1]
    retired, connection, runner, sent = [], None, None, []
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        first = runner.session_authorities.for_home(beta_home)
        identity = {'user_id': 'uid:desk', 'provider': 'local', 'profile_id': first.profile_id,
                    'instance_id': first.instance_id, 'native_bootstrap': True, 'profile_scope': scope}
        with owner_scope(first):
            connection = AuthorityConnection(first, _Transport(), identity, operator=True)

        async def ask(method, **params):
            sent.append(method)
            with owner_scope(first):
                return await connection.dispatch({'id': len(sent), 'method': method, 'params': params})

        async def create(**params):
            return await ask('session.create', request_id=f'c{len(sent)}', source='cli', cwd=str(tmp_path), model='m',
                             toolsets=[], **params)
        chat = (await create())['result']['session_id']
        for _ in range(2):  # it may leave and come back more than once in a window's life
            old = runner.session_authorities.for_home(beta_home)
            assert await unserve_profile_runtime(runner, beta_home) is True
            runner._profile_adapters.pop('beta', None)
            retired.append(old)
            for params in ({}, {'profile': 'beta'}):
                assert (await create(**params))['error']['data'] == {'reason': 'runtime_retired'}
            if scope == 'host':
                assert 'result' in await create(profile=other)
            new = await serve_profile_runtime(runner, 'beta', beta_home)
            for params in ({}, {'profile': 'beta'}):
                reply = await create(**params)
                if scope == 'profile':
                    assert reply['error']['data'] == {'reason': 'runtime_retired'}
                    continue
                assert reply['result']['session_id'] in new.sessions
                resumed = await ask('session.resume', session_id=chat, **params)
                assert 'result' in resumed, resumed
    finally:
        if connection is not None:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in [*retired, *(getattr(runner, 'session_authorities', None) or [])]:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


class _Window:
    """A Desktop window's shared socket on a real gateway that serves ``default``, ``alpha`` and ``beta``."""

    def __init__(self, runner, beta_home, opened_on):
        from gateway.session_authorities import owner_scope
        from gateway.session_controls import AuthorityConnection
        self.runner, self.beta_home, self.retired, self.frames, self.count = runner, beta_home, [], [], 0
        self.first = runner.session_authorities.for_home(beta_home) if opened_on == 'beta' else runner.session_authorities.launch
        self.profile = {} if opened_on == 'beta' else {'profile': 'beta'}
        identity = {'user_id': 'uid:desk', 'provider': 'local', 'profile_id': self.first.profile_id,
                    'instance_id': self.first.instance_id, 'native_bootstrap': True, 'profile_scope': 'host'}
        self.transport = _Transport()
        self.transport.write = lambda frame: self.frames.append(frame) or True
        with owner_scope(self.first):
            self.connection = AuthorityConnection(self.first, self.transport, identity, operator=True)

    @property
    def beta(self):
        return self.runner.session_authorities.for_home(self.beta_home)

    async def ask(self, method, **params):
        from gateway.session_authorities import owner_scope
        self.count += 1
        with owner_scope(self.first):
            return await self.connection.dispatch(
                {'id': self.count, 'method': method, 'params': {**self.profile, **params}})

    async def create(self):
        reply = await self.ask('session.create', request_id=f'c{self.count}', source='cli', cwd=str(self.beta_home),
                               model='m', toolsets=[])
        return reply['result']['session_id']

    async def send(self, chat, text):
        return await self.ask('prompt.submit', session_id=chat, text=text, submission_id=f's{self.count}')

    async def answered(self, text):
        for _ in range(200):
            if any(text in str(frame) for frame in self.frames):
                return True
            await asyncio.sleep(0.05)
        return False

    async def leave(self):
        from gateway.run_runtime import unserve_profile_runtime
        self.retired.append(self.beta)
        assert await unserve_profile_runtime(self.runner, self.beta_home) is True
        self.runner._profile_adapters.pop('beta', None)

    async def hand_over(self):
        from gateway.run_runtime import serve_profile_runtime
        await self.leave()
        return await serve_profile_runtime(self.runner, 'beta', self.beta_home)


@pytest_asyncio.fixture
async def window(tmp_path, monkeypatch):
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import owner_scope
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    runner, opened = _runner(root, homes), []

    async def answer(event):
        return f'answer to {event.text}'
    runner._handle_message = answer
    try:
        await initialize_gateway_runtime(runner)

        def open_on(profile):
            opened.append(_Window(runner, homes[2][1], profile))
            return opened[-1]
        yield open_on
    finally:
        for each in opened:
            with owner_scope(each.first):
                await each.connection.close()
        for authority in [*(old for each in opened for old in each.retired), *(getattr(runner, 'session_authorities', None) or [])]:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


OPENED_ON = pytest.mark.parametrize('opened_on', ['beta', 'default'])


@pytest.mark.asyncio
@OPENED_ON
async def test_an_open_chat_goes_on_at_the_new_owner(window, opened_on):
    """The Desktop resumes a chat once for each socket, and this socket stayed open: its next message
    names the chat as before, is admitted, and the answer reaches the window. More than once."""
    desk = window(opened_on)
    chat = await desk.create()
    for n in range(3):
        reply = await desk.send(chat, f'question {n}')
        assert 'result' in reply, reply
        assert await desk.answered(f'answer to question {n}')
        new = await desk.hand_over()
        assert new.sessions.get(chat) is None or not new.sessions[chat].subscribers


@pytest.mark.asyncio
async def test_requests_at_once_attach_an_open_chat_once(window):
    desk = window('beta')
    chat = await desk.create()
    new = await desk.hand_over()
    replies = await asyncio.gather(*(desk.send(chat, f'question {n}') for n in range(4)))
    assert all('result' in reply for reply in replies), replies
    assert len(new.sessions[chat].subscribers) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('asked_first', [False, True], ids=['at-once', 'after-a-message'])
async def test_a_chat_is_left_at_the_new_owner_with_the_id_the_window_has(window, asked_first):
    """The window got its subscription id from the first owner and never saw another."""
    desk = window('beta')
    chat = await desk.create()
    held = (await desk.ask('session.resume', session_id=chat))['result']['subscription_id']
    new = await desk.hand_over()
    if asked_first:
        assert 'result' in await desk.send(chat, 'question')
        assert await desk.answered('answer to question')
    reply = await desk.ask('session.detach', session_id=chat, subscription_id=held)
    assert reply['result'] == {'session_id': chat, 'subscription_id': held, 'detached': True}
    assert not new.sessions[chat].subscribers
    refused = await desk.send(chat, 'question')
    assert refused['error']['data']['reason'] == 'permission_denied'


@pytest.mark.asyncio
async def test_a_chat_the_window_left_is_not_attached_again(window):
    desk = window('beta')
    chat = await desk.create()
    held = (await desk.ask('session.resume', session_id=chat))['result']['subscription_id']
    assert (await desk.ask('session.detach', session_id=chat, subscription_id=held))['result']['detached'] is True
    await desk.hand_over()
    refused = await desk.send(chat, 'question')
    assert refused['error']['data']['reason'] == 'permission_denied'


@pytest.mark.asyncio
async def test_a_refused_attachment_is_the_answer(window, monkeypatch):
    """The new owner decides as for any client that opens the chat; its reason reaches the window."""
    from persistence.core.errors import AuthorityRefusal
    desk = window('beta')
    chat = await desk.create()
    new = await desk.hand_over()

    async def refuse(*_args, **_kwargs):
        raise AuthorityRefusal('not_found')
    with monkeypatch.context() as patched:
        patched.setattr(new, 'attach', refuse)
        assert (await desk.send(chat, 'question'))['error']['data']['reason'] == 'not_found'
    assert 'result' in await desk.send(chat, 'question')


@pytest.mark.asyncio
async def test_a_frame_without_a_profile_waits_for_the_start_like_one_that_names_it(window):
    desk = window('beta')
    registry = desk.runner.session_authorities
    unnamed, named = {'params': {}}, {'params': {'profile': 'beta'}}
    assert desk.connection.awaits_profile_start(unnamed) is None
    await desk.leave()
    assert desk.connection.awaits_profile_start(unnamed) is None, 'nothing is starting'
    registry.add(desk.beta_home, None, name='beta')
    try:
        key, started = desk.connection.awaits_profile_start(named)
        assert desk.connection.awaits_profile_start(unnamed) == (key, started)
        assert desk.connection.awaits_profile_start(unnamed, {key: ()}) == (key, None)
        assert window('default').connection.awaits_profile_start(unnamed) is None, 'its own owner is there'
    finally:
        registry.remove(desk.beta_home)


@pytest.mark.asyncio
@OPENED_ON
async def test_a_socket_has_one_connection_for_each_profile(window, opened_on):
    """A handler at the new owner that needs another profile takes the socket's own connection to it,
    so closing the window leaves nothing behind."""
    desk = window(opened_on)
    await desk.create()
    launch = desk.runner.session_authorities.launch
    for _ in range(2):
        await desk.hand_over()
        followed = desk.connection.serving_connection(desk.profile)
        assert followed.authority is desk.beta
        assert followed.serving_connection({'profile': 'default'}) is desk.connection.serving_connection({'profile': 'default'})
    await desk.connection.close()
    assert desk.transport not in [*launch.events.values(), *desk.beta.events.values()]


@pytest.mark.asyncio
@pytest.mark.parametrize('how', ['closed', 'replaced'])
async def test_a_window_leaves_the_chats_of_a_retired_owner(window, how):
    """Another window can keep that owner in memory; this one must not stay on its chat."""
    desk = window('beta' if how == 'closed' else 'default')
    chat = await desk.create()
    await desk.ask('session.resume', session_id=chat)
    live = desk.beta.sessions[chat]
    await desk.leave()
    assert live.subscribers and live.event_stream.fanout.contains(desk.transport)
    if how == 'closed':
        await desk.connection.close()
    else:
        from gateway.run_runtime import serve_profile_runtime
        await serve_profile_runtime(desk.runner, 'beta', desk.beta_home)
        assert 'result' in await desk.send(chat, 'question')
        assert await desk.answered('answer to question')
    assert not live.subscribers and not live.event_stream.fanout.contains(desk.transport)
