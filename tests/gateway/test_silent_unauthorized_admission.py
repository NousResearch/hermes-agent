"""The second authorization gate (native admission) is as silent as the first for an unauthorized sender.

``gateway.run_inbound`` already drops an unauthorized group sender without a reply. The native admission
re-checks the sender (``_validate_native``) and refuses with ``permission_denied`` / ``user_not_authorized``;
that refusal used to escape ``admit_message`` and reach the adapter's generic turn-error reply, which posted
"Something went wrong" into the whole group. Only that one refusal is silent; the WARNING stays in the log,
every other refusal and every real error keeps its reply.
"""
import asyncio
import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from gateway.session_ingress import admit_message, dispatch_shared_busy
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import close_stores_under

ALLOWED = '15551234567'
STRANGER = '15557654321@s.whatsapp.net'
GROUP = '120363001234567890@g.us'
OTHER_GROUP = '120363009999999999@g.us'
MEMBER = '6281234567890@s.whatsapp.net'

_AUTH_ENV = ('WHATSAPP_ALLOWED_USERS', 'WHATSAPP_GROUP_ALLOWED_USERS', 'WHATSAPP_GROUP_ALLOWED_CHATS',
             'WHATSAPP_ALLOW_ALL_USERS', 'GATEWAY_ALLOWED_USERS', 'GATEWAY_ALLOW_ALL_USERS')


@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch):
    for name in _AUTH_ENV:
        monkeypatch.delenv(name, raising=False)


async def _authority(tmp_path, monkeypatch):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv('WHATSAPP_ALLOWED_USERS', ALLOWED)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={'session_path': str(tmp_path / 'wa')}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='silent')
    runner._wire_adapter_handlers(adapter)
    return authority, adapter


def _stranger_event(adapter, chat_type):
    chat_id = GROUP if chat_type == 'group' else STRANGER
    source = adapter.build_source(chat_id=chat_id, user_id=STRANGER, chat_type=chat_type)
    return MessageEvent(text='hi', source=source, message_id='m1')


def _refused_warning(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING
            and 'permission_denied' in r.getMessage() and 'user_not_authorized' in r.getMessage()]


@pytest.mark.asyncio
@pytest.mark.parametrize('chat_type', ['group', 'dm'])
async def test_unauthorized_sender_is_refused_silently_and_logged(tmp_path, monkeypatch, caplog, chat_type):
    authority, adapter = await _authority(tmp_path, monkeypatch)
    try:
        with caplog.at_level(logging.WARNING):
            reply = await admit_message(authority, _stranger_event(adapter, chat_type))
        assert reply is None, reply  # nothing for the adapter to send into the chat
        assert _refused_warning(caplog), [r.getMessage() for r in caplog.records]
        # Refused before commit: nothing is queued for a retry or a drain to run.
        assert not any(authority.persistence.admissions.list(session_id=live, pending_only=False)
                       for live in authority.sessions)
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_authorized_sender_is_still_admitted(tmp_path, monkeypatch):
    authority, adapter = await _authority(tmp_path, monkeypatch)
    try:
        source = adapter.build_source(chat_id=f'{ALLOWED}@s.whatsapp.net', user_id=ALLOWED, chat_type='dm')
        authority.admit_native = AsyncMock(return_value=SimpleNamespace(status='terminal'))
        assert await admit_message(authority, MessageEvent(text='hi', source=source, message_id='m2')) is None
        authority.admit_native.assert_awaited_once()
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('refusal', [
    AuthorityRefusal('permission_denied'),
    AuthorityRefusal('permission_denied', field='other_clause'),
    AuthorityRefusal('not_found', field='user_not_authorized'),
    AuthorityRefusal('session_busy', field='turn'),
], ids=['no-field', 'other-field', 'other-reason', 'unrelated'])
async def test_other_refusals_still_escape(refusal):
    authority = SimpleNamespace(admit_native=AsyncMock(side_effect=refusal), runner=SimpleNamespace(_draining=False))
    event = MessageEvent(text='hi', source=SessionSource(platform=Platform.WHATSAPP, chat_id='c'))
    with pytest.raises(AuthorityRefusal) as raised:
        await admit_message(authority, event)
    assert raised.value is refusal


@pytest.mark.asyncio
async def test_other_refusals_keep_their_notice():
    authority = SimpleNamespace(
        admit_native=AsyncMock(side_effect=AuthorityRefusal('invalid_params', field='media_urls')),
        runner=SimpleNamespace(_draining=False))
    event = MessageEvent(text='hi', source=SessionSource(platform=Platform.WHATSAPP, chat_id='c'))
    reply = await admit_message(authority, event)
    assert 'invalid_params' in reply and 'media_urls' in reply


@pytest.mark.asyncio
async def test_real_error_still_gets_the_generic_reply():
    from gateway.platforms.base import BasePlatformAdapter
    boom = RuntimeError('database exploded')
    authority = SimpleNamespace(admit_native=AsyncMock(side_effect=boom), runner=SimpleNamespace(_draining=False))
    event = MessageEvent(text='hi', source=SessionSource(platform=Platform.WHATSAPP, chat_id='c1'))
    with pytest.raises(RuntimeError) as raised:
        await admit_message(authority, event)
    assert raised.value is boom
    sent = []

    class _Adapter:
        name = 'fake'

        def _media_delivery_scope(self, _source):
            return contextlib.nullcontext()

        def warning_text(self, detailed, _fallback, **_kw):
            return detailed

        async def send(self, chat_id, content, metadata=None):
            sent.append(content)

    # What base.py does with the escaped error: the generic notice.
    await BasePlatformAdapter._notify_turn_error(_Adapter(), SimpleNamespace(
        source=SimpleNamespace(platform=Platform.WHATSAPP, chat_id='c1', thread_id=None),
        raw_message=None, internal=False, metadata=None), raised.value)
    assert sent == [t('gateway.errors.generic_failed')]


@pytest.mark.asyncio
async def test_busy_path_does_not_hang_on_a_silent_refusal(tmp_path, monkeypatch):
    """A busy follow-up from a refused sender: the receive loop gets control back (no future is left
    unresolved) and nothing is delivered."""
    import gateway.session_ingress as ingress
    authority, adapter = await _authority(tmp_path, monkeypatch)
    try:
        delivery = AsyncMock()
        monkeypatch.setattr(ingress, 'deliver_response', delivery)
        busy_adapter = SimpleNamespace(_background_tasks=set(), _release_turn_marker=AsyncMock(),
                                       _message_handler=lambda event: admit_message(authority, event))
        event = _stranger_event(adapter, 'group')
        await asyncio.wait_for(dispatch_shared_busy(busy_adapter, event, 'route'), 5)
        await asyncio.wait_for(asyncio.gather(*busy_adapter._background_tasks), 5)
        # The observer's own send path is told there is nothing to say: no generic error, no reply text.
        assert all(call.args[-1] is None for call in delivery.await_args_list)
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_busy_commit_future_is_not_left_pending_by_a_silent_refusal(tmp_path, monkeypatch):
    authority, adapter = await _authority(tmp_path, monkeypatch)
    try:
        loop = asyncio.get_running_loop()
        accepted, committed = loop.create_future(), loop.create_future()
        import gateway.session_ingress as ingress
        tokens = (ingress.busy_acceptance.set(accepted), ingress.busy_commit.set(committed))
        try:
            reply = await asyncio.wait_for(admit_message(authority, _stranger_event(adapter, 'group')), 5)
        finally:
            ingress.busy_acceptance.reset(tokens[0])
            ingress.busy_commit.reset(tokens[1])
        assert reply is None
        # Same contract as the existing silent ``stale_generation`` return: the caller (dispatch_shared_busy)
        # watches the handler task, which ended, instead of waiting on these futures.
        assert not accepted.done() and not committed.done()
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


# --- the two-gate mismatch this refusal exposed (documented, not changed here) -------------------------

def _gate_runner(**extra):
    """A real runner wired to a WhatsApp adapter that owns a group allowlist (no env allowlist)."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    extra = {'group_policy': 'allowlist', 'group_allow_from': [GROUP], 'dm_policy': 'disabled',
             'require_mention': True, **extra}
    adapter = object.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter.config = PlatformConfig(enabled=True, extra=extra)
    adapter._message_handler = AsyncMock()
    adapter._dm_policy = 'disabled'
    adapter._allow_from = set()
    adapter._group_policy = 'allowlist'
    adapter._group_allow_from = WhatsAppAdapter._coerce_allow_list([GROUP])
    adapter._session_store = None
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.WHATSAPP: adapter.config})
    runner.adapters = {Platform.WHATSAPP: adapter}
    runner._profile_adapters = {}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    runner.pairing_stores = {}
    return runner


def _verdicts(runner, chat_id, chat_type, user_id):
    source = SessionSource(platform=Platform.WHATSAPP, chat_id=chat_id, chat_type=chat_type, user_id=user_id)
    return (runner._is_user_authorized_for_source(source),
            runner._is_user_authorized_for_source(source, allow_adapter_delegation=False))


def test_group_allowlist_alone_passes_intake_but_not_admission():
    """WhatsApp ``group_policy: allowlist`` + ``group_allow_from`` is an own-policy gate: the first gate
    (adapter delegation on) honours it, the native admission (delegation off) does not, so the group's
    sender reaches the second gate and is refused there."""
    runner = _gate_runner()
    assert _verdicts(runner, GROUP, 'group', MEMBER) == (True, False)


def test_group_allowed_chats_makes_both_gates_agree_for_that_group_only():
    runner = _gate_runner(group_allowed_chats=[GROUP])
    assert _verdicts(runner, GROUP, 'group', MEMBER) == (True, True)
    # Another group is refused at intake already; the DM policy is disabled: the DM stays refused at admission.
    assert _verdicts(runner, OTHER_GROUP, 'group', MEMBER)[1] is False
    assert _verdicts(runner, MEMBER, 'dm', MEMBER)[1] is False
