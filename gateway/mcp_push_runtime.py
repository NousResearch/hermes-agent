"""Profile-owned MCP Events wakeups on the gateway's durable local FIFO."""

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import uuid4

from gateway.mcp_event_push import PushSubscription, run_push_subscription
from tools.mcp.event_stream import StreamInterrupted, StreamStopped
from utils import atomic_json_write

logger = logging.getLogger(__name__)
_PRODUCER = 'mcp-push'
_MAX_SUBSCRIPTIONS = 8


@dataclass(frozen=True)
class PushConsent:
    session_id: str
    instructions: str
    subscription: PushSubscription


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _local_subscription(consent) -> PushConsent:
    name, args, instructions = (consent[key] for key in ('name', 'arguments', 'instructions'))
    if not isinstance(name, str) or not name.strip() or len(name.encode()) > 256:
        raise ValueError('Push needs an explicit event name')
    if not isinstance(instructions, str) or not instructions.strip() or len(instructions) > 2000:
        raise ValueError('Push needs local instructions of at most 2000 characters')
    if not isinstance(args, dict):
        raise ValueError('Push needs explicit JSON object arguments')
    # Reject YAML-only values and non-string keys at any depth instead of coercing them.
    try:
        if json.loads(json.dumps(args, allow_nan=False)) != args:
            raise ValueError('Push arguments must round-trip as JSON')
    except (TypeError, RecursionError) as exc:
        raise ValueError('Push arguments must be JSON') from exc
    return PushConsent(consent['session_id'], instructions, PushSubscription(name, args))


def _approved(server, config):
    from tools.mcp.models import mcp_server_enabled

    consent = config.get('event_push')
    if not isinstance(consent, dict) or consent.get('enabled') is not True:
        return None
    if (set(consent) != {'enabled', 'name', 'arguments', 'session_id', 'instructions'} or not mcp_server_enabled(config)
            or config.get('auth') != 'oauth' or config.get('command') or config.get('transport') == 'sse'
            or not re.fullmatch(r'[a-z0-9](?:[a-z0-9_-]{0,46}[a-z0-9])?', server)
            or not isinstance(consent['session_id'], str)
            or not re.fullmatch(r'[\w.-]{1,128}', consent['session_id'], re.ASCII)):
        raise ValueError('Push needs a named OAuth HTTP connector and explicit local subscription consent')
    url = config.get('url')
    if not isinstance(url, str) or not url:
        raise ValueError('Push needs a configured OAuth URL')
    endpoint = urlsplit(url)
    if (endpoint.username is not None or endpoint.password is not None or endpoint.fragment or not endpoint.hostname
            or config.get('ssl_verify') is False
            or endpoint.scheme != 'https' and not (endpoint.scheme == 'http' and endpoint.hostname in ('127.0.0.1', '::1'))):
        raise ValueError('Push needs HTTPS (plain HTTP only on literal loopback)')
    return _local_subscription(consent)


def start_profile_push(authority):
    """Start once after the profile's runtime and local sessions are available."""
    if authority.runner._draining or getattr(authority, 'retiring', False):
        return
    if getattr(authority, 'mcp_push_task', None) is None:
        authority.mcp_push_task = asyncio.create_task(_serve_profile(authority), name='gateway-mcp-push')


def _read_cursor(path):
    try:
        state = json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning('Cannot read MCP push checkpoint; reconciling from current state')
        return None
    cursor = state.get('cursor') if isinstance(state, dict) else None
    return cursor if isinstance(cursor, str) else None


async def stop_profile_push(authority):
    task = getattr(authority, 'mcp_push_task', None)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        authority.mcp_push_task = None


async def _serve_profile(authority):
    from gateway.session_authorities import async_owner_scope
    from tools.mcp.transport import _load_mcp_config

    async with async_owner_scope(authority):
        # A packaged connector can advertise tools, but cannot consent to waking a local session.
        servers = await asyncio.to_thread(_load_mcp_config, include_portable=False)
        count = 0
        async with asyncio.TaskGroup() as group:
            for name, config in servers.items():
                try:
                    consent = _approved(name, config)
                except ValueError:
                    logger.warning('Ignoring invalid MCP push consent on connector %s', name)
                    continue
                if consent is None:
                    continue
                if count == _MAX_SUBSCRIPTIONS:
                    logger.warning('Profile MCP push subscription limit reached')
                    break
                count += 1
                group.create_task(_serve_subscription(authority, name, config, consent))


async def _serve_subscription(authority, server, config, consent):
    from gateway.session_automation import admit_route_wake
    from gateway.session_local_recovery import restore_local_session
    from persistence.core.errors import AuthorityRefusal
    from tools.mcp.push_catalog import discover_push_headers
    from tools.mcp.push_connection import push_session, renew_sessions, run_on_mcp_owner

    sid = consent.session_id
    subscription = consent.subscription
    owner = asyncio.get_running_loop()

    # Validate the local destination before sending any subscription traffic. A missing session
    # is a configuration problem, never permission to create a new conversation or use another.
    try:
        restore_local_session(authority, sid)
    except (AuthorityRefusal, ValueError):
        logger.warning('MCP push connector %s has no restorable approved local session', server)
        return

    async def wake(identity):
        if authority.runner._draining or getattr(authority, 'retiring', False):
            return False
        live = authority.sessions.get(sid)
        if live is None:
            return False
        try:
            return await admit_route_wake(authority.runner, authority.runner._adapter_for_source(live.source),
                                          live.source, consent.instructions, _PRODUCER, request_id=identity)
        except AuthorityRefusal:
            return False  # no receipt: reconnect, don't acknowledge

    active_credential = None

    async def pump(client, version, session_id, credential, headers):
        # A checkpoint and durable admission key share the same owner-approved scope.
        # A changed bearer, endpoint, filter or local policy cannot inherit old state.
        key = _digest([server, config['url'], credential.scope(), subscription.name,
                       subscription.arguments, sid, consent.instructions])
        path = authority.persistence.scope.profile_dir / 'mcp-push' / f'{key}.json'
        cursor = await asyncio.to_thread(_read_cursor, path)

        async def dispatch(kind, occurrence_id):
            identity = _digest([key, kind, occurrence_id])
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(wake(identity), owner))

        async def admit(occurrence):
            return await dispatch('occurrence', occurrence['eventId'])

        async def reconcile():
            if not await dispatch('reconcile', uuid4().hex):
                raise StreamInterrupted('Gateway could not queue MCP push reconciliation')

        async def checkpoint(value):
            atomic_json_write(path, {'cursor': value}, mode=0o600)

        await run_push_subscription(client, config['url'], subscription,
                                    protocol_version=version, session_id=session_id, cursor=cursor,
                                    param_headers=headers, admit=admit, checkpoint=checkpoint,
                                    reconcile=reconcile, reconcile_on_start=cursor is None,
                                    check_scope=credential.check)

    async def consume():
        nonlocal active_credential
        terminal = None
        async with push_session(server, config) as (client, session, version, session_id, credential):
            try:
                current = credential.scope()
                if active_credential is not None and current != active_credential:
                    raise StreamStopped('MCP push OAuth credential changed; verify the account and restart the gateway')
                active_credential = current
                async with asyncio.timeout(client.timeout.read):
                    headers = await discover_push_headers(session, subscription.name, subscription.arguments)
                logger.info('MCP push connector %s negotiated outbound Events push', server)
                await pump(client, version, session_id, credential, headers)
            except StreamStopped as exc:
                terminal = exc
        if terminal is not None:
            raise terminal  # outside SDK task groups: preserve terminal vs. session expiry

    try:
        await run_on_mcp_owner(lambda: renew_sessions(consume))
    except Exception as exc:  # health: allow BLE001 -- isolate connector faults; do not log URL/token/body
        if isinstance(exc, StreamStopped):
            logger.warning('MCP push connector %s stopped: %s', server, exc)
        else:
            logger.warning('MCP push connector %s stopped during setup or admission (%s)', server, type(exc).__name__)
