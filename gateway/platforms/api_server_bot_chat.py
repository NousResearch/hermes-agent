"""Peer turns into the canonical Bot Chat under session authority.

``hermes peer dm`` (``/api/sessions/{id}/chat[/stream]``) and ``hermes peer run`` (``/v1/runs``)
aim at the profile's Bot Chat. Under session authority that chat is a LOCAL session whose only
writer is the authority FIFO — a Desktop showing it is a viewer, never a lease-holding executor —
so the API edge admits the turn through the same door as ``bot_relay.deliver``
(``gateway/session_bot.py``) and reads the reply from that admission's receipt. Binding the
session as an API conversation (``run_api_turn``) would be a second writer and is refused
(``permission_denied``) by design. Without an authority the legacy live-owner mailbox applies.
"""
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any, Optional
import uuid

try:
    from aiohttp import web
except ImportError:  # parity with api_server's guard: the module imports without aiohttp
    web = None

from gateway.platforms.api_server_store import authority_store
from gateway.session_contract import SessionActor
from persistence import AuthorityRefusal

logger = logging.getLogger(__name__)

_PENDING = ('queued', 'claimed')
# Owner of a Bot Chat the gateway mints for a peer's create-if-missing (no native client asked).
_PEER_SUBJECT = 'api-peer'
# The whole body ``hermes peer dm`` sends (``hermes_cli/subcommands/peer.py::_ensure_bot_chat``).
_PEER_CREATE_FIELDS = frozenset({'title', 'source'})

# Sentinel: a canonical Bot Chat whose composer pick must NOT pin the session — stale
# (the profile config it was picked against moved on), saved without a provider, or its
# provider unresolvable. The session-persisted-model branch skips the pin entirely for it
# (#161017).
_BOT_PICK_STALE = object()


def bot_chat_pick_provider(session_row, *, config_model_target):
    """The provider a canonical Bot Chat's live composer pick runs on, per Desktop's
    contract (``tui_gateway/agent_factory._stored_session_runtime_overrides``).

    Returns the provider saved beside the pick (``model_config.provider``) while
    ``composer_override_profile`` still matches the profile's current config; the
    ``_BOT_PICK_STALE`` sentinel when a canonical Bot Chat's pick is stale or
    provider-less (the pick must not pin the session; an unresolvable provider is
    decided by the caller's resolver, in _select_agent_runtime); and None for any other
    row — API-created sessions keep the profile-provider pairing they always had
    (#161017)."""
    if not isinstance(session_row, dict):
        return None
    raw_config = session_row.get('model_config')
    config = raw_config if isinstance(raw_config, dict) else {}
    if not (config.get('follow_profile_config')
            or str(session_row.get('title') or '').strip() == 'Bot Chat'):
        return None
    composer_profile = config.get('composer_override_profile')
    live = (isinstance(composer_profile, dict)
            and (str(composer_profile.get('model') or '').strip(),
                 str(composer_profile.get('provider') or '').strip()) == tuple(config_model_target))
    if not live:
        return _BOT_PICK_STALE
    return str(config.get('provider') or '').strip() or _BOT_PICK_STALE


def _authority(runner):
    from gateway.session_authorities import active_authority
    return active_authority(runner) if getattr(runner, 'session_authority', None) is not None else None


async def create_peer_bot_chat(adapter, body):
    """``POST /api/sessions`` titled "Bot Chat" (``hermes peer dm``'s create-if-missing) under session
    authority: the owner mints the chat through the step a first ``bot_relay.deliver`` takes
    (``session_bot._create_bot_chat``), so a headless gateway's Bot Chat is a LOCAL session its FIFO
    owns, not an API row no remote sender can ever bind (#139370). None when the ordinary handler
    answers: no authority, another title, an explicit id, or the chat exists (its title conflict).
    The owner mints on the profile's own policy, so a create carrying anything else (a model
    lock, route, options, system prompt) is refused by name before anything is written."""
    from tools.bot_mode_probe import BOT_CHAT_TITLE
    authority = _authority(adapter.gateway_runner)
    if (authority is None or str(body.get('title') or '').strip() != BOT_CHAT_TITLE
            or body.get('id') or body.get('session_id')):
        return None
    from aiohttp import web
    from gateway.platforms.api_server import _error_response, _session_row
    if unsupported := sorted(set(body) - _PEER_CREATE_FIELDS):
        return _error_response(
            f"Bot Chat creation refused: bot_chat_parameters_unsupported ({', '.join(unsupported)}); "
            "the Bot Chat is created with the profile's own model and prompt", 400,
            code='bot_chat_parameters_unsupported')
    from gateway.session_bot import _create_bot_chat
    from gateway.session_runtime_workers import track_mutation
    actor = SessionActor(_PEER_SUBJECT, authority.profile_id,
                      frozenset({'session:create', 'session:read', 'session:submit'}), 'api-peer-dm')
    try:
        authority._require_admission_open()
        ref = await asyncio.shield(track_mutation(authority, _create_bot_chat(authority, actor)))
    except AuthorityRefusal as exc:
        return _error_response(f'Bot Chat creation refused: {exc.reason}', 503, code=exc.reason)
    if ref is None:
        return None
    row = _session_row(await asyncio.to_thread(authority_store(authority).sessions.get, ref.session_id))
    return web.json_response({'object': 'hermes.session', 'session': adapter._session_response(row)}, status=201)


def _refusal(authority, tip, exc):
    """``(reason, error)`` for a refused peer turn. A ``not_found`` on a Bot Chat that is no local
    chat is named: a remote sender never binds unowned history, so a bare code would leave the
    peer nothing to act on. The full clause stays in gateway.log."""
    reason = exc.reason
    if reason == 'not_found' and not str(tip.get('chat_id') or '').startswith('local-'):
        from gateway.session_persistence import owner_rule
        from session_rules.legacy_local import validate_legacy_row
        try:
            validate_legacy_row(authority_store(authority).sessions.store_owner(), tip, rule=owner_rule())
            reason, hint = 'bot_chat_unbound', 'open it once with `hermes chat -c "Bot Chat"` on that host'
        except AuthorityRefusal:
            from gateway.session_bot import displaceable_bot_chat
            reason = 'bot_chat_not_local'
            if displaceable_bot_chat(authority, tip) is not None:
                hint = "it is a conversation the gateway cannot own; it is moved aside as 'Bot Chat (<source> <id>)' on the next delivery"
            else:  # local history a peer may not adopt (a served remote login's Desktop row, another profile's): never moved
                hint = 'it is local history owned by another login or profile; open or rename it from the client that owns it'
        logger.warning('Peer DM into Bot Chat %s refused: %s (not_found: field=%s detail=%s)',
                       tip['id'], reason, exc.field, exc.detail)
        return reason, f"Bot Chat admission refused: {reason} (this profile's 'Bot Chat' is not a local chat; {hint})"
    return reason, f'Bot Chat admission refused: {reason}'


async def reset_local_title_owner(store, title, include_hidden, source=None):
    """``[row]`` for the exact-title lookup of a LOCAL conversation that was reset (``/new``, the
    compression-exhaustion auto-reset), else ``[]``. The listing shows a reset lineage as its latest,
    untitled segment, so ``hermes peer dm`` stopped finding its Bot Chat and its create collided
    with the title. The titled creation id still owns the FIFO and is what the chat door admits.
    It applies the listing's own filters: hidden only with ``include_hidden``, never an archived
    row (a deliberate archive stays put; the reaper-archive resurrection is the caller's), and
    ``source`` when one is given."""
    return await asyncio.to_thread(_reset_local_title_owner, store, title, include_hidden, source) if title else []


def _reset_local_title_owner(store, title, include_hidden, source=None):
    from gateway.platforms.api_server import _session_row
    row = store.sessions.get_by_title(title)
    if (row is None or row.end_reason != 'session_reset' or row.archived
            or (row.hidden and not include_hidden) or (source and row.source != source)):
        return []
    try:
        lineage = store.bindings.receipt(row.session_id).lineage
    except AuthorityRefusal:
        # A receipt missing an identity field still answers by the lineage it stores.
        lineage = store.bindings.conversation_ids(row.session_id)
    return [_session_row(row)] if len(lineage) > 1 else []


def bot_chat_tip(authority, session_id):
    """The canonical Bot Chat's tip row when *session_id* is in its lineage, else None."""
    store = authority_store(authority)
    row = store.sessions.get_by_title('Bot Chat')
    if row is None:
        return None
    tip = store.lineage.tip(row.session_id)
    if not tip or store.lineage.tip(session_id) != tip:
        return None
    record = store.sessions.get(tip)
    return None if record is None else record.as_session_row()


async def admit_peer_turn(runner, session_id, message, author):
    """``(profile home, receipt)`` when *session_id* is the Bot Chat and the turn was admitted to its
    FIFO; None when the target is any other session (the caller runs it as an API turn)."""
    from gateway.session_authorities import served_profile_name
    from gateway.session_bot import deliver
    authority = _authority(runner)
    if authority is None:
        return None
    tip = bot_chat_tip(authority, session_id)
    if tip is None:
        return None
    store = authority_store(authority)
    home = store.scope.profile_dir
    from gateway.session_bot import displaceable_bot_chat
    if displaceable_bot_chat(authority, store.sessions.get_by_title('Bot Chat') or tip) is not None:
        # The title is held by an API conversation no FIFO can own (#140769, MSG-21): the owner
        # moves it aside and mints the local Bot Chat for the peer, as ``create_peer_bot_chat`` does.
        actor = SessionActor(_PEER_SUBJECT, authority.profile_id,
                          frozenset({'session:create', 'session:read', 'session:submit'}), 'api-peer-dm')
    else:
        # The API key already authenticated the peer; the turn enters the chat as its owner's own
        # input, the way owner recovery re-admits queued deliveries (``recover_bot_deliveries``).
        actor = SessionActor(tip['user_id'], authority.profile_id,
                          frozenset({'session:submit', 'session:read'}), 'api-peer-dm')
    key = uuid.uuid4().hex
    params = dict(id=key, profile=served_profile_name(home), message=message)
    if author is not None:
        params['author'] = dict(author)
    try:
        record = await deliver(SimpleNamespace(authority=authority, actor=actor), params)
    except AuthorityRefusal as exc:
        reason, error = _refusal(authority, tip, exc)
        record = {'status': 'failed', 'delivery_id': key, 'reason': reason, 'error': error}
    return home, record


async def await_live_delivery(adapter, home, record, timeout, *, should_stop=None):
    """Wait for a live Bot Chat receipt through whichever door admitted it: the authority FIFO
    (in-process waiter) or the legacy owner mailbox (``await_delivery_async``)."""
    authority = _authority(adapter.gateway_runner)
    if authority is not None and record.get('admission_id'):
        return await await_peer_receipt(authority, record, timeout, should_stop=should_stop)
    from tools.bot_live_delivery import await_delivery_async
    return await await_delivery_async(home, record['delivery_id'], timeout, should_stop=should_stop) or record


async def await_peer_receipt(authority, record, timeout, *, should_stop=None):
    """The delivery's receipt after it settles for good, *timeout* lapses, or *should_stop* says so.

    Each pass re-reads which admission is live (``peer_wait_admission``): after a transient failure
    the owner admits ONE retry, whose id is the only future that fires again; the original's interim
    ``failed`` (retry still eligible) reads as pending, never as the answer."""
    from gateway.session_bot import peer_wait_admission
    if record['status'] not in _PENDING:
        return record
    loop = asyncio.get_running_loop()
    deadline = None if timeout is None else loop.time() + timeout
    while True:
        live, interim = await asyncio.to_thread(peer_wait_admission, authority, record)
        # Register the waiter BEFORE re-reading: a settle between the two either shows in the read
        # or resolves this future; a settle before both would otherwise leave a future nobody pops.
        waiter = None if live is None or interim else authority.waiters.setdefault(live, loop.create_future())
        current = _receipt(authority, record)
        if live is None and current['status'] in _PENDING:
            continue  # The derived retry committed while the receipt was being read.
        if live == record['admission_id'] and not interim and current['status'] == 'failed' \
                and not current.get('retry_admission_id'):
            continue  # The original settled failed after the live read: re-derive (its retry may be owed).
        if interim:
            current['status'] = 'claimed'  # the retry is being admitted
        if live is None or current['status'] not in _PENDING:
            await _owner_published(authority, record, deadline)
            return current
        if should_stop is not None and should_stop():
            return current
        remaining = None if deadline is None else deadline - loop.time()
        if remaining is not None and remaining <= 0:
            return current
        tick = 0.05 if interim else (0.5 if should_stop is not None else remaining)
        if waiter is None:
            await asyncio.sleep(tick if remaining is None else min(tick, remaining))
        else:
            await asyncio.wait([waiter], timeout=tick if remaining is None else min(tick, remaining))


async def _owner_published(authority, record, deadline):
    """Answer only once the owner's reply watcher published the outcome this waiter read from the
    FIFO: its receipt write runs off-loop, and a re-read of the delivery must not say ``queued``
    after the sender already holds the reply."""
    watcher = getattr(authority, '_bot_reply_watchers', {}).get(record['delivery_id'])
    if watcher is not None and not watcher[1].done():
        remaining = None if deadline is None else max(0.0, deadline - asyncio.get_running_loop().time())
        await asyncio.wait([watcher[1]], timeout=remaining)


def _receipt(authority, record):
    from gateway.session_bot import _result
    return {**record, **_result(authority, record)}


async def admit_to_live_bot_chat(
    adapter, session_id: str, message: Any, author: Optional[dict[str, Any]],
) -> Optional[tuple[Path, dict[str, Any]]]:
    """Admit a turn aimed at the canonical Bot Chat to the Desktop session that holds it live.

    ``(profile home, mailbox record)`` when a live owner took it; None when this process should
    run the turn itself — the session is not the canonical Bot Chat's own lineage, or nobody
    holds that chat. Both peer transports (``/api/sessions/{id}/chat`` for ``peer dm``,
    ``/v1/runs`` for ``peer run``) go through here, so the two lanes cannot drift.
    """
    if not isinstance(message, str):
        return None
    # Under session authority the Bot Chat is a LOCAL session whose only writer is the
    # authority FIFO (a Desktop showing it is a viewer, not a lease holder): the turn enters
    # through the same door as ``bot_relay.deliver`` and the receipt is its admission's.
    if getattr(adapter.gateway_runner, "session_authority", None) is not None:
        return await admit_peer_turn(adapter.gateway_runner, session_id, message, author)
    store = adapter._store_beside(await adapter._ensure_store_async())
    if store is None:
        return None
    home = store.scope.profile_dir
    from tools.bot_live_delivery import deliver_to_live_owner, find_canonical_live_owner

    def _admit() -> Optional[dict[str, Any]]:
        try:
            owner = find_canonical_live_owner(home)
        except ValueError:
            # No reachable profile authority to hand the chat to: this process runs the turn.
            return None
        # Only the canonical Bot Chat's own lineage: a peer turn into any other session runs here.
        if owner is None or store.lineage.tip(session_id) != owner["session_id"]:
            return None
        return deliver_to_live_owner(home, owner, message, author=author)

    record = await asyncio.to_thread(_admit)
    return None if record is None else (home, record)


async def answer_through_live_bot_chat(adapter, ctx: dict[str, Any]) -> Optional[web.Response]:
    """Hand a turn aimed at a canonical Bot Chat that a Desktop holds live to that owner.

    This is the ``hermes peer dm`` transport. Running the turn here would make this process a
    second writer beside the lease holder: the open chat never shows the message or the reply,
    its live context never learns of them, and the two transcripts interleave in state.db.
    Local and relayed DMs already hand such a message to the owner's mailbox
    (``tools/bot_mode_dm.py``, ``tui_gateway/methods_bot_relay.py``). This waits for the owner's
    receipt on the same budget as the local path, so the peer still gets the reply on this call.
    """
    from gateway.platforms.api_server import _error_response
    admitted = await admit_to_live_bot_chat(adapter, ctx["session_id"], ctx["user_message"], ctx["run_kwargs"].get("turn_author"))
    if admitted is None:
        return None
    session_id = admitted[1].get("session_id") or ctx["session_id"]  # a moved-aside API row: the local chat (MSG-21)
    record = await await_live_bot_chat_receipt(adapter, *admitted)
    delivery_id = record["delivery_id"]
    headers = adapter._session_headers(session_id, ctx["gateway_session_key"])
    if record["status"] == "settled":
        return web.json_response(
            {"object": "hermes.session.chat.completion", "session_id": session_id,
             "message": {"role": "assistant", "content": record.get("reply") or ""},
             "usage": {}, "runtime": {}, "delivery_id": delivery_id}, headers=headers)
    if record["status"] in ("queued", "claimed"):
        return web.json_response(
            {"object": "hermes.session.chat.queued", "session_id": session_id,
             "status": record["status"], "delivery_id": delivery_id}, status=202, headers=headers)
    return _error_response(record.get("error") or f"Bot Chat delivery {record['status']}", 502,
                           code=record.get("reason") or record["status"], headers=headers)


async def await_live_bot_chat_receipt(adapter, home: Path, record: dict[str, Any], *, keepalive=None) -> dict[str, Any]:
    """Wait on the live Bot Chat's receipt (the authority admission's waiter, or the legacy owner
    mailbox through ``await_delivery_async``) until it settles or the local DM budget runs out;
    ``keepalive`` (async) is called every SSE keepalive interval so a streaming caller's proxy
    keeps the socket."""
    from gateway.platforms.api_server import CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS
    from tools.bot_mode_dm import _LIVE_WAIT_SECONDS
    deadline = time.monotonic() + _LIVE_WAIT_SECONDS
    while record["status"] in ("queued", "claimed"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        budget = remaining if keepalive is None else min(remaining, CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS)
        record = await await_live_delivery(adapter, home, record, budget)
        if keepalive is not None and record["status"] in ("queued", "claimed"):
            await keepalive()
    return record


async def stream_through_live_bot_chat(adapter, request: web.Request, ctx: dict[str, Any]) -> Optional[web.StreamResponse]:
    """``answer_through_live_bot_chat`` for the SSE sibling route: the owner's settled receipt is
    the run's single ``assistant.completed`` event; a receipt still open at the budget is a
    ``run.queued`` event (the 202 shape), a failed one an ``error`` event carrying the reason."""
    admitted = await admit_to_live_bot_chat(adapter, ctx["session_id"], ctx["user_message"], ctx["run_kwargs"].get("turn_author"))
    if admitted is None:
        return None
    session_id = admitted[1].get("session_id") or ctx["session_id"]  # a moved-aside API row: the local chat (MSG-21)
    from gateway.platforms.api_server import _SessionEventQueue, _sse_frame
    events = _SessionEventQueue(session_id, f"run_{uuid.uuid4().hex}")
    response = await adapter._prepare_sse_response(request, session_id, ctx["gateway_session_key"])

    async def _write(name: str, payload: dict[str, Any]) -> None:
        name, payload = events.payload(name, payload)
        await response.write(_sse_frame(payload, event=name, ensure_ascii=False))

    async def _keepalive() -> None:
        await response.write(b": keepalive\n\n")

    try:
        await _write("run.started", {"user_message": {"role": "user", "content": ctx["user_message"]}, "runtime": {}})
        record = await await_live_bot_chat_receipt(adapter, *admitted, keepalive=_keepalive)
        delivery_id = record["delivery_id"]
        if record["status"] == "settled":
            message_id = f"msg_{uuid.uuid4().hex}"
            await _write("message.started", {"message": {"id": message_id, "role": "assistant"}})
            await _write("assistant.completed", {
                "message_id": message_id, "content": record.get("reply") or "", "delivery_id": delivery_id, "runtime": {}})
            await _write("run.completed", {"message_id": message_id, "delivery_id": delivery_id, "usage": {}, "runtime": {}})
        elif record["status"] in ("queued", "claimed"):
            await _write("run.queued", {"status": record["status"], "delivery_id": delivery_id})
        else:
            await _write("error", {"message": record.get("error") or f"Bot Chat delivery {record['status']}",
                                   "code": record.get("reason") or record["status"], "delivery_id": delivery_id})
        await _write("done", {})
    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
        logger.info("Session SSE client disconnected while a live Bot Chat held the turn")
    return response
