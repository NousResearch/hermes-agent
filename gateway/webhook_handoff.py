"""Move a signed, settled webhook conversation to its configured Discord Home."""
import logging
import re
from contextvars import ContextVar
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from gateway.config import Platform
from gateway.platforms.api_server_store import authority_store
from gateway.response_filters import is_autonomous_silence_response
from gateway.session_identity import identity_of
from hermes_time import get_timezone
from persistence import AuthorityRefusal
from persistence.gateway.routing import WebhookHandoffRouting

logger = logging.getLogger(__name__)
legacy_webhook_reply = ContextVar("legacy_webhook_reply", default=None)
signed_handoff: ContextVar[tuple[Any, ...] | None] = ContextVar("signed_handoff", default=None)


def _home_config(config):
    home = config.get_home_channel(Platform.DISCORD)
    return {} if home is None else {
        key: str(value) for key in ("chat_id", "scope_id", "user_id", "thread_id")
        if (value := getattr(home, key))
    }


def snapshot_handoff(runner, adapter, source, delivery, digest):
    signed = signed_handoff.get()
    if signed is None:
        return
    if signed[:3] != (adapter, source.chat_id, digest):
        raise AuthorityRefusal("admission_conflict")
    # Main's routing index is launch-owned. A routed secondary's ledger cannot
    # participate in the same transaction.
    identity = identity_of(source)
    if (identity is None or identity.runtime_profile != identity.transport_profile
            or runner._owning_profile(adapter, Platform.WEBHOOK) != (True, None)):
        delivery["handoff"] = {}
    else:
        delivery["handoff"] = _home_config(runner.config)
    return signed[3]


def handoff_result(store, admission_id):
    """Return the retained opt-in receipt and exact structured execution result."""
    saved = store.admissions.settled_result(admission_id=admission_id)
    if saved is None:
        return None, {}
    envelope = saved.record.payload.get("native_text_v1", {})
    if "handoff" not in envelope.get("webhook_delivery", {}):
        return None, {}
    return saved.record, saved.result or {}


def completed_handoff(record, result):
    return (record is not None and record.outcome == "completed" and result.get("completed") is True
            and not (result.get("failed") or result.get("interrupted") or result.get("error")))


def _silent_handoff(result):
    content = result.get("final_response")
    return isinstance(content, str) and (not content.strip() or is_autonomous_silence_response(content))


def _target_adapter(runner, identity, home):
    config = runner.config
    if (identity is None or identity.runtime_profile != identity.transport_profile or not home.get("chat_id") or home != _home_config(config)
            or config.thread_sessions_per_user
            or (config.multiplex_profiles and any(
                rule.enabled and rule.platform == "discord" and rule.bot_profile in (None, "", "default")
                for rule in config.profile_routes or ()
            ))):
        return None
    adapter = runner._primary_adapters().get(Platform.DISCORD)
    if adapter is None or runner._owning_profile(adapter, Platform.DISCORD) != (True, None):
        return None
    return adapter


def _handoff_text(content):
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.run import _sanitize_gateway_final_response

    content = _sanitize_gateway_final_response(Platform.DISCORD, content)
    content = BasePlatformAdapter.strip_media_directives_for_display(content)
    # The ordinary display scrub preserves directive examples in code. Handoff
    # drops remaining directive lines too and never resolves them as attachments.
    content = "\n".join(line for line in content.splitlines() if "MEDIA:" not in line.upper())
    return BasePlatformAdapter.extract_local_files(content)[1].strip()


def _live_target(authority, event, envelope):
    from gateway.platforms.webhook_delivery import retained_destination

    runner = authority.runner
    if authority.retiring:
        return None
    webhook = runner._adapter_for_source(event.source)
    if webhook is None or runner._owning_profile(webhook, Platform.WEBHOOK) != (True, None):
        return None
    try:
        delivery = retained_destination(webhook, event.source.chat_id, expected_envelope=envelope)
    except AuthorityRefusal as exc:
        logger.warning("Webhook handoff route unavailable (%s)", exc.reason)
        return None
    return _target_adapter(runner, identity_of(event.source), delivery["handoff"])


def _display_route_name(chat_id):
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    from agent.redact import redact_for_egress

    label = _WebhookDeliveryIdentity.route_from_chat_id(chat_id)
    if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", label) and redact_for_egress(label) == label:
        return label
    return None


def _starter_notice(label, settled_at):
    route = f"Webhook run for `{label}`" if label else "Webhook run"
    if type(settled_at) is int and settled_at > 0:
        return f"{route} completed at <t:{settled_at}:F>. The result is in the attached thread when available."
    return f"{route} completed. The result is in the attached thread when available."


def _thread_title(label, settled_at):
    route = label or "Webhook run"
    if type(settled_at) is not int or settled_at <= 0:
        return route
    try:
        completed = datetime.fromtimestamp(settled_at, UTC)
    except (OverflowError, OSError, ValueError):
        return route
    zone = get_timezone()
    if zone is not None:
        try:
            local = completed.astimezone(zone)
        except OverflowError:
            pass
        else:
            return f"{route} · {local:%m/%d %H:%M:%S %z}"
    return f"{route} · {completed:%m/%d %H:%M:%S} UTC"


async def publish_handoff(authority, record, result, event, settled_at):
    """Attempt one publication. A failed or ambiguous external call is never retried."""
    runner = authority.runner
    persistence = authority_store(authority)
    store = runner.session_store
    routing = store._routing_persistence
    if routing is None or persistence.scope != routing.scope:
        return False
    handoff = persistence.routing
    if not isinstance(handoff, WebhookHandoffRouting):
        return False
    envelope = record.payload["native_text_v1"]
    origin = envelope["route"]
    entry = store.lookup_by_session_key(origin)
    if entry is None or entry.session_id != record.target_session_id or entry.active_turn_token:
        return False
    content = result.get("final_response")
    if not isinstance(content, str) or _silent_handoff(result):
        return False
    identity = identity_of(event.source)
    if identity is None or identity.runtime_home.resolve() != persistence.scope.profile_dir:
        return False
    home = envelope["webhook_delivery"]["handoff"]
    discord = _live_target(authority, event, envelope)
    prepare = getattr(discord, "prepare_webhook_handoff", None)
    if prepare is None or not (content := discord.webhook_handoff_text(_handoff_text(content))):
        return False
    prepared = await prepare(home)
    if prepared is None or _live_target(authority, event, envelope) is not discord:
        return False
    claim = dict(epoch=authority.epoch, admission_id=record.admission_id, generation=record.generation,
                 session_id=record.target_session_id, routing_scope=store._routing_scope(), origin_key=origin)
    label = _display_route_name(event.source.chat_id)
    notice = _starter_notice(label, settled_at)
    title = _thread_title(label, settled_at)
    thread = await _create_attached_thread(authority, event, envelope, claim, discord, prepared, notice, title)
    if thread is None:
        return False
    return await _bind_and_publish(authority, record, event, envelope, claim, discord, thread, prepared[3], content)


async def _create_attached_thread(authority, event, envelope, claim, discord, prepared, notice, title):
    starter, create, current_parent, resolve = prepared
    handoff = authority_store(authority).routing
    home_id = envelope["webhook_delivery"]["handoff"]["chat_id"]
    progress = dict(epoch=claim["epoch"], admission_id=claim["admission_id"])
    if not handoff.reserve_webhook_starter(**claim, home_id=home_id):
        return None
    starter_id = await starter(notice)
    if starter_id is None:
        handoff.advance_webhook_handoff(**progress, state="starter_refused")
        return None
    if not handoff.advance_webhook_handoff(**progress, state="starter_sent", message_id=starter_id):
        return None
    if not await current_parent() or _live_target(authority, event, envelope) is not discord:
        return None
    if not handoff.advance_webhook_handoff(**progress, state="thread_creation_unknown"):
        return None
    thread_id = await create(starter_id, title)
    if thread_id is None:
        handoff.advance_webhook_handoff(**progress, state="thread_creation_refused")
        return None
    if not handoff.advance_webhook_handoff(**progress, state="created", message_id=thread_id):
        return None
    return await resolve(thread_id)


async def _bind_and_publish(authority, record, event, envelope, claim, discord, thread, resolve, content):
    runner = authority.runner
    persistence = authority_store(authority)
    store = runner.session_store
    source = discord.webhook_handoff_source(thread)
    destination = runner._canonicalize(source)
    identity = identity_of(event.source)
    live = _live_target(authority, event, envelope)
    if (live is not discord or destination is None or identity is None
            or destination.runtime_profile != identity.runtime_profile
            or destination.runtime_home != identity.runtime_home
            or runner._delivery_adapter_for(source) is not discord):
        return False
    key = store._generate_session_key(source)
    # Keep the current-authority check and the binding on the gateway loop with
    # no await between them. The transaction fences the persistence epoch.
    if not store.move_webhook_route(persistence, claim, source, key, destination.transport_profile):
        return False
    authority.name_lane(key, record.target_session_id, source)
    runner._evict_cached_agent(claim["origin_key"])
    thread = await resolve(str(thread.id))
    if thread is None or _live_target(authority, event, envelope) is not discord:
        return False
    progress = dict(epoch=authority.epoch, admission_id=record.admission_id)
    if not persistence.routing.advance_webhook_handoff(**progress, state="publish_unknown"):
        return False
    published = await discord.publish_webhook_handoff(thread, content)
    state = "published" if published else "publish_refused"
    return persistence.routing.advance_webhook_handoff(**progress, state=state) and published


async def deliver_handoff_reply(authority, admission_id, adapter, event, session_key, response):
    from gateway.session_ingress import _release_turn_marker, deliver_response

    record, settled = handoff_result(authority_store(authority), admission_id)
    result = settled.get("result", {})
    if completed_handoff(record, result):
        await _release_turn_marker(authority, event)
        from gateway.platforms.webhook_ingress import finalize_webhook

        receipt = authority._receipt(asdict(record))
        if _silent_handoff(result):
            return finalize_webhook(authority, receipt, reason="webhook_handoff_silent")
        try:
            delivered = await publish_handoff(authority, record, result, event, settled.get("webhook_settled_at"))
        finally:
            # The finalizer closes only an origin without an external reservation.
            finalize_webhook(authority, receipt, reason="webhook_handoff_refused")
        if not delivered:
            logger.warning("Webhook handoff could not publish admission %s", admission_id)
        return delivered
    if not response or adapter is None or record is None or record.outcome not in {"failed", "interrupted"}:
        return False
    token = legacy_webhook_reply.set(event.source.chat_id)
    try:
        return await deliver_response(adapter, event, session_key, response)
    finally:
        legacy_webhook_reply.reset(token)
