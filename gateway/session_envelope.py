"""Owner-only durable native input codec; never a client-supplied wire format.

Ordinary context and local media are retained without serializing delegated trust.
Multiplex callbacks bind current connector ownership; roles require fresh preflight.
Relay snapshots bind the authenticated connector and exact source; replay rechecks both.
"""
import asyncio
import contextlib
from copy import copy, deepcopy
from dataclasses import replace
from datetime import datetime
import json
import logging
import os

from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.session_ingress_media import capture_native_media, restore_native_media
from gateway.session_private_reply import mark_private
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

_EVENT_FIELDS = (
    'user_id', 'user_name', 'message_id', 'platform_update_id',
    'reply_to_message_id', 'reply_to_text', 'reply_to_author_id',
    'reply_to_author_name', 'reply_to_is_own_message', 'allow_gateway_control',
)
# ``reply_anchor_override`` = '' is Telegram topic transfer's "do not quote the root DM" (#139136).
_CONTEXT_FIELDS = ('auto_skill', 'channel_prompt', 'channel_context', 'reply_expected', 'reply_anchor_override',
                   'edit_revision', 'attachment_note')
# Closed metadata contract: only the keys the Baileys adapter stamps on ordinary inbound
# (``WhatsAppAdapter._build_message_event``) cross native admission; any other key refuses.
_WHATSAPP_METADATA = frozenset({'whatsapp_native_type', 'whatsapp_native', 'whatsapp_from_owner'})
# Top-level ``nativeMetadata`` keys the bridge emits (scripts/whatsapp-bridge/bridge_helpers.js).
_WHATSAPP_NATIVE_KEYS = frozenset({'video', 'audio', 'sticker', 'location', 'contact', 'contacts',
                                   'reaction', 'poll', 'pollUpdate'})
_WHATSAPP_NATIVE_MAX_BYTES = 16 * 1024
_MEDIA_FIELDS = ('media_urls', 'media_types', 'media_text_inlined', 'media_filenames')
# A Grok Voice hand-off (``gateway/run_voice.py``): the queued turn must still hand its answer back to
# the voice model, and stay out of the text channel unless mirrored. Written only when set, so every
# other admission keeps its fingerprint.
_VOICE_FIELDS = ('voice_consult', 'voice_text_mirror')


def _native_metadata(event):
    """JSON projection of the adapter metadata a native replay keeps; ``None`` refuses the event.
    An oversized ``whatsapp_native`` (vCards with photos) is dropped, never refused."""
    metadata = event.metadata
    if not metadata:
        return {}
    if not isinstance(metadata, dict):
        return None
    metadata = {key: value for key, value in metadata.items()
                if key not in ('_hermes_durable_inbound_path', '_hermes_durable_inbound_id')}
    if not metadata:
        return {}
    if (event.source.platform.value != 'whatsapp' or not set(metadata) <= _WHATSAPP_METADATA):
        return None
    kind, native = metadata.get('whatsapp_native_type'), metadata.get('whatsapp_native')
    if (kind is not None and not (isinstance(kind, str) and 0 < len(kind) <= 64)
            or metadata.get('whatsapp_from_owner') not in (None, True)
            or native is not None and not (isinstance(native, dict) and set(native) <= _WHATSAPP_NATIVE_KEYS)):
        return None
    projected = {key: metadata[key] for key in ('whatsapp_native_type', 'whatsapp_from_owner') if key in metadata}
    if native is not None:
        try:
            encoded = json.dumps(native, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return None
        if len(encoded.encode()) <= _WHATSAPP_NATIVE_MAX_BYTES:
            projected['whatsapp_native'] = json.loads(encoded)
    return projected


def _adapter_event(event, **changes):
    """An adapter's event at the envelope boundary: an absent media list (``None``) is no media.
    Any other non-list still reaches ``_validate_native`` and refuses."""
    changes.update({name: [] for name in _MEDIA_FIELDS if getattr(event, name) is None})
    return _drop_remote_media(replace(event, **changes) if changes else event)


def _drop_remote_media(event):
    """An adapter that could not cache a download leaves its remote URL in ``media_urls`` (the DingTalk
    plugin always does). Capture takes only local files, so that one entry refused the whole message, text
    included: drop it and tell the agent instead. Malformed media lists still reach validation."""
    urls, types = event.media_urls, event.media_types
    if not isinstance(event.text, str) or _media_clause(event) is not None or all(map(os.path.isabs, urls)):
        return event
    kept = [index for index, url in enumerate(urls) if os.path.isabs(url)]
    notes = [f"[The user sent an attachment ({types[index] if types else 'file'}) that could not be retrieved.]"
             for index in range(len(urls)) if index not in kept]

    def keep(values):
        return [values[index] for index in kept] if values else values
    return replace(event, text='\n'.join(filter(None, [event.text, *notes])), media_urls=keep(urls),
                   media_types=keep(types), media_text_inlined=keep(event.media_text_inlined),
                   media_filenames=keep(event.media_filenames))


def _refuse(event, reason, clause):
    """Name the refused clause in gateway.log and on the error; the wire reason stays stable."""
    source = event.source
    logger.warning('Native admission refused: %s (%s) platform=%s chat=%s message=%s', reason, clause,
                   getattr(getattr(source, 'platform', None), 'value', None), getattr(source, 'chat_id', None),
                   event.message_id)
    raise AuthorityRefusal(reason, field=clause)


def _media_clause(event):
    urls, types, inlined = event.media_urls, event.media_types, event.media_text_inlined
    if not isinstance(urls, list) or not all(isinstance(item, str) for item in urls):
        return 'media_urls'
    if not isinstance(types, list) or not all(isinstance(item, str) for item in types):
        return 'media_types'
    if not isinstance(inlined, list) or not all(item is None or type(item) is bool for item in inlined):
        return 'media_text_inlined'
    if len(types) not in (0, len(urls)):
        return 'media_types_length'
    if len(inlined) not in (0, len(urls)):
        return 'media_text_inlined_length'
    names = event.media_filenames
    if not isinstance(names, list) or not all(isinstance(item, str) for item in names):
        return 'media_filenames'
    if len(names) not in (0, len(urls)):
        return 'media_filenames_length'
    return None


def _event_clause(runner, event, provenance, fresh_roles):
    source = event.source
    if source is None:
        return 'source'
    if not isinstance(event.text, str):
        return 'text'
    if not isinstance(event.message_type, MessageType):
        return 'message_type'
    # The ingress router's own classifier: ``/tmp/x is broken`` is text, not a command.
    if event.get_command():
        return 'command'
    if event.internal:
        return 'internal'
    if _native_metadata(event) is None:
        return 'metadata'
    if event.prompt_response:
        return 'prompt_response'
    if source.role_authorized and not fresh_roles:
        return 'role_authorized_without_fresh_roles'
    if source.delivered_via_upstream_relay and not (provenance and 'relay' in provenance):
        return 'upstream_relay_without_provenance'
    if source.profile_route_rejected:
        return 'profile_route_rejected'
    if getattr(source, '_authorization_profile_home', None) is not None and provenance is None:
        return 'authorization_home_without_provenance'
    if getattr(runner.config, 'multiplex_profiles', False) and provenance is None:
        return 'multiplex_without_provenance'
    return None


def _validate_native(runner, event, provenance=None, fresh_roles=False):
    source = event.source
    if (clause := _event_clause(runner, event, provenance, fresh_roles)) is not None:
        _refuse(event, 'invalid_params', clause)
    if provenance is not None:
        from gateway.session_ingress_context import restore_provenance
        restore_provenance(runner, source, provenance)
    delegated = fresh_roles or bool(provenance and 'relay' in provenance)
    if not delegated:
        # An adapter declaring ``authorization_is_upstream`` (A2A peers: bearer-token
        # authenticated in do_POST) owns the whole authorization, so its fresh native inputs
        # carry no relay seal to derive delegation from. Without this they fell to the
        # principal allowlist and — with no {PLATFORM}_ALLOWED_USERS — the admission
        # re-check denied what the inbound filter had just accepted (#139199).
        delegated = runner._adapter_flag(
            source.platform, "authorization_is_upstream", runner._adapter_profile_for_source(source))
    if not runner._is_user_authorized_for_source(source, allow_adapter_delegation=delegated):
        _refuse(event, 'permission_denied', 'user_not_authorized')
    for name in ('channel_prompt', 'channel_context', 'reply_anchor_override', 'attachment_note'):
        if getattr(event, name) is not None and not isinstance(getattr(event, name), str):
            _refuse(event, 'invalid_params', name)
    if event.reply_expected is not None and type(event.reply_expected) is not bool:
        _refuse(event, 'invalid_params', 'reply_expected')
    for name in _VOICE_FIELDS:
        if type(getattr(event, name)) is not bool:
            _refuse(event, 'invalid_params', name)
    skill = event.auto_skill
    if not (skill is None or isinstance(skill, str)
            or isinstance(skill, list) and all(isinstance(item, str) for item in skill)):
        _refuse(event, 'invalid_params', 'auto_skill')
    if (clause := _media_clause(event)) is not None:
        _refuse(event, 'invalid_params', clause)
    encoded_source = source.to_dict()
    encoded_source['is_bot'] = source.is_bot
    if source.shared_session_assumed:  # omitted otherwise: a retry keeps its fingerprint
        encoded_source['shared_session_assumed'] = True
    restored_source = SessionSource.from_dict(encoded_source)
    restored_source.is_bot = source.is_bot
    if provenance is not None:
        restore_provenance(runner, restored_source, provenance)
    adapter = runner._adapter_for_source(source)
    if adapter is None or runner._adapter_for_source(restored_source) is not adapter:
        _refuse(event, 'not_found', 'adapter' if adapter is None else 'adapter_mismatch')
    return encoded_source


def snapshot_native(runner, event):
    from gateway.session_ingress_context import capture_provenance
    provenance = capture_provenance(runner, event)
    return _snapshot_native(runner, _adapter_event(event), provenance)


def _prefetched_authorization_scopes(runner, source, provenance, *, fresh: bool = False):
    """Prepare, off the loop, the homes native validation authorizes under (the transport profile's
    allowlist and the connector's ``transport_home``); the checks themselves bind them on the loop."""
    from gateway.profile_scope_prefetch import prefetched_profile_scopes
    homes = [runner._authorization_home_for_source(source)]
    if isinstance(provenance, dict):
        homes.append(provenance.get('transport_home'))
    return prefetched_profile_scopes(homes, fresh=fresh)


@contextlib.asynccontextmanager
async def _role_checked_scopes(runner, source, provenance):
    """Run ``reauthorize_roles`` and yield its ``fresh_roles``, with the homes validation binds
    prepared off the loop: before the check, whose direct-grant test binds them too, and again,
    fresh, after a check that asked the connector, because an .env edit made during that SDK I/O
    must not be masked. A direct grant validates with no await after its check, as before."""
    from gateway.session_ingress_context import reauthorize_roles
    async with _prefetched_authorization_scopes(runner, source, provenance):
        fresh_roles, consulted = await reauthorize_roles(runner, source, provenance)
        checked = runner._adapter_for_source(source)
        async with (_prefetched_authorization_scopes(runner, source, provenance, fresh=True) if consulted
                    else contextlib.nullcontext()):
            yield fresh_roles
        # The re-read awaited: the connector validation rebound the source to must be the one whose
        # roles were checked, or a replacement installed meanwhile borrows that verdict.
        if consulted and runner._adapter_for_source(source) is not checked:
            raise AuthorityRefusal('not_found')


async def prepare_native(runner, event):
    from gateway.session_ingress_context import capture_provenance
    provenance = capture_provenance(runner, event)
    # Freeze caller-owned identity and content before the first network yield.
    # Preserve dynamic trust fields too: validation must reject forged ones,
    # not silently discard them while freezing the caller's source identity.
    frozen = _adapter_event(event, source=copy(event.source), input_members=deepcopy(event.input_members))
    async with _role_checked_scopes(runner, frozen.source, provenance) as fresh_roles:
        encoded_source = _validate_native(runner, frozen, provenance, fresh_roles)
    # Copy + SHA-256 + fsyncs of up to max_inbound_media_bytes stay off the owner loop; the
    # copied context carries the admission's capture lease.
    media = None
    if frozen.media_urls:
        from gateway.session_ingress_media import _lease_scope, abandon_capture, release_abandoned_capture
        from gateway.session_runtime_workers import track_mutation
        scope = _lease_scope.get()
        work = asyncio.to_thread(capture_native_media, frozen.media_urls)
        capture = (track_mutation(scope.authority, work) if scope is not None and scope.authority is not None
                   else asyncio.create_task(work))
        try:
            # Cancelling this waiter must not cancel the thread's completion observer: the thread
            # may publish a path after the caller's lease context has already exited.
            media = await asyncio.shield(capture)
        except asyncio.CancelledError:
            if scope is not None and scope.authority is not None:
                scope.abandoned = True
                def finished(done):
                    if not done.cancelled():
                        done.exception()  # observe a failed copy too; partial publishes still collect
                    track_mutation(scope.authority, release_abandoned_capture(scope))
                capture.add_done_callback(finished)
            raise
        except BaseException:
            await abandon_capture(scope)
            raise
    return _snapshot_native(runner, frozen, provenance, fresh_roles, encoded_source, media)


def _snapshot_input_members(event):
    # Member attachments refer to the same captured media as the batch. Raw paths
    # could otherwise bypass native media verification when a replay keeps a subset.
    media_indices = {path: index for index, path in enumerate(event.media_urls)}
    members = deepcopy(event.input_members)
    for member in members:
        paths = member.pop('media_urls', [])
        kept = [index for index, path in enumerate(paths) if path in media_indices]
        member['media_indices'] = [media_indices[paths[index]] for index in kept]
        member.setdefault('internal', False)  # Older input links may contain only an id.
        for name, default in (('media_types', ''), ('media_text_inlined', None)):
            if values := member.get(name):
                member[name] = [values[index] if index < len(values) else default for index in kept]
    return members


def _snapshot_native(runner, event, provenance, fresh_roles=False, encoded_source=None, media=None):
    if encoded_source is None:
        encoded_source = _validate_native(runner, event, provenance, fresh_roles)
    envelope = {'source': encoded_source,
                'route': runner.session_store._generate_session_key(event.source),
                'event': deepcopy({name: getattr(event, name) for name in _EVENT_FIELDS}),
                'timestamp': event.timestamp.isoformat()}
    from gateway.shutdown_flush import durable_inbound_obligation_id
    if inbound_id := durable_inbound_obligation_id(event):
        # Keep the stable transfer identity, not the spool's local arrival-order filename.
        envelope['durable_inbound_id'] = inbound_id
    if event.input_members:
        envelope['input_members'] = _snapshot_input_members(event)
    if event.source.platform.value == 'webhook':
        from gateway.platforms.webhook_delivery import route_digest, snapshot_destination
        adapter = runner._adapter_for_source(event.source)
        if provenance is None:
            raise AuthorityRefusal('permission_denied')
        delivery = snapshot_destination(adapter, adapter._delivery_info.get(event.source.chat_id))
        envelope['webhook_delivery'] = delivery
        envelope['webhook_route'] = route_digest(adapter, event.source.chat_id)
        # Keyed by this build's delivery identity (``webhook._delivery_id``); an earlier build's row,
        # keyed by the provider's id header, lacks it (``webhook_ingress._pre_upgrade_retry``).
        envelope['webhook_identity'] = 1
    mark_private(runner._adapter_for_source(event.source), event, envelope)
    if event.source.role_authorized:
        envelope['reauthorize'] = 'roles'
    if provenance is not None:
        envelope['provenance'] = provenance
    # Omit new defaults so an identical retry of an older text admission retains
    # its fingerprint. Explicit context (including an empty skill list) is exact.
    envelope['event'].update({name: deepcopy(getattr(event, name)) for name in _CONTEXT_FIELDS
                              if getattr(event, name) is not None})
    if event.inherit_channel_pin is True:  # synthetic goal/resume turn reuses the session's pins (#126109)
        envelope['event']['inherit_channel_pin'] = True
        if event._goal_round:
            envelope['event']['_goal_round'] = event._goal_round
    envelope['event'].update({name: True for name in _VOICE_FIELDS if getattr(event, name) is True})
    if metadata := _native_metadata(event):
        envelope['event']['metadata'] = metadata
    # COMMAND that passed admission is path text (``/Users/x is broken``): replay it as text.
    if event.message_type not in (MessageType.TEXT, MessageType.COMMAND):
        envelope['message_type'] = event.message_type.value
    if event.media_urls:
        envelope['media'] = media if media is not None else capture_native_media(event.media_urls)
        envelope['event'].update(media_types=list(event.media_types),
                                 media_text_inlined=list(event.media_text_inlined))
        if any(event.media_filenames):  # absent when unnamed: older admissions keep their fingerprint
            envelope['event']['media_filenames'] = list(event.media_filenames)
    # Keep the private dispatch key so previously committed text-only rows recover
    # under the same authority; optional media/context fields extend that envelope.
    payload = {'text': event.text, 'native_text_v1': envelope}
    # Only an exact persisted legacy retry retains its old fingerprint. New
    # ordinary admissions must bind homes too, including execution after restart.
    if provenance is not None and not getattr(runner.config, 'multiplex_profiles', False):
        from gateway.session_authorities import active_authority
        from gateway.session_persistence import authority_persistence
        authority = active_authority(runner)
        entry = runner.session_store.lookup_by_session_key(envelope['route'])
        if entry is not None and event.message_id is not None:
            legacy = deepcopy(payload)
            legacy['native_text_v1'].pop('provenance')
            for row in authority_persistence(authority).admissions.match(
                    session_id=entry.session_id, request_id=event.message_id):
                if row.request_id != event.message_id:
                    continue
                candidate = legacy
                if 'durable_inbound_id' not in row.payload.get('native_text_v1', {}):
                    candidate = {**legacy, 'native_text_v1': {
                        k: v for k, v in legacy['native_text_v1'].items() if k != 'durable_inbound_id'}}
                if row.payload == candidate:
                    return candidate
    return payload


def restore_native_source(payload, runner=None):
    """restore_native's source (provenance included) without re-verifying the captured media:
    admission needs only the route; execution's restore_native still checks every byte."""
    envelope = payload['native_text_v1']
    source = SessionSource.from_dict(envelope['source'])
    source.is_bot = envelope['source']['is_bot']
    source.shared_session_assumed = envelope['source'].get('shared_session_assumed') is True
    # Private descriptor requests a fresh check, never supplies the verdict.
    source.role_authorized = envelope.get('reauthorize') == 'roles'
    if 'provenance' in envelope:
        from gateway.session_ingress_context import callback_runner, restore_provenance
        runner = runner or callback_runner()
        if runner is not None:
            restore_provenance(runner, source, envelope['provenance'])
    return source


def restore_native(payload, runner=None):
    envelope = payload['native_text_v1']
    source = restore_native_source(payload, runner)
    timestamp = datetime.fromisoformat(envelope['timestamp'])
    if timestamp.tzinfo is not None and timestamp.timestamp() == 0:
        # Epoch 0 pins the retry fingerprint of producers with no provider time (relay, webhook,
        # automation); the turn records local time, as main's arrival-stamped event did.
        timestamp = datetime.now()
    event = MessageEvent(text=payload['text'], source=source, timestamp=timestamp,
                        message_type=MessageType(envelope.get('message_type', 'text')),
                        media_urls=restore_native_media(envelope.get('media', [])),
                        **deepcopy(envelope['event']))
    from gateway.session_moa_turn import restore_moa_turn
    restore_moa_turn(envelope, event)
    if 'webhook_delivery' in envelope:
        # Only the validated target names the committed destination carries, never its extras.
        event.set_webhook_delivery_platforms((envelope.get('webhook_delivery') or {}).get('deliver'))
    if source.platform.value == 'webhook':
        event.allow_gateway_control = False  # a row an earlier build committed stores the flag on
    if 'automation' in envelope:
        event.internal = True
        # A producer's text is never a gateway command. The row keeps no flag; admission already
        # refused command-shaped text from producers that left it on.
        event.allow_gateway_control = False
        if envelope['automation'].get('heartbeat'):
            event._heartbeat_session_id = envelope['automation']['heartbeat']
        event._borrowed_sender = bool(envelope['automation'].get('borrowed_sender'))
        event.metadata = {'gateway_session_key': envelope['route'],
                          'gateway_session_id': envelope['automation']['owner']}
        from gateway.session_automation import automation_display_metadata, automation_notification_metadata
        event.metadata.update(automation_notification_metadata(envelope['automation']))
        event.metadata.update(automation_display_metadata(envelope['automation']))
        from gateway.session_automation import restore_origin
        restore_origin(event, envelope['automation'])
    event._restored_native_input = not event.internal and not event.inherit_channel_pin
    if inbound_id := envelope.get('durable_inbound_id'):
        event.metadata['_hermes_durable_inbound_id'] = inbound_id
    for member in deepcopy(envelope.get('input_members', [])):
        member['media_urls'] = [event.media_urls[index] for index in member.pop('media_indices')]
        event.input_members.append(member)
    return event


async def check_native_route(runner, payload, session_id, available_source, adapter):
    """Read-only preflight: route/auth rejection must never consume a queued row."""
    if 'automation' in payload['native_text_v1']:
        from gateway.session_automation import check_automation_route
        return check_automation_route(runner, payload, session_id, available_source, adapter)
    event = restore_native(payload, runner)
    # Validate the stored sender without recapturing files or trusting the binding caller.
    provenance = payload['native_text_v1'].get('provenance')
    async with _role_checked_scopes(runner, event.source, provenance) as fresh_roles:
        _validate_native(runner, event, provenance, fresh_roles)
    route = payload['native_text_v1']['route']
    store = runner.session_store
    if (store._generate_session_key(event.source) != route
            or store._generate_session_key(available_source) != route):
        raise AuthorityRefusal('admission_conflict')
    entry = store.lookup_by_session_key(route)
    if entry is None or entry.session_id != session_id:
        raise AuthorityRefusal('admission_conflict')
    if adapter is None or runner._adapter_for_source(event.source) is not adapter:
        raise AuthorityRefusal('not_found')
    if event.source.platform.value == 'webhook':
        from gateway.platforms.webhook_delivery import route_digest, validate_destination
        envelope = payload['native_text_v1']
        validate_destination(envelope.get('webhook_delivery'))
        if envelope.get('webhook_route') != route_digest(adapter, event.source.chat_id):
            raise AuthorityRefusal('admission_conflict')
    return event.source, route
