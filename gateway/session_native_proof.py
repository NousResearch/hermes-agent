"""Host-owned native readiness/execution proof; copied contexts revoke on exit."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import logging
import threading
from gateway.session_envelope import restore_native
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NativeReplyReference:
    """Transport-resolved quote, not a saved-turn or peer-participation receipt."""
    message_id: str
    author_id: str
    text: str
    is_own_message: bool


def native_reply_reference(event):
    """Project only an adapter-resolved identity; never parse quoted authorship.

    Missing/deleted/unresolved replies carry no usable proposal. Text alone is
    insufficient, and this reference grants neither delegation nor memory access.
    """
    if (not all(isinstance(event.get(key), str) and event[key]
                for key in ('reply_to_message_id', 'reply_to_author_id', 'reply_to_text'))
            or type(event.get('reply_to_is_own_message')) is not bool):
        return None
    return NativeReplyReference(event['reply_to_message_id'], event['reply_to_author_id'],
                                event['reply_to_text'], event['reply_to_is_own_message'])


@dataclass(frozen=True)
class NativeAdmissionIdentity:
    """Host-only claimed FIFO identity; never accepted from message/model metadata."""
    session_id: str
    route: str
    source_json: str
    message_id: str
    text: str
    image_attachment: tuple[str, str, int] | None = None
    original_text: str | None = None
    transport_profile: str | None = None
    reply: NativeReplyReference | None = None
    admission_id: str | None = None
    admission_session_id: str | None = None
    own_reply_target: tuple[str, str] | None = None


def native_own_reply_target(event):
    """Transport-resolved bot/message identity, including an attachment-only reply."""
    ids = event.get("reply_to_author_id"), event.get("reply_to_message_id")
    if event.get("reply_to_is_own_message") is True and all(isinstance(i, str) and i for i in ids):
        return ids
    return None


_native_admission_identity = ContextVar('native_admission_identity', default=None)
_native_readiness_identity = ContextVar('native_readiness_identity', default=None)


def current_native_readiness():
    scope = _native_readiness_identity.get()
    return scope[0] if scope is not None else None


def register_native_readiness_release(callback):
    """Register rollback before returning from a readiness callback, even if a
    later callback suspends/cancels dispatch. False means the host revoked it."""
    scope = _native_readiness_identity.get()
    if scope is None:
        return False
    with scope[2]:
        if scope[0] is None:
            return False
        scope[1].append(callback)
        return True


async def prepare_native_readiness(authority, ref, row):
    """Reserve plugin capacity for this reauthorized FIFO head BEFORE claiming it.

    Separate from execution proof: this context cannot authorize a model/tool turn.
    Callback results are process-local, never serialized into the admission ledger.
    """
    from hermes_cli.lifecycle import ainvoke_hook, has_hook
    from gateway.session_ingress import _execution_scope
    envelope = row['payload']['native_text_v1']
    source = envelope['source']
    provenance = envelope.get('provenance')
    home = None
    if provenance is not None:
        from gateway.session_ingress_context import restore_provenance
        home = restore_provenance(authority.runner, restore_native(row['payload'], authority.runner).source, provenance)
    callbacks = []
    scope = [NativeAdmissionIdentity(authority.physical_target(ref), envelope['route'],
             json.dumps(source, sort_keys=True), str(envelope['event']['message_id'] or ''), row['payload']['text'],
             original_text=envelope['event'].get('original_text'),
             reply=native_reply_reference(envelope['event']), admission_id=row['admission_id'],
             admission_session_id=row['target_session_id']),
             callbacks, threading.Lock()]
    token = _native_readiness_identity.set(scope)
    try:
        with await _execution_scope(authority, home):
            if not has_hook('native_admission_ready'):
                return None, ()
            from hermes_cli.plugins import get_plugin_manager
            manager = get_plugin_manager()
            expected = manager.iter_hook_callbacks('native_admission_ready')
            results = await ainvoke_hook('native_admission_ready', session_id=row['target_session_id'])
            with scope[2]:
                scope[0] = None
            if (not results or len(results) != len(expected)
                    or manager.iter_hook_callbacks('native_admission_ready') != expected
                    or any(not isinstance(r, dict) or r.get('status') not in ('ready', 'busy') for r in results)):
                raise AuthorityRefusal('permission_denied', field='native_readiness')
            if any(r['status'] == 'busy' for r in results):
                release_native_readiness(callbacks)
                return False, ()
            return True, tuple(callbacks)
    except BaseException:
        with scope[2]:
            scope[0] = None
        release_native_readiness(callbacks)
        raise
    finally:
        with scope[2]:
            scope[0] = None
        _native_readiness_identity.reset(token)


def release_native_readiness(callbacks):
    for callback in callbacks:
        try:
            callback()
        except Exception:
            logger.warning('Native readiness reservation cleanup failed', exc_info=True)


def current_native_admission():
    """Exact native execution, propagated through the host's context-aware executor."""
    scope = _native_admission_identity.get()
    return scope[0] if scope is not None else None



@contextmanager
def bind_native_admission(authority, ref, row, event):
    """Expose only the reauthorized native envelope while its claimed turn runs."""
    envelope = row['payload'].get('native_text_v1')
    identity = None
    if envelope is not None and 'automation' not in envelope and not event.internal:
        from gateway.session_identity import transport_profile_of

        attachment = None
        media = envelope.get('media', ())
        if (len(media) == 1 and len(event.media_types) == 1
                and event.media_types[0].startswith('image')):
            item = media[0]
            attachment = (item['path'], item['sha256'], item['size'])
        identity = NativeAdmissionIdentity(
            authority.physical_target(ref), envelope['route'],
            json.dumps(envelope['source'], sort_keys=True), str(envelope['event']['message_id'] or ''),
            row['payload']['text'], image_attachment=attachment,
            original_text=envelope['event'].get('original_text'),
            transport_profile=transport_profile_of(event.source),
            reply=native_reply_reference(envelope['event']), admission_id=row['admission_id'],
            admission_session_id=row['target_session_id'],
            own_reply_target=native_own_reply_target(envelope['event']),
        )
    scope = [identity]
    token = _native_admission_identity.set(scope)
    try:
        yield
    finally:
        scope[0] = None
        _native_admission_identity.reset(token)
