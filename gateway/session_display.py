"""Per-turn client presentation (hidden widget intents, large-paste title preview) through canonical admission.

The Desktop composer types some sends ``display_kind="hidden"`` (goal control, inline-preview decisions,
first-run kickoffs): model-facing text no client may render as a user bubble. A large paste carries a
``title_preview`` that only the session titler reads. Both are facts about ONE admitted turn, committed with
the admission row as ``display_v1`` so a retry, a queued drain or a managed child applies exactly what
was admitted, and bound to that admission's own event, never to a later turn on the same task.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import json

from persistence.core.errors import AuthorityRefusal
from session_rules.automation import automation_descriptor
from session_rules.machinery_kind import HIDDEN_DISPLAY_KIND, PLUGIN_NOTICE_METADATA_KEY
from session_rules.turns import describe_skill_invocation

HIDDEN = HIDDEN_DISPLAY_KIND
# First element of the identity a plugin's FIFO admission carries (gateway/run_plugin_injection.py).
PLUGIN_PRODUCER = 'plugin'
# Host-private opt-in on a plugin's injected event (``inject_message(display_kind="hidden")``): never a client
# field, read only from an internal event the host built.
PLUGIN_DISPLAY_METADATA = 'hermes_plugin_display_kind'
_TITLE_PREVIEW_LIMIT = 1000
_SUBMIT_FIELDS = ('display_kind', 'title_preview', 'reply_to')
_display_turn: ContextVar[tuple | None] = ContextVar('display_turn', default=None)
_submission_turn: ContextVar[tuple | None] = ContextVar('submission_turn', default=None)


def submit_display_fields(params):
    """The raw per-turn presentation fields of a ``prompt.submit`` request, forwarded to admission."""
    return {key: params[key] for key in _SUBMIT_FIELDS if key in params}


def admit_display(params):
    """Wire ``display_kind`` / ``title_preview`` -> committed ``display_v1`` (``{}`` when absent).

    Only ``hidden`` is a client-authorable kind; anything else is refused rather than rendered,
    so a typo can never turn machine text into a visible user row."""
    kind, preview = params.get('display_kind'), params.get('title_preview')
    if kind is not None and kind != HIDDEN:
        raise AuthorityRefusal('invalid_params')
    if preview is not None and not isinstance(preview, str):
        raise AuthorityRefusal('invalid_params')
    committed = {}
    if kind:
        committed['kind'] = HIDDEN
    if preview and preview.strip():
        committed['title_preview'] = preview[:_TITLE_PREVIEW_LIMIT]
    if params.get('reply_to') is not None:
        from agent.reply_quote import normalize_reply_to
        reply_to = normalize_reply_to(params.get('reply_to'))
        if reply_to is None:
            raise AuthorityRefusal('invalid_params')
        committed['reply_to'] = reply_to
    return {'display_v1': committed} if committed else {}


def restore_display(committed):
    """A committed ``display_v1`` arriving across a process boundary (managed worker), re-checked by the
    admission validator: only an object admission itself could have committed is accepted."""
    if not isinstance(committed, dict) or not committed or set(committed) - {'kind', 'title_preview', 'reply_to'}:
        raise AuthorityRefusal('invalid_params')
    wire = {'display_kind': committed.get('kind'), 'title_preview': committed.get('title_preview'),
            **({'reply_to': committed['reply_to']} if committed.get('reply_to') else {})}
    if admit_display(wire).get('display_v1') != committed:
        raise AuthorityRefusal('invalid_params')
    return committed


def plugin_identity(identity):
    """True when *identity* (a producer's admission identity, a JSON list) names the plugin producer."""
    try:
        parts = json.loads(identity) if isinstance(identity, str) else None
    except ValueError:
        return False
    return isinstance(parts, list) and parts[:1] == [PLUGIN_PRODUCER]


def plugin_notice_payload(payload):
    """True for an admitted plugin notice: a plugin producer's automation row whose top-level ``display_v1``
    is hidden. Derived from the committed row alone, so a Desktop composer's own hidden send (no automation
    descriptor) never qualifies."""
    return (payload.get('display_v1') or {}).get('kind') == HIDDEN and plugin_identity(
        automation_descriptor(payload).get('identity'))


def display_binding_id(row):
    """The event id ``admission_display`` matches for the row's turn, read from the copy its restorer uses:
    a native automation row's envelope event (``restore_native``), a local one's descriptor identity
    (``restore_local_automation``), every other input's admission id."""
    payload = row['payload']
    envelope = payload.get('native_text_v1') or {}
    if 'automation' in envelope:
        return envelope['event']['message_id']
    return automation_descriptor(payload).get('identity') or row['admission_id']


@contextmanager
def display_turn_scope(admission_id, committed, *, plugin_notice=False):
    token = _display_turn.set((admission_id, committed, plugin_notice) if committed else None)
    try:
        yield
    finally:
        _display_turn.reset(token)


@contextmanager
def submission_turn_scope(admission_id, submission_id, submission_ids=None):
    """Bind the client's ``submission_id`` (the admission's ``request_id``) to the admission's own event.

    The user row this turn persists carries it, so a client whose window closed before the submit ack
    came back can read the stored transcript and tell a send that landed from one that never did."""
    metadata = ({'submission_id': submission_ids[0], 'submission_ids': submission_ids}
                if submission_ids else {'submission_id': submission_id})
    token = _submission_turn.set((admission_id, metadata) if submission_id else None)
    try:
        yield
    finally:
        _submission_turn.reset(token)


def admission_submission(event):
    """``{'submission_id': ...}`` for the admission ``event`` executes, ``{}`` for any other event."""
    bound = _submission_turn.get()
    if bound is None or event is None:
        return {}
    if getattr(event, '_admission_id', None) != bound[0] and getattr(event, 'message_id', None) != bound[0]:
        return {}
    return dict(bound[1])


def admission_display(event):
    """The committed presentation of the admission ``event`` executes (its ``message_id`` is the
    admission id), ``{}`` for any other event: a follow-up on the same task never inherits it."""
    bound = _display_turn.get()
    if bound is None or event is None or getattr(event, 'message_id', None) != bound[0]:
        return {}
    return bound[1]


def admission_plugin_notice(event):
    """True when the admission ``event`` executes is a plugin notice (``plugin_notice_payload``): its user
    row carries the server-owned marker. False for any other event, as ``admission_display``."""
    bound = _display_turn.get()
    return bool(bound is not None and event is not None and getattr(event, 'message_id', None) == bound[0]
                and bound[2])


def worker_display_kwargs():
    """``run_conversation`` persistence kwargs of the managed child's single admitted turn."""
    bound = _display_turn.get()
    committed = bound[1] if bound is not None else {}
    metadata = {**({'title_preview': committed['title_preview']} if committed.get('title_preview') else {}),
                **({'reply_to': committed['reply_to']} if committed.get('reply_to') else {}),
                **({PLUGIN_NOTICE_METADATA_KEY: True} if bound is not None and bound[2] else {})}
    return {**({'persist_user_display_kind': HIDDEN} if committed.get('kind') == HIDDEN else {}),
            **({'persist_user_display_metadata': metadata} if metadata else {})}


_START_USER_TEXT_LIMIT = 65_536
_IMAGE_SUFFIXES = frozenset({'.avif', '.bmp', '.gif', '.heic', '.heif', '.jpeg', '.jpg', '.png', '.webp'})


def _attachment_ref_for_media(path: str, mime: str | None = None) -> str:
    from pathlib import Path
    from agent.context_references import format_reference_value
    is_image = (
        (isinstance(mime, str) and mime.lower().startswith('image/'))
        or (not mime and Path(path).suffix.lower() in _IMAGE_SUFFIXES)
    )
    prefix = '@image:' if is_image else '@file:'
    return f'{prefix}{format_reference_value(path)}'


def _attachment_ref_for_path(path: str) -> str:
    """A bare attachment path's ref by its own kind.

    The standalone gateway stages images and audio/video clips in one ``images`` list
    (``prompt_turn._admit_prompt_turn`` appends ``attached_media``), so a blanket ``'image/*'``
    label turns every clip into a broken ``@image:`` ref. ``agent.media_input``'s extension sets
    already drive the model-side split; use them here so clips stay files (their bubble renders a
    player) and images keep ``@image:``.
    """
    from pathlib import Path
    from agent.media_input import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
    is_clip = Path(path).suffix.lower() in (AUDIO_EXTENSIONS | VIDEO_EXTENSIONS)
    return _attachment_ref_for_media(path, None if is_clip else 'image/*')


def _media_refs_from_payload(payload: dict) -> list[str]:
    refs: list[str] = []
    seen: set[str] = set()

    def _add(raw_path: object, mime: object = None) -> None:
        if not isinstance(raw_path, str):
            return
        path = raw_path.strip()
        if not path or path in seen:
            return
        seen.add(path)
        refs.append(_attachment_ref_for_media(path, mime if isinstance(mime, str) else None))

    att = payload.get('attachments_v1')
    if isinstance(att, dict):
        media = att.get('media')
        raw_att_types = att.get('media_types')
        att_types: list[object] = raw_att_types if isinstance(raw_att_types, list) else []
        if isinstance(media, list):
            for idx, item in enumerate(media):
                mime = att_types[idx] if idx < len(att_types) else None
                _add(item.get('path') if isinstance(item, dict) else item, mime)

    native = payload.get('native_text_v1')
    if isinstance(native, dict):
        raw_event = native.get('event')
        event: dict[str, object] = raw_event if isinstance(raw_event, dict) else {}
        raw_native_types = event.get('media_types')
        native_types: list[object] = raw_native_types if isinstance(raw_native_types, list) else []
        media = native.get('media')
        if isinstance(media, list) and media:
            for idx, item in enumerate(media):
                mime = native_types[idx] if idx < len(native_types) else None
                _add(item.get('path') if isinstance(item, dict) else item, mime)
        else:
            media_urls = event.get('media_urls')
            if isinstance(media_urls, list):
                for idx, url in enumerate(media_urls):
                    mime = native_types[idx] if idx < len(native_types) else None
                    _add(url, mime)
    return refs


def _native_payload_needs_post_admission_enrichment(native: dict) -> bool:
    """True when ``_prepare_inbound_message_text`` rewrites a native messaging event after
    admission (voice transcription, reply quotes, shared-group sender labels, channel context).
    Inspects ``_snapshot_native``'s top-level keys (``message_type``, ``source``) as well as
    nested ``event`` fields so Desktop hydrates the canonical stored row at turn settle."""
    raw_event = native.get('event')
    event: dict[str, object] = raw_event if isinstance(raw_event, dict) else {}
    if event.get('reply_to_text') and event.get('reply_to_message_id'):
        return True
    if event.get('channel_context') or event.get('attachment_note'):
        return True
    if (native.get('message_type') or event.get('message_type')) in ('voice', 'audio', 'video'):
        return True
    media_types = event.get('media_types')
    if isinstance(media_types, list) and any(
        isinstance(mt, str) and (mt.startswith('audio/') or mt.startswith('video/'))
        for mt in media_types
    ):
        return True
    source = native.get('source') if isinstance(native.get('source'), dict) else event.get('source')
    if isinstance(source, dict):
        chat_type = str(source.get('chat_type') or '').strip().lower()
        if chat_type and chat_type not in ('dm', 'direct', 'private'):
            return True
    return False


def _projected_text(text: object) -> str:
    """A sent text as its bubble shows it: an expanded skill reads as its invocation."""
    text = text if isinstance(text, str) else ''
    projected = describe_skill_invocation(text, separator=' ')
    return projected if isinstance(projected, str) else text


def start_user_prompt_payload(row: dict) -> dict:
    """Public human-prompt fields for ``message.start`` so peer viewers (e.g. Desktop watching a
    session while Mobile sends into it) render the user's message and attachments live without
    waiting for a full transcript reload. Empty for automation or hidden turns."""
    payload = row.get('payload')
    if not isinstance(payload, dict):
        return {}
    if payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation'):
        return {}
    if (payload.get('display_v1') or {}).get('kind') == HIDDEN:
        return {}
    submission_ids = row.get('submission_ids')
    submission_id = (
        submission_ids[0]
        if isinstance(submission_ids, list) and submission_ids and isinstance(submission_ids[0], str)
        else row.get('request_id')
    )
    out: dict = {}
    if isinstance(submission_id, str) and submission_id:
        out['user_submission_id'] = submission_id
    # A deferred prompt re-reads its stored row at settle, but still names the person's words here:
    # without a prompt on screen the running reply reads as part of the turn before it.
    # A compiled queue batch joins every send into one stored row, so a viewer holding a bubble for
    # one of them must still hydrate (`_batch`).
    if row.get('batch_ids'):
        out['user_prompt_deferred'] = True
        out['user_prompt_batch'] = True
    # A quoted reply's ``display_v1.reply_to`` is persisted on the stored row and rendered as the
    # bubble's quote header, which the live start frame does not carry.
    display = payload.get('display_v1')
    if isinstance(display, dict) and display.get('reply_to'):
        out['user_prompt_deferred'] = True
    native = payload.get('native_text_v1')
    if isinstance(native, dict) and _native_payload_needs_post_admission_enrichment(native):
        out['user_prompt_deferred'] = True
        return out
    if row.get('batch_ids'):
        # The joined ``text`` can hold automation notices and labels ("[Internal notification, not
        # user input]"); ``goal_reply`` is only the words people sent, in order.
        text = '\n\n'.join(_projected_text(sent) for _, sent in row.get('goal_reply') or ())
    else:
        text = payload.get('text')
        if text is None:
            native_event = native.get('event') if isinstance(native, dict) else None
            text = native_event.get('text', '') if isinstance(native_event, dict) else ''
        text = _projected_text(text)
    refs = _media_refs_from_payload(payload)
    if not text.strip() and not refs:
        return out if out.get('user_prompt_deferred') else {}
    if len(text) > _START_USER_TEXT_LIMIT:
        out['user_prompt_deferred'] = True
        return out
    if text:
        out['user_text'] = text
    if refs:
        out['user_attachment_refs'] = refs
    return out


def tui_start_user_prompt_payload(
    text: object,
    images: list[str] | None,
    display_kind: str | None,
    display_metadata: dict | None,
) -> dict:
    """Same public human-prompt fields for standalone ``tui_gateway`` ``message.start`` frames."""
    if display_kind:
        return {}
    prompt_text = _projected_text(text)
    refs = [_attachment_ref_for_path(p) for p in (images or []) if isinstance(p, str) and p.strip()]
    if not prompt_text.strip() and not refs:
        return {}
    out: dict = {}
    sub_id = (display_metadata or {}).get('submission_id')
    if isinstance(sub_id, str) and sub_id:
        out['user_submission_id'] = sub_id
    # Quoted replies carry ``display_metadata.reply_to`` and the stored row renders it as the
    # bubble's quote header; the live frame does not, so hydrate on settle to match.
    if (display_metadata or {}).get('reply_to'):
        out['user_prompt_deferred'] = True
    if len(prompt_text) > _START_USER_TEXT_LIMIT:
        out['user_prompt_deferred'] = True
        return out
    if prompt_text:
        out['user_text'] = prompt_text
    if refs:
        out['user_attachment_refs'] = refs
    return out


def claim_start_fields(row: dict) -> dict:
    """The ``message.start`` payload fields for a claimed admission: automation card when present,
    else public human-prompt fields for peer viewers (empty for hidden turns)."""
    from gateway.session_automation import admission_display
    return admission_display(row.get('payload') or {}) or start_user_prompt_payload(row)
