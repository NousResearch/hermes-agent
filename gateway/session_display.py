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
    if bound is None or event is None or getattr(event, 'message_id', None) != bound[0]:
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
