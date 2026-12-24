"""Per-turn reply format, floating HUD and live voice carried through canonical admission.

A surface is a fact about ONE turn, never about the session: the same session alternates
between the app window, the HUD and a spoken delegation. It is committed with the admission
row and reaches the model as a note on the user message (api_content sidecar), so the
persisted user row stays the words the user typed and the frozen system prefix is untouched.

``client`` is the label the submitting connection announced (``client.capabilities``), stamped by
the owner, never sent on ``prompt.submit``. It is attribution only: no note, route or permission
reads it, so a client-only commit reaches the model exactly as no surface does.
"""
import asyncio
from contextlib import contextmanager

from gateway.session_client import client_problem, normalized_client
from gateway.session_context import _surface_turn
from persistence.authority.vocabulary import REPLY_SURFACES
from persistence.core.errors import AuthorityRefusal
from session_rules.voice_transcripts import VOICE_CONTEXT_LIMIT as _VOICE_CONTEXT_LIMIT

SURFACES = REPLY_SURFACES | {'hud', 'voice-live'}
_SUBMIT_FIELDS = ('surface', 'voice_context', 'interrupted', 'voice_turn', 'voice_aside', 'hud_origin')


def submit_surface_fields(params):
    """The raw per-turn surface fields of a ``prompt.submit`` request, forwarded to admission."""
    return {key: params[key] for key in _SUBMIT_FIELDS if key in params}


def admit_surface(params):
    """Wire ``surface`` / ``voice_context`` / ``interrupted`` / ``voice_turn`` and the owner-stamped
    ``client`` -> committed ``surface_v1`` (``{}`` when absent). ``voice_turn`` marks a spoken voice-mode
    turn: it runs on ``auxiliary.voice_chat``. ``hud_origin`` marks a live-voice delegation spoken in the HUD."""
    surface, context, interrupted, voice_turn, voice_aside, hud_origin = (params.get(key) for key in _SUBMIT_FIELDS)
    client = params.get('client')
    if surface is not None and surface not in SURFACES:
        raise AuthorityRefusal('invalid_params')
    # The spoken transcript only makes sense for a live-voice delegation; anywhere else it is
    # a client smuggling model input past the persisted row.
    if context is not None and (surface != 'voice-live' or not isinstance(context, str)):
        raise AuthorityRefusal('invalid_params')
    if any(flag is not None and type(flag) is not bool for flag in (interrupted, voice_turn, hud_origin)):
        raise AuthorityRefusal('invalid_params')
    if hud_origin and surface != 'voice-live':
        raise AuthorityRefusal('invalid_params')
    if client is not None and client_problem(client) is not None:
        raise AuthorityRefusal('invalid_params')
    from agent.voice_turn_route import parse_voice_aside
    try:
        aside_mode = parse_voice_aside(voice_aside)
    except ValueError:
        raise AuthorityRefusal('invalid_params') from None
    committed = {}
    if surface:
        committed['surface'] = surface
    if context:
        committed['voice_context'] = context[-_VOICE_CONTEXT_LIMIT:]  # keep the newest tail
    if interrupted:
        committed['interrupted'] = True
    if voice_turn:
        committed['voice_turn'] = True
    if aside_mode:
        # Words said aloud to a voice chat that become this turn (agent/voice_turn_route.py).
        committed['voice_aside'] = {'spoken': True, 'mode': aside_mode}
    if hud_origin:
        committed['hud_origin'] = True
    if client is not None:
        committed['client'] = normalized_client(client)
    return {'surface_v1': committed} if committed else {}


def restore_surface(committed):
    """A committed ``surface_v1`` arriving across a process boundary (managed worker), re-checked by
    the admission validator: only an object admission itself could have committed is accepted."""
    if (not isinstance(committed, dict) or not committed or set(committed) - {*_SUBMIT_FIELDS, 'client'}
            or admit_surface(committed).get('surface_v1', {}) != committed):
        raise AuthorityRefusal('invalid_params')
    return committed


def _hud_note(committed, valid_tool_names, deferred_tool_names):
    from agent.prompt_builder import hud_surface_note
    return hud_surface_note(valid_tool_names, deferred_tool_names)


def _voice_live_note(committed, valid_tool_names, deferred_tool_names):
    from speech.voice.live_policy import voice_live_turn_note
    return voice_live_turn_note(committed.get('voice_context') or '')


_SURFACE_NOTES = {'hud': _hud_note, 'voice-live': _voice_live_note}


def surface_note(committed, valid_tool_names=None, deferred_tool_names=frozenset()):
    """The model-bound note for a committed surface (``""`` for the plain app window): barge-in
    first, then the HUD read-the-window-below prior or the spoken-delegation contract."""
    notes = []
    if committed.get('interrupted'):
        from speech.synthesis.streaming import SPEECH_INTERRUPTED_NOTE
        notes.append(SPEECH_INTERRUPTED_NOTE)
    render = _SURFACE_NOTES.get(committed.get('surface'))
    if render is not None:
        notes.append(render(committed, valid_tool_names, deferred_tool_names))
    return '\n\n'.join(note for note in notes if note)


async def execution_surface_row(authority, ref, row):
    """Bot Chat keeps its own launch format, even for a terminal viewer. Project the row
    once before the in-process/worker split, without changing the admission or its client."""
    surface = row['payload'].get('surface_v1') or {}
    if surface.get('surface') not in REPLY_SURFACES:
        return row
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    if policy is None or policy.platform not in REPLY_SURFACES or policy.platform == surface['surface']:
        return row
    from gateway.session_local_migration import canonical_bot_chat
    if not await asyncio.to_thread(canonical_bot_chat, authority.persistence, ref.session_id):
        return row
    return dict(row, payload=dict(row['payload'], surface_v1=dict(surface, surface=policy.platform)))


@contextmanager
def surface_turn_scope(committed):
    token = _surface_turn.set(committed)
    try:
        yield
    finally:
        _surface_turn.reset(token)


def surface_voice_turn():
    """Whether the executing admission is a spoken voice turn (``auxiliary.voice_chat`` route)."""
    return bool((_surface_turn.get() or {}).get('voice_turn'))


def surface_turn_client():
    """A copy of the client label the executing admission was stamped with, or a steer/redirect's
    client override on the running turn event, or ``None``."""
    from gateway.session_context import bound_turn_client
    override = bound_turn_client()
    if override is not None:
        return dict(override)
    client = (_surface_turn.get() or {}).get('client')
    return dict(client) if client is not None else None


def agent_surface_note(committed, agent):
    """The note for a surface, gated on the tools this agent can call. The gateway and the TUI both
    build it here, so they count the same tools."""
    from agent.turn_surface_tools import pending_turn_tool_names
    direct = {*(getattr(agent, 'valid_tool_names', None) or ()), *pending_turn_tool_names(agent)}
    deferred = frozenset()
    from session_rules.tool_call_entries import TOOL_CALL_NAME
    if committed.get('surface') == 'hud' and TOOL_CALL_NAME in direct:
        # Tool search defers the desktop tools by default; they stay callable through tool_call.
        from agent.tool_executor import _tool_search_scoped_names
        deferred = _tool_search_scoped_names(agent)
    return surface_note(committed, direct, deferred)


def surface_turn_note(agent):
    """The executing admission's surface note, gated on the tools this agent actually has."""
    committed = _surface_turn.get()
    return agent_surface_note(committed, agent) if committed else ''


def restore_tools_and_note(agent, pin):
    """Restore the chat's saved tools, then write the armed surface note again if it changed: it was written
    from the tools this agent was built with, and may name one the saved array leaves waiting for compaction."""
    from agent.tool_snapshot import restore_agent_tool_prefix
    armed = surface_turn_note(agent)
    restore_agent_tool_prefix(agent, pin)
    if armed and (note := surface_turn_note(agent)) != armed:
        agent._gateway_turn_context_notes = agent._gateway_turn_context_notes.replace(armed, note).strip()


def arm_surface_turn(agent, notes=(), voice_turn=False, spoken_reply=False):
    """Project the executing admission's surface onto the agent's one-turn inputs, the same way in
    process and in a managed worker: the ``auxiliary.voice_chat`` marker, the spoken-reply marker
    (agent/voice_turn_route.py::voice_turn_note) and the must-deliver notes
    that ride the current user message (never the system prompt). Assigned unconditionally so a
    reused agent never replays a stale note or route."""
    # An attached viewer can change how a local reply is rendered, not the session's
    # platform or delivery policy; the Desktop's own tools join the turn in
    # session_policy.turn_surface_toolsets. A legacy submit returns to the launch format.
    surface = (_surface_turn.get() or {}).get('surface')
    launch = getattr(agent, 'platform', None)
    agent._reply_surface = None
    if launch in REPLY_SURFACES:
        # An explicit special turn already supplies its own note. Suppress even a
        # cold restore's automatic return to the launch interface for that turn.
        agent._reply_surface = '' if surface in _SURFACE_NOTES else surface or launch
    agent._voice_turn_pending = bool(voice_turn) or surface_voice_turn()
    # A live-voice delegation keeps the session's model but takes the voice reasoning.
    agent._voice_reasoning_only_pending = surface == 'voice-live'
    # The transcript the voice note carries, recorded on the user row (agent/turn_context.py).
    agent._voice_live_transcript = ((_surface_turn.get() or {}).get('voice_context') or '') if surface == 'voice-live' else ''
    # A client voice conversation (Desktop / TUI / CLI) speaks every reply it marks as a voice turn.
    agent._spoken_reply_pending = bool(spoken_reply) or surface_voice_turn()
    agent._voice_aside_pending = ((_surface_turn.get() or {}).get('voice_aside') or {}).get('mode')
    from agent.turn_surface_tools import mark_hud_turn
    mark_hud_turn(agent, surface == 'hud' or bool((_surface_turn.get() or {}).get('hud_origin')))  # before the note, which names what is direct
    agent._gateway_turn_context_notes = '\n\n'.join(
        note for note in (*notes, surface_turn_note(agent)) if note)
    # The executing admission's trusted source metadata (durable identity + tri-state
    # mode), assigned unconditionally like the markers above so a reused agent never binds an
    # earlier admission's record; ``None`` when this execution admitted no provenance.
    from gateway.session_admission_source import current_admission_source
    agent._admission_source = current_admission_source()
