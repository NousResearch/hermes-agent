"""An explicit browser tab switch from the Desktop HUD, answered inside its admitted turn without a model request.

Eligibility is the admission's committed ``surface_v1`` (``surface: hud``), typed and spoken alike, never the wording
of a prompt. Ordinary chat, live-voice hand-offs, spoken asides, barge-ins, batches and turns that carry anything but
the user's words never get here; nor do managed workers, where nothing binds this scope. The turn keeps its place in
the queue, its approval card, its Stop and its two transcript rows. Only ``agent.run_conversation`` is skipped, and
only once ``tools/computer_use/tab_switch.py`` answered.
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

logger = logging.getLogger(__name__)

_PLAIN_FIELDS = {'text', 'surface_v1', 'local_operator_v1'}
# What Desktop's client says about itself on every send, not part of the words.
_CLIENT_ONLY = {'cli_turn_v1': {'clarify_batch': True}}
# Emptied by the first turn that reads it: a follow-up run inside the same admission must not find the words again.
_words: ContextVar[list[str]] = ContextVar('hud_tab_words')


@contextmanager
def hud_words_scope(row):
    """Bind the claimed admission's words when they are nothing but one HUD turn's."""
    payload = row['payload']
    text, surface = payload.get('text'), payload.get('surface_v1') or {}
    plain = (isinstance(text, str) and surface.get('surface') == 'hud'
             and not surface.get('voice_aside') and not surface.get('interrupted') and not row.get('batch_ids')
             and not any(value and value != _CLIENT_ONLY.get(key) for key, value in payload.items() if key not in _PLAIN_FIELDS))
    token = _words.set([text] if plain else [])
    try:
        yield
    finally:
        _words.reset(token)


def hud_tab_result(agent: Any, history: list[dict], kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """The turn's result when a tab switch answered it, else None: the caller runs the agent as if this did not exist.
    Called on the turn's own thread, where the approval notifier and session scope are already bound."""
    waiting = _words.get([])
    if not waiting:
        return None
    text = waiting.pop()
    from gateway.session_surface import surface_turn_note
    from tools.computer_use.tab_switch import bound, parse
    command = parse(text)
    if command is None or agent._interrupt_requested or not _may_use_computer(agent):
        return None
    target = bound(agent.session_id, kwargs.get('task_id'))
    if not target:
        return None
    if agent._gateway_turn_context_notes != surface_turn_note(agent):
        return None  # the model has to be told something else on this turn
    return _answer(agent, command, target, text, history, kwargs)


def _may_use_computer(agent: Any) -> bool:
    """Whether this turn's agent has computer_use at all. A window bound earlier proves nothing: it outlives the
    settings change that turned the tool off."""
    from agent.tool_executor import _tool_search_scoped_names
    from session_rules.tool_call_entries import TOOL_CALL_NAME
    from tools.context import hosted_tool_refusal
    direct = agent.valid_tool_names or ()
    offered = 'computer_use' in direct or (
        TOOL_CALL_NAME in direct and 'computer_use' in _tool_search_scoped_names(agent))
    return offered and not hosted_tool_refusal('computer_use')


def _computer_use_call(agent: Any, task_id: str | None, args: dict[str, Any], execute: Any) -> Any:
    """*execute* as one computer_use call of this agent, through the executor every model call takes: request and
    execution middleware, ``pre_tool_call`` once, ``approvals.tools``, guardrails, then *execute* at most once with
    the arguments they let through. A refusal is the returned text, and *execute* never ran."""
    from agent.tool_executor import _run_agent_tool_execution_middleware, _ToolCallRef
    ref, started = _ToolCallRef('computer_use', args, task_id or '', f'hud-tab-{uuid.uuid4().hex}', []), time.monotonic()
    # ``begin_execution`` drops the tool card and checkpoint: the transcript has no such call to attach them to.
    managed = _run_agent_tool_execution_middleware(
        agent, **ref.middleware_kwargs(), execute=execute, begin_execution=lambda _announce=None: None)
    ref.args = managed.args
    if not managed.blocked:  # a blocked call was already reported to post_tool_call
        ref.emit_post(agent, managed.result, duration_ms=int((time.monotonic() - started) * 1000))
    return managed.result


def _answer(agent: Any, command: Any, target: dict[str, Any], text: str, history: list[dict],
            kwargs: dict[str, Any]) -> dict[str, Any] | None:
    from agent.agent_init_session import agent_interface
    from agent.message_metadata import begin_turn_token
    from agent.turn_context import _bind_interrupt_scope
    from agent.turn_facade import _close_turn
    from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease, _committed_lease_expiry
    from agent.turn_finalizer import _settle_leftover_steer
    from process_identity import holder_namespace_token
    from tools.computer_use.tab_switch import TabSwitch
    store = agent_interface(agent)
    if store is None:
        return None
    holder = f'pid={os.getpid()}{holder_namespace_token()}:turn=hud-tab-{uuid.uuid4().hex[:8]}:platform={agent.platform}'
    session_id, asked_at = agent.session_id, time.time()
    if not store.coordination.try_acquire_turn_lease(session_id=session_id, holder=holder, ttl_seconds=LEASE_TTL_SECONDS):
        return None  # another process is mid-turn here: the ordinary turn waits for it
    # From here the ordinary turn's lease: renewed while the approval card waits, and lost ownership ends the turn.
    lease = DurableTurnLease(agent, getattr(agent, '_session_db', None), session_id, holder, persistence=store,
                             expires_at=_committed_lease_expiry(store, session_id, holder, asked_at))
    agent._active_session_turn_lease_holder, agent._active_session_turn_lease_ttl_seconds = holder, LEASE_TTL_SECONDS
    try:
        lease.build_threads()
        lease.start()
        agent._touch_activity("browser tab switch")
        _bind_interrupt_scope(agent)  # Stop also ends a wait on the approval card
        # Hooks and guardrails see a turn of its own, not the previous one's id and counters.
        agent._current_turn_id, agent._current_api_request_id = f'{session_id}:hud-tab:{uuid.uuid4().hex[:8]}', ''
        agent._tool_guardrails.reset_for_turn()
        agent._turn_tools_disabled = kwargs.get('tools_disabled', False)  # nor by an earlier request's tool_choice: none
        reply = TabSwitch(command, target, session_id, kwargs.get('task_id'),
                          halted=lambda: bool(agent._interrupt_requested or agent._pending_steer or not lease.is_owned()),
                          call=partial(_computer_use_call, agent, kwargs.get('task_id'))).run()
        if reply is None:
            return None
        interrupted = bool(agent._interrupt_requested or not lease.is_owned())
        messages = [*history, _user_row(text, kwargs), {'role': 'assistant', 'content': reply}]
        # This turn's own values: the last agent turn left its time and message id here, and they win over the row's.
        begin_turn_token(agent)
        agent._persist_user_message_idx, agent._persist_user_message_override = len(history), None
        agent._persist_user_message_timestamp = kwargs.get('persist_user_timestamp')
        agent._persist_user_message_platform_id = kwargs.get('persist_user_platform_id')
        saved = agent._persist_session(messages, history)
        result = {'final_response': reply, 'messages': messages, 'api_calls': 0, 'completed': not interrupted,
                  'interrupted': interrupted, 'failed': False, 'turn_exit_reason': 'hud_tab_switch'}
        if saved is False:
            result['warning'] = 'This tab switch could not be saved to the chat.'
        _settle_leftover_steer(agent, result)
        return result
    finally:
        _close_turn(agent, lease, admitted=True)


def _user_row(text: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    row = {'role': 'user', 'content': text}
    for field, key in (('display_metadata', 'persist_user_display_metadata'), ('platform_message_id', 'persist_user_platform_id'),
                       ('timestamp', 'persist_user_timestamp'), ('message_uid', 'persist_user_message_uid')):
        if kwargs.get(key) is not None:
            row[field] = kwargs[key]
    return row
