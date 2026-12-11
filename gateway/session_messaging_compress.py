"""A viewer's ``/compress`` on a messaging chat (attached or detached/handed-off), #144422.

Desktop, the TUI, and mobile send ``session.mutate`` ``compress`` for whatever session they show.
A LOCAL session prepares against its frozen policy (``gateway.local_policy.v1:<session id>``); a
messaging chat (Telegram, Discord, ..., including one detached from its chat after ``/new`` or
``/handoff``) has no frozen policy, so that path refused it with ``runtime_coordination_required``.

This routes a viewer's ``compress`` on a messaging mount through the chat's own manual compression
pipeline (``_run_manual_compression_outcome``) under the profile's runtime scope, fenced by the
mount's revision/generation and mutation receipt (``prepare_chat_pick`` / ``commit_chat_pick``) so
exact retries replay their stored receipt instead of compressing a second time.
"""
import asyncio
import logging
from contextlib import nullcontext

from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)
_COUNTABLE_ROLES = frozenset({'user', 'assistant', 'tool'})


def is_chat_compress(live, operation) -> bool:
    """Whether *operation* is a viewer ``compress`` targeting a live messaging mount (attached or detached)."""
    from gateway.config import Platform
    return (operation == 'compress'
            and live is not None
            and live.source is not None
            and live.source.platform != Platform.LOCAL)


def _countable_messages(history) -> list:
    return [m for m in (history or ()) if m.get('role') in _COUNTABLE_ROLES]


async def _lookup_session_entry(authority, runner, owner, live):
    """Read-only lookup of *live*'s current session entry (never triggers idle-reset or session:start)."""
    from gateway.session_detached import detached_entry, detached_route_of
    if detached_route_of(live.source):
        entry = detached_entry(runner.session_store, live.source)
    else:
        entry = await runner.async_session_store.lookup_by_session_key(live.route)
    if entry is None or authority.logical_owner(entry.session_id) != owner.session_id:
        raise AuthorityRefusal('stale_generation')
    return entry


async def apply_chat_compress(authority, ref, owner, live, params, *, principal_id, commit_lock=None):
    """Run ``/compress`` on the messaging chat *live* mounted on *owner* (caller authorized control
    and holds ``claim_gate``). Fences and receipts are keyed on *owner* (the mount ``session.resume``
    handed the viewer), matching ``apply_chat_pick``."""
    from agent.conversation_compression_manual import MIN_MESSAGES
    from agent.i18n import t
    from agent.model_metadata import estimate_request_tokens_rough
    from gateway.run import _async_profile_runtime_scope
    from gateway.session_mutation_compress import compress_request
    from gateway.session_persistence import authority_persistence
    from gateway.slash_commands_session import TranscriptReadError
    from hermes_cli.partial_compress import summarize_compress_preview
    from persistence.authority.runtime import (
        ChatPickParams, SessionRuntimeState, chat_pick_key, parse_mutation)

    operation, payload = params['operation'], params['payload']
    parse_mutation(operation, payload)
    request = compress_request(payload)
    pick = ChatPickParams(
        request_id=params['request_id'],
        operation=operation,
        payload=payload,
        expected_revision=params['expected_revision'],
        expected_generation=params.get('expected_generation'),
    )
    key, digest = chat_pick_key(principal_id, owner.session_id, pick)
    persistence = authority_persistence(authority)
    runtime = persistence.runtime
    fenced = dict(key=key, digest=digest, session_id=owner.session_id, params=pick)
    row = await asyncio.to_thread(runtime.prepare_chat_pick, authority.epoch, **fenced)
    if not isinstance(row, SessionRuntimeState):
        return row  # exact retry's stored receipt

    runner = authority.runner

    def _result(status: str, *, before_id: str, after_id: str, count: int, lines: list[str]) -> dict:
        return {
            'session_id': ref.session_id,
            'operation': operation,
            'status': status,
            'target_session_id': after_id,
            'previous_target_session_id': before_id,
            'revision': row.revision,
            'execution_generation': row.generation,
            'message_count': count,
            'lines': lines,
        }

    async with _async_profile_runtime_scope(persistence.scope.profile_dir):
        if request.preview:
            session_entry = await _lookup_session_entry(authority, runner, owner, live)
            try:
                history = await runner.async_session_store.load_transcript(session_entry.session_id)
            except TranscriptReadError as exc:
                raise AuthorityRefusal('storage_unavailable', detail=str(exc)) from exc
            messages = _countable_messages(history)
            report = summarize_compress_preview(
                messages, request.partial, request.keep_last, request.focus_topic,
                estimate_request_tokens_rough(messages),
            )
            return {
                'session_id': ref.session_id,
                'operation': operation,
                'status': 'preview',
                'lines': report['lines'],
                'head_count': report['head_count'],
                'tail_count': report['tail_count'],
                'message_count': report['total'],
            }

        # Hold commit_lock across the busy check, compression write, and fenced receipt commit so a
        # concurrent model/reasoning pick cannot bump runtime_revision mid-compression.
        async with commit_lock or nullcontext():
            row = await asyncio.to_thread(runtime.prepare_chat_pick, authority.epoch, **fenced)
            if not isinstance(row, SessionRuntimeState):
                return row  # exact retry's stored receipt
            session_entry = await _lookup_session_entry(authority, runner, owner, live)
            if runner._is_session_running(session_entry.session_key):
                raise AuthorityRefusal('session_busy')
            before_id = session_entry.session_id
            try:
                history = await runner.async_session_store.load_transcript(before_id)
            except TranscriptReadError as exc:
                raise AuthorityRefusal('storage_unavailable', detail=str(exc)) from exc

            messages = _countable_messages(history)
            if not history or len(history) < MIN_MESSAGES:
                return _result('noop', before_id=before_id, after_id=before_id,
                               count=len(messages), lines=[t('gateway.compress.not_enough')])

            try:
                outcome = await runner._run_manual_compression_outcome(
                    live.source, session_entry, history, request)
            except AuthorityRefusal:
                raise
            except Exception as exc:
                logger.warning('Viewer /compress on messaging chat %s failed: %s', before_id, exc, exc_info=True)
                raise AuthorityRefusal('compression_failed', detail=str(exc)) from exc

            after_id = session_entry.session_id
            lines = [line for line in outcome.text.splitlines() if line] or [outcome.text]
            if outcome.status in {'no_provider', 'failed'}:
                raise AuthorityRefusal('compression_failed', detail=lines[0])
            if outcome.status != 'compressed':
                return _result('noop', before_id=before_id, after_id=after_id,
                               count=len(messages), lines=lines)

            after_count = outcome.message_count if outcome.message_count is not None else len(messages)
            result = _result('compressed', before_id=before_id, after_id=after_id,
                             count=after_count, lines=lines)
            committed = await asyncio.to_thread(runtime.commit_chat_pick, authority.epoch, **fenced, result=result)
            live.event_stream.publish(owner.session_id, committed, event_type='session.updated')
            return committed
