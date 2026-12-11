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

from persistence.core.errors import AuthorityRefusal


def is_chat_compress(live, operation) -> bool:
    """Whether *operation* is a viewer ``compress`` targeting a live messaging mount (attached or detached)."""
    from gateway.config import Platform
    return (operation == 'compress'
            and live is not None
            and live.source is not None
            and live.source.platform != Platform.LOCAL)


async def apply_chat_compress(authority, ref, owner, live, params, *, principal_id):
    """Run ``/compress`` on the messaging chat *live* mounted on *owner* (caller authorized control
    and holds ``claim_gate``). Fences and receipts are keyed on *owner* (the mount ``session.resume``
    handed the viewer), matching ``apply_chat_pick``."""
    from agent.conversation_compression_manual import MIN_MESSAGES
    from agent.model_metadata import estimate_request_tokens_rough
    from gateway.run import _async_profile_runtime_scope
    from gateway.session_mutation_compress import compress_request
    from gateway.session_persistence import authority_persistence
    from gateway.slash_commands_session import TranscriptReadError
    from agent.i18n import t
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
    runtime = authority_persistence(authority).runtime
    fenced = dict(key=key, digest=digest, session_id=owner.session_id, params=pick)
    row = await asyncio.to_thread(runtime.prepare_chat_pick, authority.epoch, **fenced)
    if not isinstance(row, SessionRuntimeState):
        return row  # exact retry's stored receipt

    runner = authority.runner
    profile_dir = authority_persistence(authority).scope.profile_dir
    async with _async_profile_runtime_scope(profile_dir):
        session_entry = await runner.async_session_store.get_or_create_session(live.source)
        before_id = session_entry.session_id
        try:
            history = await runner.async_session_store.load_transcript(before_id)
        except TranscriptReadError as exc:
            raise AuthorityRefusal('storage_unavailable', detail=str(exc)) from exc

        messages = [m for m in (history or ()) if m.get('role') in {'user', 'assistant', 'tool'}]
        if request.preview:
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

        if not history or len(history) < MIN_MESSAGES:
            return {
                'session_id': ref.session_id,
                'operation': operation,
                'status': 'noop',
                'target_session_id': before_id,
                'previous_target_session_id': before_id,
                'revision': row.revision,
                'execution_generation': row.generation,
                'message_count': len(messages),
                'lines': [t('gateway.compress.not_enough')],
            }

        if runner._is_session_running(session_entry.session_key):
            raise AuthorityRefusal('session_busy')

        outcome = await runner._run_manual_compression_outcome(
            live.source, session_entry, history, request)

        after_id = session_entry.session_id
        lines = [line for line in outcome.text.splitlines() if line] or [outcome.text]
        if outcome.status in {'no_provider', 'failed'}:
            raise AuthorityRefusal('compression_failed', detail=lines[0])
        if outcome.status != 'compressed':
            return {
                'session_id': ref.session_id,
                'operation': operation,
                'status': 'noop',
                'target_session_id': after_id,
                'previous_target_session_id': before_id,
                'revision': row.revision,
                'execution_generation': row.generation,
                'message_count': len(messages),
                'lines': lines,
            }

        after_history = await runner.async_session_store.load_transcript(after_id)
        after_count = len([m for m in (after_history or ()) if m.get('role') in {'user', 'assistant', 'tool'}])
        result = {
            'session_id': ref.session_id,
            'operation': operation,
            'status': 'compressed',
            'target_session_id': after_id,
            'previous_target_session_id': before_id,
            'revision': row.revision,
            'execution_generation': row.generation,
            'message_count': after_count,
            'lines': lines,
        }
        return await asyncio.to_thread(runtime.commit_chat_pick, authority.epoch, **fenced, result=result)
