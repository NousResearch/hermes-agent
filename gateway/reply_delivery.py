"""Apply a LOCAL turn's authoritative delivery verdict to its hold-owned rows."""
import asyncio
import json
import logging

logger = logging.getLogger(__name__)


async def settle_local_reply_for_runner(runner, result: dict, silent: bool) -> None:
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is not None:
        await asyncio.to_thread(settle_local_reply, authority.persistence, result, silent)
        from gateway.session_results import execution_result
        captured = execution_result.get()
        if captured is not None and isinstance(captured.get('result'), dict):
            captured['result']['silenced'] = result['silenced']
            if result['silenced']:
                captured['result'].update(final_response='', pre_transform_response=None)


def managed_reply_kwargs(frame: dict) -> dict:
    """Trusted, validated bootstrap provenance, never an in-band prompt marker."""
    turn = json.loads(frame['policy'].get('request_json') or '{}').get('turn_v1') or {}
    kind = turn.get('automation_kind')
    if not kind:
        return {}
    from agent.completion_notices.rendering import HEARTBEAT_DISPLAY_KIND
    if kind == HEARTBEAT_DISPLAY_KIND:
        from session_rules.display_kinds import notice_presentation
        return {
            'hold_silence_reply': True,
            'persist_user_display_kind': kind,
            'persist_user_display_metadata': notice_presentation({'reply_expected': False}),
        }
    return {'hold_silence_reply': True, 'persist_user_display_kind': kind}


def with_work_verdict(result, turn_ctx):
    """*result* carrying the producer's success (``work_succeeded``), unless a person spoke into the turn: then
    its answer is theirs too, and a tag with a note is shown. Every accepted steer, redirect or folded message
    clears the running event's origin (``clear_turn_origin``), and none is accepted once ``worker_completed``
    marked the claim, so this one read after it is final for the live reply and the stored one alike."""
    from gateway.session_context import bound_turn_origin
    if (isinstance(result, dict) and (turn_ctx.persist_user_display_metadata or {}).get('work_succeeded') is True
            and bound_turn_origin() is not None):
        result['work_succeeded'] = True
    return result


async def settle_stale_local_reply(runner, result, kind, expected):
    await settle_local_reply_for_runner(runner, result, local_silence_verdict(result, kind, expected))


async def settle_queued_local_reply(runner, context, result, text, original, candidate):
    from gateway.response_filters import is_intentional_silence_response, strip_trailing_silence_marker
    silent = local_silence_verdict(result, context.persist_user_display_kind, context.reply_expected, candidate=candidate)
    if silent:
        text = ''
    elif not text:
        from gateway.run import _normalize_empty_agent_response
        text = _normalize_empty_agent_response(result, '', history_len=0)
    await settle_local_reply_for_runner(runner, result, silent)
    # LocalSessionAdapter.send only acknowledges. Keep the released text for the actual
    # handoff: if the follow-up is discarded, the opener still owns message.complete.
    if result.get('silence_turn_id') and not silent and not result.get('response_previewed'):
        if not is_intentional_silence_response(text):
            context.queued_held_reply = strip_trailing_silence_marker(text)
    if isinstance(original, dict):
        original['silenced'] = silent
        if silent:
            original.update(final_response='', pre_transform_response=None)
        elif runner._silence_allowed_for_source(
            context.source, context.persist_user_display_kind, context.reply_expected, result,
        ):
            original['final_response'] = strip_trailing_silence_marker(original.get('final_response'))
    return silent, text


def local_silence_verdict(result: dict, kind, expected, *, candidate: bool | None = None) -> bool:
    """A settled verdict is immutable; only successful eligible turns can become silent. A tag with a note
    (``[SILENT] nothing new``) counts only when the producer reported success for every result the turn is
    about (``completion_succeeded``): a note on failed or unknown work is what the user has to read."""
    from gateway.response_filters import is_intentional_silence_agent_result, is_silent_task_result, silence_allowed
    from session_rules.display_kinds import PRODUCER_NOTICE_DISPLAY_KINDS
    if type(result.get('silenced')) is bool:
        return result['silenced']
    if (kind in PRODUCER_NOTICE_DISPLAY_KINDS and result.get('work_succeeded') is True
            and is_silent_task_result(result, result.get('final_response'))):
        return True
    eligible = silence_allowed(kind, expected) if candidate is None else candidate
    return (eligible
            and not any(result.get(key) for key in ('failed', 'partial', 'interrupted', 'error'))
            and is_intentional_silence_agent_result(result, result.get('final_response') or ''))


def settle_managed_reply(store, result: dict, automation_kind: str | None, *, session_id: str,
                         work_succeeded: bool = False) -> str:
    """The managed sibling bypasses TurnRunner, but uses the same final marker policy."""
    from agent.completion_notices.rendering import HEARTBEAT_DISPLAY_KIND
    from gateway.response_filters import strip_trailing_silence_marker
    expected = False if automation_kind == HEARTBEAT_DISPLAY_KIND else None
    silent = local_silence_verdict({**result, 'work_succeeded': work_succeeded}, automation_kind, expected)
    text = '' if silent else strip_trailing_silence_marker(result.get('final_response') or '')
    settle_local_reply(store, result, silent, session_id=session_id)
    result['final_response'] = text
    return text


def settle_local_reply(store, result: dict, silent: bool, *, session_id: str | None = None) -> None:
    """Presentation failure leaves rows held, not a failed turn or a fail-open answer."""
    silent = result.setdefault('silenced', bool(silent))
    if silent:
        result.update(final_response='', pre_transform_response=None)
    turn_id = result.get('silence_turn_id')
    if not isinstance(turn_id, str):
        return
    try:
        target = session_id or result['session_id']
        segments = store.lineage.lineage(target) or (target,)
        settled = [store.messages.settle_reply_visibility(segment, None, turn_id=turn_id, hidden=silent)
                   for segment in segments]
    except Exception:  # health: allow BLE001 -- delivery survives storage failure; the durable receipt retries it
        logger.warning('Could not settle LOCAL reply visibility; leaving the hold pending', exc_info=True)
        return
    if not any(settled):
        logger.warning('LOCAL reply visibility not settled; leaving the hold pending')
        return
    for row in result.get('messages', []):
        metadata = row.get('display_metadata') or {}
        if metadata.get('pending_silence_turn') == turn_id:
            if not silent:
                row.pop('display_kind', None)
            metadata.pop('pending_silence_turn', None)
            metadata['settled_silence_turn'] = turn_id
            row['display_metadata'] = metadata


def reconcile_local_replies(store, session_id: str) -> None:
    """Retry pending presentation from terminal admission evidence, including restart/timeout.

    Started/unknown admissions have no final disposition yet and stay held until their
    existing resolution commits. Redactor-owned rows have no marker and are never touched.
    """
    try:
        owners = {owner for segment in (store.lineage.lineage(session_id) or (session_id,))
                  for owner in store.messages.pending_reply_holds(segment)}
        for turn_id, admission_id in owners:
            if not admission_id:
                continue
            record = store.admissions.get(admission_id=admission_id)
            if record is None or record.status != 'terminal':
                continue
            saved = store.admissions.settled_result(admission_id=admission_id)
            value = ((saved.result if saved else None) or {}).get('result') or {}
            silent = record.outcome == 'completed' and value.get('silenced') is True
            settle_local_reply(store, {'session_id': session_id, 'silence_turn_id': turn_id}, silent)
    except Exception:  # health: allow BLE001 -- a history read must not fail because presentation repair is unavailable
        logger.warning('Could not reconcile LOCAL reply visibility; keeping pending rows hidden', exc_info=True)
