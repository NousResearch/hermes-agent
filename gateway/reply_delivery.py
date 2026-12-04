"""Apply a LOCAL turn's authoritative delivery verdict to its held row."""
import asyncio
import json


async def settle_local_reply_for_runner(runner, result: dict, silent: bool) -> None:
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is not None:
        await asyncio.to_thread(settle_local_reply, authority.persistence, result, silent)


def managed_reply_kwargs(frame: dict) -> dict:
    """Trusted, validated bootstrap provenance, never an in-band prompt marker."""
    turn = json.loads(frame['policy'].get('request_json') or '{}').get('turn_v1') or {}
    kind = turn.get('automation_kind')
    return {'hold_silence_reply': True, 'persist_user_display_kind': kind} if kind else {}


def settle_managed_reply(store, result: dict, frame: dict, *, session_id: str) -> str:
    """The managed sibling bypasses TurnRunner, but uses the same final marker policy."""
    from gateway.response_filters import is_intentional_silence_agent_result, silence_allowed, strip_trailing_silence_marker
    kwargs = managed_reply_kwargs(frame)
    text = result.get('final_response') or ''
    silent = (silence_allowed(kwargs.get('persist_user_display_kind'), None)
              and is_intentional_silence_agent_result(result, text)
              and not any(result.get(key) for key in ('failed', 'partial', 'interrupted', 'error')))
    settle_local_reply(store, result, silent, session_id=session_id)
    if silent:
        result.update(final_response='', pre_transform_response=None)
        return ''
    return strip_trailing_silence_marker(text)


def settle_local_reply(store, result: dict, silent: bool, *, session_id: str | None = None) -> None:
    """Settle the exact pending tail without changing the model-facing transcript."""
    result["silenced"] = bool(silent)
    row_id, turn_id = result.get("silence_row_id"), result.get("silence_turn_id")
    if type(row_id) is not int or not isinstance(turn_id, str):
        return
    if not store.messages.settle_reply_visibility(session_id or result["session_id"], row_id, turn_id=turn_id, hidden=silent):
        raise RuntimeError("The held reply's row changed before its visibility could be settled.")
    for row in result.get("messages", []):
        if row.get("_row_id") == row_id:
            if not silent:
                row.pop("display_kind", None)
            metadata = row.get("display_metadata") or {}
            metadata.pop("pending_silence_turn", None)
            metadata['settled_silence_turn'] = turn_id
            row["display_metadata"] = metadata
