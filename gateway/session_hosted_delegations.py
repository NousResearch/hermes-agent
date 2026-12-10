"""Bind a hosted follow-up to the original admission on this member's own store."""
import json

from gateway.owner_identity import same_owner
from persistence.core.errors import AuthorityRefusal


def origin_admission(store, session_id, owner, room_id, task_id, generation, *, thread_id=None):
    """A member session is shared by threads. Only the exact successful hosted attempt can lend its result."""
    if not isinstance(task_id, str) or type(generation) is not int or generation < 1:
        raise AuthorityRefusal('invalid_params')
    for row in store.admissions.list(session_id=session_id, pending_only=False):
        if (row.status != 'terminal' or row.outcome != 'completed' or not same_owner(row.principal_id, owner)
                or not row.request_id.startswith('hosted:')):
            continue
        identity, attempt = json.loads(row.request_id[len('hosted:'):])
        if (attempt == generation and identity['room_id'] == room_id and identity['task_id'] == task_id
                and (thread_id is None or identity['thread_id'] == thread_id)):
            return row.admission_id
    raise AuthorityRefusal('permission_denied')


def followup_prompt(store, session_id, owner, task, prompt, reference):
    """The signed/attested room task supplies a reference, never another session's transcript."""
    if reference is None:
        return prompt
    if not isinstance(reference, dict) or set(reference) != {'task_id', 'execution_generation', 'delegation_ids'}:
        raise AuthorityRefusal('invalid_params')
    from gateway.room_delegations import completion_context
    origin = origin_admission(store, session_id, owner, task.room_id, reference['task_id'],
                              reference['execution_generation'], thread_id=task.thread_id)
    result = completion_context(store, session_id=session_id, admission_id=origin,
                                delegation_ids=reference['delegation_ids'])
    return prompt + '\n\n' + result


def matches_hosted_payload(saved, expected, *, original):
    # Older accepted tasks have no marker. New ones receive it after public payload validation.
    if original and saved.get('room_delegation_tracking_v1') is True:
        expected = {**expected, 'room_delegation_tracking_v1': True}
    return saved == expected
