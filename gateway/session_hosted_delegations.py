"""Bind a hosted follow-up to the original admission on this member's own store."""
from dataclasses import asdict
import json

from gateway.room_delegations import completion_context
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import DriverValidationError, HostedTaskIdentity
from session_rules.hosted_tasks import validate_room_followup


def hosted_request_id(task, generation):
    if type(generation) is not int or generation < 1:
        raise AuthorityRefusal('invalid_params')
    return 'hosted:' + json.dumps([asdict(task), generation], sort_keys=True, separators=(',', ':'))


def observation_task(room_id, params):
    try:
        return HostedTaskIdentity(room_id, params.get('task_id'), params.get('thread_id'), params.get('turn_id'))
    except DriverValidationError as exc:
        raise AuthorityRefusal('invalid_params') from exc


def completed_admission_id(row):
    if row is None or row.status != 'terminal' or row.outcome != 'completed':
        raise AuthorityRefusal('permission_denied')
    return row.admission_id


def followup_prompt(store, session_id, owner, task, prompt, reference):
    """The signed/attested room task supplies a reference, never another session's transcript."""
    if reference is None:
        return prompt
    try:
        reference = validate_room_followup(reference)
    except DriverValidationError as exc:
        raise AuthorityRefusal('invalid_params') from exc
    parent = observation_task(task.room_id, reference)
    if parent.thread_id != task.thread_id:
        raise AuthorityRefusal('permission_denied')
    row = store.admissions.find(principal_id=owner, session_id=session_id,
                               request_id=hosted_request_id(parent, reference['execution_generation']))
    result = completion_context(store, session_id=session_id, admission_id=completed_admission_id(row),
                                delegation_ids=reference['delegation_ids'])
    return prompt + '\n\n' + result
