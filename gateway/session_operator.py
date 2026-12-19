"""Private provenance for already-authorized operator input.

Operator access is profile-local, not account linking or a change of authorship.
It never claims unowned legacy history: that still requires the native migration
path. Only SessionAuthority.submit writes this envelope after authorization;
public submission parameters cannot supply it.
"""
from gateway.owner_identity import same_owner
from persistence.core.errors import AuthorityRefusal

# Fields ``SessionAuthority.submit`` commits for a local session's input; producers commit their own envelope.
LOCAL_INPUT_FIELDS = frozenset({'text', 'attachments_v1', 'finite', 'unattended', 'hermes_launched', 'surface_v1', 'display_v1',
                                'cli_turn_v1', 'kanban_card_v1'})


def is_viewer_input(row):
    """A row a session viewer submitted through ``session.submit`` (a client's own prompt), not a producer
    admission: ``local_automation_v1`` (plugin injection, delegation completions, process and watch notices,
    /loop, heartbeat), a hosted-room task (``hosted:`` request id) or any other envelope."""
    return (not str(row['request_id']).startswith('hosted:')
            and {'text'} <= set(row['payload']) <= LOCAL_INPUT_FIELDS | {'local_operator_v1'})


def check_local_input(authority, ref, row, *, source=None) -> bool:
    """Validate the binding and report whether it carries an explicit messaging operator grant."""
    payload = row['payload']
    allowed = set(LOCAL_INPUT_FIELDS)
    operator = False
    if 'local_operator_v1' in payload:
        allowed.add('local_operator_v1')
        binding = {'profile_id': authority.profile_id, 'session_id': ref.session_id,
                   'principal_id': row['principal_id']}
        operator = payload['local_operator_v1'] == {**binding, 'capability': 'session:operator'}
        if not operator and payload['local_operator_v1'] != binding:
            raise AuthorityRefusal('permission_denied')
    else:
        source = source or authority.sessions[ref.session_id].source
        if not same_owner(source.user_id, row['principal_id']):  # the rule submit() stamped by
            raise AuthorityRefusal('permission_denied')
    if not {'text'} <= set(payload) <= allowed:
        raise AuthorityRefusal('permission_denied')
    return operator
