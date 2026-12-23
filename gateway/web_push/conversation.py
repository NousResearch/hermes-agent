"""Conversation policy is separate from enrollment and admission device selection."""
from gateway.config import Platform
from gateway.owner_identity import same_owner
from gateway.session_history_mount import is_history_mount
from gateway.session_persistence import authority_persistence


def manages_response_ready(runner):
    return getattr(runner, 'web_push_policy_enabled', False) or getattr(runner, 'web_push', None) is not None


def owns_policy(authority, ref, subject):
    if (not manages_response_ready(authority.runner) or authority.profile_id != ref.profile_id
            or authority.retiring or authority.retired):
        return False
    live = authority.sessions.get(ref.session_id)
    source = live.source if live is not None else None
    return (source is not None and source.platform == Platform.LOCAL and not is_history_mount(live)
            and bool(subject) and same_owner(source.user_id, subject))


def snapshot(authority, ref):
    return authority_persistence(authority).web_push.policy(ref.session_id)
