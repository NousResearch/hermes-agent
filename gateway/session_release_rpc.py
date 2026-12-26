"""``session.release``: the owner frees one session that will never finish its turn.

★ #171456. The three-minute disposition for a session whose turn was claimed and lost inside
  one epoch: its admission row stayed ``started`` forever, so every drain report named it as
  in-flight work (a normal restart waited for it indefinitely) and every admission queued behind
  it stayed blocked.

★ The CLI computes nothing and writes nothing: this is the owner's write, through the same
  path every other session command uses (a CLI writing the store under a live gateway would be
  a second writer, so it never does).

★ Fail-closed: only a session whose conversation is OVER (a deliberate boundary end) may be
  released — a live session's turn may still be running, and settling it would throw away a
  real answer. The SAME definition the mount plan and the storage fence use, so the three
  cannot drift apart.
"""

from persistence.core.errors import AuthorityRefusal


async def release(connection, ref, params):
    """Release the session named by ``params['session_id']`` (or ``ref``'s own)."""
    authority, actor = connection.authority, connection.actor
    # Releasing a session settles a real turn's outcome: the local operator only (a ticket from
    # this host's private control socket), never a remote or browser grant.
    if not connection.native_owner or 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    session_id = params.get('session_id') or ref.session_id
    if not isinstance(session_id, str) or not session_id:
        raise AuthorityRefusal('invalid_params')
    authority._require_admission_open()

    from gateway.session_release import ReleaseRefused, release_session_command
    try:
        return await release_session_command(authority, session_id, actor=str(actor.subject))
    except ReleaseRefused as exc:
        # A refusal is the operator's answer, not a transport error: it carries the reason.
        raise AuthorityRefusal('session_not_releasable', detail=str(exc)) from exc
