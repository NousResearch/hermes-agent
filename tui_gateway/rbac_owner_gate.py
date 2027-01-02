"""Owner gates for the TUI/Desktop control plane (stage D part 2, design §3/§7).

Every gate resolves one identity off the dashboard login an RPC arrived under,
loads the active ``toolset_rbac`` policy fail-closed and asks the central
policy core (:func:`gateway.toolset_access.is_owner`) whether that identity
holds the owner role. Nothing here keeps a second role or toolset table:
subject, role, toolset and surface are the generic permission model of
``gateway.toolset_access``, so the same gates serve any number of signed-in
users or tenants.

Without a ``toolset_rbac`` block ``is_owner(None, subject)`` is True and every
gated RPC behaves exactly as before (Req 2). With a block present every
missing, unverified, stale or caller-asserted identity is refused with exactly
one WARN and no fallback to owner, local or ``default_role`` (Req 14/22).
"""

from __future__ import annotations

import contextlib
import logging

logger = logging.getLogger(__name__)

# JSON-RPC error code the gated control-plane RPCs answer with a refusal.
# ``shell.exec`` keeps its own 4005 (see ``methods_tools.py``).
OWNER_ONLY_CODE = 4035
OWNER_ONLY_MESSAGE = "Restricted to the owner while a toolset_rbac policy is active."

_UNSET = object()


def tui_subject(session=None):
    """The dashboard-login identity of the caller (surface ``tui`` = tui/desktop/web login).

    The identity comes ONLY from the calling transport (``current_transport()`` ->
    ``transport.auth_identity`` -> :func:`gateway.login_proof.proof_from_identity`): only a
    proven person login (OIDC/basic) is verified. The creator/owner stamp on the session
    record (``session["auth_user_id"]``) is never the caller's identity, and a session's
    stored transport is never a fallback when no calling transport is bound: under an active
    policy a missing or unverified identity denies with one WARN (I1, I5).
    """
    from gateway.login_proof import proof_from_identity
    from gateway.toolset_access import AccessSubject
    from tui_gateway.transport import current_transport

    transport = current_transport()
    proof = proof_from_identity(getattr(transport, "auth_identity", None) if transport is not None else None)
    if proof.verified and proof.subject:
        return AccessSubject("tui", proof.subject, True, "dashboard-login")
    provenance = "dashboard-login" if proof.kind == "invalid" else f"dashboard-login:{proof.kind}"
    return AccessSubject("tui", "", False, provenance)


def owner_denied(session=None, *, subject=None, profile_home=_UNSET) -> bool:
    """True when an active ``toolset_rbac`` policy refuses this caller an owner-only action.

    *profile_home* selects the policy's profile when the caller is not already inside that
    profile's runtime scope (``_profile_scoped`` / ``_profile_scoped_rpc`` handlers are).

    Fail-closed: a config that cannot be read or parsed denies with exactly one WARN.
    Without a ``toolset_rbac`` block gating is off and the answer is False (Req 2).
    """
    from gateway.toolset_access import is_owner, load_policy_from_config

    caller = subject if subject is not None else tui_subject(session)
    scope = contextlib.nullcontext()
    if profile_home is not _UNSET:
        # The server namespace carries the rebound scope helper (its launch-home lookup lives there).
        from tui_gateway import server as _srv
        scope = _srv._session_profile_runtime_scope({"profile_home": profile_home}, hydrate_secrets=False)
    with scope:
        try:
            from hermes_cli.config import load_config
            policy = load_policy_from_config(load_config() or {})
        except Exception:
            logger.warning("toolset_rbac policy unavailable; denying owner-only control action", exc_info=True)
            return True
    if policy is None:
        return False
    if policy.invalid:
        return True  # load_policy_from_config already logged the rejection (deny + 1 WARN)
    return not is_owner(policy, caller)
