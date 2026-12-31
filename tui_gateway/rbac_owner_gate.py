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

    Source order: the login the chat was created under (``session["auth_user_id"]``), then
    the server-minted login identity of the calling transport (``transport.auth_identity``
    -> ``auth:v1:[provider,issuer,user]``). Only the canonical login format is verified; an
    OS host stamp (``sid:``/``uid:``) or any caller-supplied label stays unverified and
    therefore never counts as an identity (Req 13/22).
    """
    from gateway.session_identity import authenticated_subject, is_authenticated_identity
    from gateway.toolset_access import AccessSubject, validate_subject_id
    from tui_gateway.session_transports import _session_auth_user_id, _transport_auth_user_id
    from tui_gateway.transport import current_transport

    transport = current_transport()
    if transport is None and isinstance(session, dict):
        transport = session.get("transport")
    stamp = (_session_auth_user_id(session) if isinstance(session, dict)
             else _transport_auth_user_id(transport))
    if stamp and validate_subject_id("tui", stamp):
        return AccessSubject("tui", str(stamp), True, "dashboard-login")
    identity = getattr(transport, "auth_identity", None)
    if is_authenticated_identity(identity):
        login = authenticated_subject(identity)
        if validate_subject_id("tui", login):
            return AccessSubject("tui", login, True, "dashboard-login")
    return AccessSubject("tui", str(stamp or ""), False, "dashboard-login")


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
