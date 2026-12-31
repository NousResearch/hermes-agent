"""Owner gate for dashboard HTTP forwards that reach the gateway control socket (Req 17, design §8).

Every forwarded control-socket verb answers to the signed-in dashboard user, never to the OS
user the webserver process runs as: the dashboard forwards its verified login as
``params["actor_subject"]`` and this wrapper checks it against the central policy core
(:func:`gateway.toolset_access.require_owner`) for the target profile's ``toolset_rbac`` block
before the wrapped handler can perform any side effect.

Fail-closed: an unreadable or invalid policy refuses with exactly one WARN; without a
``toolset_rbac`` block gating is off and the handler runs unchanged (Req 2).
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _forward_scope(runner: Any, params: dict):
    """Profile runtime scope of the verb's target profile (gateway home when unset or unserved)."""
    from hermes_constants import get_hermes_home, hermes_home_key

    home = params.get("home")
    if not isinstance(home, str) or not home.strip():
        return contextlib.nullcontext()
    requested = Path(home).expanduser()
    if hermes_home_key(requested) == hermes_home_key(Path(get_hermes_home())):
        return contextlib.nullcontext()
    served = (getattr(runner, "_served_profile_homes", None) or {}).items()
    if not any(hermes_home_key(Path(target)) == hermes_home_key(requested) for _name, target in served):
        return contextlib.nullcontext()
    from gateway.run import _profile_runtime_scope
    return _profile_runtime_scope(requested, hydrate_secrets=False)


def _forward_policy(runner: Any, params: dict):
    """Active policy of the target profile, or None when gating is off; unreadable -> deny_policy."""
    from gateway.toolset_access import deny_policy, load_policy_from_config

    try:
        from hermes_cli.config import load_config
        with _forward_scope(runner, params):
            return load_policy_from_config(load_config() or {})
    except Exception:
        logger.warning("toolset_rbac policy unavailable; denying owner-only forward", exc_info=True)
        return deny_policy()


def _wants_peer(handler: Callable) -> bool:
    """Whether *handler* takes the control-socket peer alongside its params."""
    try:
        parameters = inspect.signature(handler).parameters
    except (TypeError, ValueError):
        return False
    if "peer_subject" in parameters:
        return True
    positional = [p for p in parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2


def guard_forward_verb(handler: Callable, *, verb: str, owner_only: bool = True,
                       runner: Any = None) -> Callable[..., Any]:
    """Return a control-socket handler ``(params, peer_subject=None)`` that gates *handler*.

    ``owner_only=True`` (the default) checks the forwarded login (or, for a direct socket call
    without ``actor_subject``, the peer subject) with :func:`gateway.toolset_access.require_owner`
    before the handler runs; ``policy is None`` leaves the handler unchanged (Req 2).
    ``owner_only=False`` leaves the policy decision to the wrapped handler itself (``cron-run-now``
    checks creator-or-owner via ``cron_write_allowed``, Req 10c).
    """
    from gateway.toolset_access import OwnerRequired, forward_actor_subject, require_owner

    def _guarded(params: Optional[dict] = None, peer_subject: Any = None) -> Any:
        call_params = params if isinstance(params, dict) else {}
        if owner_only:
            policy = _forward_policy(runner, call_params)
            if policy is not None:
                if policy.invalid:
                    # load_policy_from_config already logged the rejection (deny + 1 WARN).
                    raise OwnerRequired("owner-only action")
                require_owner(policy, forward_actor_subject(call_params, peer_subject))
        return handler(call_params, peer_subject) if _wants_peer(handler) else handler(call_params)

    _guarded.__name__ = getattr(handler, "__name__", verb)
    _guarded.__doc__ = getattr(handler, "__doc__", None)
    _guarded.rbac_forward_verb = verb
    return _guarded
