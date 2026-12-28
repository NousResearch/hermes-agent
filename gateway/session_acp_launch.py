"""Private ACP launch credentials, scoped to an admitted gateway turn."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import uuid

from acp_adapter.launch_env import LaunchEnvironment, launch_env_prefix
from gateway.session_context import bound_session_key
from persistence.core.errors import AuthorityRefusal

# Spelled again in ``persistence.authority.vocabulary``, not imported from it: a gateway from before an update can
# load this module beside its older vocabulary.
ACP_LAUNCH_BINDING = "acp_launch_binding_v1"


@dataclass
class _TerminalTurn:
    route: str
    launch: LaunchEnvironment | None = field(repr=False)


_turn: ContextVar[_TerminalTurn | None] = ContextVar("acp_launch_terminal_turn", default=None)


def bind_admission(authority, ref, actor, launch: LaunchEnvironment | None, payload: dict, admitted):
    """Mark *payload* with the credentials its turn runs with; the binding to :func:`pin` once the input is
    admitted, else None. The binding is no part of an exact retry's identity (``vocabulary.retry_input``): a gateway
    restart, an update or a reconnect in between changes what the client carries, never the input.

    Only the ACP owner can give its turn the credentials from a private local grant. Any other turn on that
    connection (a chat another client started, a managed worker's session) runs without them."""
    if launch is None:
        return None
    from gateway.owner_identity import same_owner
    from gateway.session_managed_worker import policy_if_managed
    from gateway.session_policy import policy_for_source

    live = authority.sessions[ref.session_id]
    policy = policy_for_source(authority.runner, live.source)
    if (policy is None or policy.source != "acp" or not same_owner(live.source.user_id, actor.subject)
            or policy_if_managed(policy) is not None):
        return None
    binding = live.acp_launch_binding or (uuid.uuid4().hex, launch)
    if binding[1] != launch:
        if admitted() is not None:
            return None  # a retry: nothing is admitted, the stored row answers it
        raise AuthorityRefusal("admission_conflict", detail="ACP launch credentials changed; start a new session")
    # Only an opaque binding ID goes into the durable FIFO. After a gateway restart it must
    # fail closed rather than execute with ambient credentials or a later client's identity.
    payload[ACP_LAUNCH_BINDING] = binding[0]
    return binding


def pin(live, binding) -> None:
    """The session keeps the credentials of its first admitted turn; a refused input leaves none behind."""
    if binding is not None:
        live.acp_launch_binding = binding


def _held(authority, ref, payload):
    """``(binding ID the turn needs or None, its credentials or None when this gateway does not hold them)``."""
    if (expected := payload.get(ACP_LAUNCH_BINDING)) is None:
        return None, None
    binding = authority.sessions[ref.session_id].acp_launch_binding
    return expected, binding[1] if binding is not None and binding[0] == expected else None


def refuse_lost_turn(authority, ref, row) -> str | None:
    """The answer to a turn whose credentials went with the gateway that admitted it, stored as its failed
    result; None for a turn that can run. Sending it again works: the editor's connection carries them."""
    expected, launch = _held(authority, ref, row["payload"])
    if expected is None or launch is not None:
        return None
    from agent.error_surface import build_error_surface_from_result
    from agent.turn_failure_copy import LAUNCH_HANDOFF_LOST_NOTICE, stamp_failure
    result = stamp_failure({"final_response": LAUNCH_HANDOFF_LOST_NOTICE, "messages": [], "api_calls": 0, "tools": [],
                            "failed": True, "completed": False, "error": LAUNCH_HANDOFF_LOST_NOTICE},
                           "launch_handoff_lost", True)
    result["error_surface"] = build_error_surface_from_result(result)
    authority.pending_results[row["admission_id"]] = {"result": result, "usage": {}}
    return LAUNCH_HANDOFF_LOST_NOTICE


@contextmanager
def turn_scope(authority, ref, payload):
    expected, launch = _held(authority, ref, payload)
    if expected is not None and launch is None:
        raise AuthorityRefusal("launch_credentials_unavailable")
    with _scope(_TerminalTurn(authority.sessions[ref.session_id].route, launch) if launch is not None else None):
        yield


@contextmanager
def _scope(bound: _TerminalTurn | None):
    token = _turn.set(bound)
    try:
        yield
    finally:
        if bound is not None:
            bound.launch = None
        _turn.reset(token)


def active_launch_env() -> LaunchEnvironment | None:
    """The current route's credentials, never the daemon's own `os.environ`."""
    bound = _turn.get()
    return bound.launch if bound is not None and bound.route == bound_session_key() else None


def keep_launch(work):
    """*work*, holding this turn's credentials for itself: background work a turn starts runs on after the turn,
    whose own scope ends for every copied context. They are gone when *work* returns."""
    if (launch := active_launch_env()) is None:
        return work
    route = bound_session_key()

    def run(*args):
        with _scope(_TerminalTurn(route, launch)):
            return work(*args)
    return run


def apply_terminal_env(env: dict) -> None:
    """Replace the launch namespace with the turn's own values after the usual scrub."""
    if (launch := active_launch_env()) is not None:
        prefix = launch_env_prefix(launch)
        for name in [name for name in env if name.upper().startswith(prefix)]:
            del env[name]
        env.update(launch["env"])
