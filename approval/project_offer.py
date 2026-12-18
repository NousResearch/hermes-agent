"""Whether an approval prompt may offer a ``project`` answer, and for which project.

Project scope is opt-in, terminal commands only, and reaches only the local user's own native
client (TUI/Desktop) on a turn that viewer submitted. :func:`native_viewer_turn` is the one
eligibility rule: the gate applies it to the offer, to every reuse of a saved grant, to writing a
fresh grant, and to the execution-time recheck. Kept apart from :mod:`approval.gate` so the gate's
human-decision phase stays one flat sequence.
"""

from __future__ import annotations

from agent.delegation_context import is_delegated_child_process_context
from approval import context as approval_context
from approval.project_grants import active_project, project_scope_enabled
from hermes_cli.plugin_session import session_surface

try:
    from gateway.session_policy import active_policy
except ImportError:  # a build without the gateway package: no session authority to consult
    active_policy = None

# Native clients that render the folder a ``project`` answer binds (TUI, Desktop). Group chats, API
# runs, ACP editors and the classic CLI prompt never offer it.
_PROJECT_SCOPE_SURFACES = frozenset({"tui", "desktop"})


def _unattended() -> bool:
    """A turn nobody is present to answer for: ``chat -q``/finite, cron, an unattended platform, or a
    turn Hermes started itself (a wake, a process or delegation result)."""
    return (approval_context._is_single_query_approval_context() or approval_context._is_cron_approval_context()
            or approval_context._is_unattended_platform_approval_context()
            or approval_context._is_unattended_turn_approval_context())


def _native_viewer_attached() -> bool:
    """The executing admission is the viewer's own ``session.submit`` prompt and a viewer the gateway
    shows project offers to (an operator socket on this host's native ticket, never a browser, a
    dashboard-relayed login or a grant: ``project_scope_viewer``) is attached with ``session:approve``.
    The authority is the one bound to the live session's project-offer projection; none bound fails closed."""
    try:
        from gateway.session_ingress import viewer_turn
        from gateway.session_pending_controls import project_scope_viewer
    except ImportError:  # install without the gateway package: no admission is executing
        return False
    live = viewer_turn.get()
    if live is None:
        return False
    accepts = getattr(live.event_stream, "private_viewer", None)
    authority = (getattr(accepts, "args", None) or (None,))[0]
    if authority is None:
        return False
    with live.event_stream.lock:
        return any("session:approve" in member.capabilities and project_scope_viewer(authority, member)
                   for member in tuple(live.subscribers.values()))


def native_viewer_turn() -> bool:
    """Project scope belongs only to the local user's own TUI/Desktop: a local-interactive session on
    the session authority (no authority means no provenance), on a turn that viewer submitted with a
    native viewer attached, that is no delegate child and no unattended turn."""
    if session_surface() not in _PROJECT_SCOPE_SURFACES or is_delegated_child_process_context() or _unattended():
        return False
    if active_policy is None or active_policy() is None or not approval_context.is_local_interactive_session():
        return False
    return _native_viewer_attached()


def project_offer(*, command_gate: bool, one_shot: bool):
    """The project a ``project`` answer would bind, or None when the prompt must not offer one.

    Only where the command's project can be named now (the local backend's workspace inside a git
    work tree); an answer of ``project`` the gate did not offer counts as once."""
    if command_gate and not one_shot and project_scope_enabled() and native_viewer_turn():
        return active_project()
    return None


def project_offer_fields(offer) -> dict:
    """The gateway prompt payload fields advertising *offer* (none when nothing is offered)."""
    if offer is None:
        return {}
    return {"allow_project": True, "project_root": offer.root}
