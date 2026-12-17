"""Whether an approval prompt may offer a ``project`` answer, and for which project.

Project scope is opt-in, terminal commands only, and offered only to the local user's own native
client (TUI/Desktop) on a turn that viewer submitted. Kept apart from :mod:`approval.gate` so the
gate's human-decision phase stays one flat sequence.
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


def native_viewer_turn() -> bool:
    """Project scope is offered only to the local user's own TUI/Desktop: a turn on such a session that
    is not a delegate child and, on the session authority, is the viewer's own prompt with an approver
    attached (never a hosted-room task, plugin injection or other producer turn)."""
    if session_surface() not in _PROJECT_SCOPE_SURFACES or is_delegated_child_process_context():
        return False
    if active_policy is None:
        return True
    return active_policy() is None or approval_context.is_viewer_turn_with_approver()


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
