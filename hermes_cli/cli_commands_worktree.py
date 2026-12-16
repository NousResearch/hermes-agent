"""``/worktree new``'s step into the tree it just created, split out of ``cli_commands_mixin``."""

from __future__ import annotations

import threading

from agent.i18n import t
from hermes_cli.cli_commands_session_tools import _t


def _quiet_lane_setup(wt_info) -> None:
    """Run the lane's setup without printing: the slash worker's stdout is its RPC channel once
    the command's reply is sent, so the outcome is only recorded for ``/worktree`` to show."""
    from agent import project_setup
    from hermes_cli.config import load_config
    try:
        report = project_setup.bootstrap_lane(load_config(), lane=wt_info["path"], repo_root=wt_info["repo_root"])
    except Exception:  # health: allow BLE001 -- setup is advisory; the lane is already usable
        report = {"status": "failed"}
    if report is None:
        wt_info.pop("setup", None)
    else:
        wt_info["setup"] = report["status"]


def start_lane_setup(cli, wt_info) -> threading.Thread | None:
    """Run the user's ``phase: worktree`` setup tasks for a tree ``/worktree new`` just entered, off the
    input thread so the prompt stays usable; the interactive CLI prints readiness when it is known.

    Only the user's typed ``/worktree new`` reaches this, and ``bootstrap_lane`` runs only tasks the user
    declared in their own config with current consent (it never prompts)."""
    import cli as _cli
    from agent import project_setup
    from hermes_cli.config import load_config
    from hermes_cli.worktree_ops import _bootstrap_lane
    try:  # the same selection a retry from inside the lane makes (repo-bound tasks included)
        if not project_setup.select_tasks(project_setup.configured_tasks(load_config()),
                                          phase=project_setup.LANE_PHASE, root=wt_info["path"]):
            return None
    except Exception:  # health: allow BLE001 -- an unreadable config runs nothing
        return None
    wt_info["setup"] = "running"
    _cli._cprint(f"  {_t('worktree.setup_running')}")  # the channel the setup outcome uses: stays above it
    interactive = getattr(cli, "_app", None) is not None
    from agent.memory_provider import spawn_context_thread
    thread = spawn_context_thread(_bootstrap_lane if interactive else _quiet_lane_setup,
                                  args=(wt_info,), name="worktree-lane-setup")
    thread.start()
    return thread


def enter_new_worktree(cli, wt_info) -> bool:
    """Move *cli*'s session into the fresh tree -> True when the session's tools now run there.

    A gateway refusal (e.g. ``session_busy``) moved nothing: the fresh tree is removed now instead of
    sitting unlisted until quit, and an earlier active tree stays active. A chdir failure after the
    gateway accepted the move leaves only this process behind, so it is reported as that."""
    import cli as _cli
    from hermes_cli.cli_chat_error_copy import refusal_text
    from hermes_cli.gateway_automation import gateway_connection
    from hermes_cli.gateway_client import GatewayClientError
    from hermes_cli.gateway_session_store import move_cli_workspace
    try:
        move_cli_workspace(cli, wt_info)  # the gateway session's tools, then this process
    except GatewayClientError as e:
        # ``session_busy``: a turn is running on the session, here or in another client. Say what /branch
        # and /resume say for that, not the reason code.
        busy = str(e) == "session_busy"
        print(f"  {_t('shared.agent_busy', command='/worktree new') if busy else _t('worktree.enter_failed', error=refusal_text(e))}")
        active = _cli._active_worktree
        _cli._cleanup_worktree(wt_info)
        _cli._active_worktree = active
        return False
    except OSError as e:
        if gateway_connection(cli) is None:  # a local session: nothing moved
            print(f"  {_t('worktree.enter_failed', error=e)}")
            return False
        print(f"  {t('cli.session.cwd_enter_failed', path=wt_info['path'], error=e)}")
    return True
