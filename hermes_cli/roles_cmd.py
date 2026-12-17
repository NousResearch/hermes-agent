"""``hermes roles``: review the worker roles delegation routes can give subagents (agent/subagents/roles.py)."""

from __future__ import annotations

import json
import os

from agent.delegation_provider import DelegationRouteError

_STATE_TEXT = {
    "trusted": "profile role",
    "approved": "approved",
    "changed": "CHANGED since approval - review, then approve again",
    "unreviewed": "NOT APPROVED - review, then `hermes roles approve <name>`",
    "invalid": "INVALID",
}


def _workspace(args) -> str:
    return os.path.abspath(getattr(args, "dir", None) or os.getcwd())


def cmd_roles_list(args) -> None:
    from agent.subagents.roles import list_roles, profile_roles_dir, project_roles_dir
    workspace = _workspace(args)
    rows = list_roles(workspace)
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2))
        return
    print(f"\n  Profile roles: {profile_roles_dir()}\n  Project roles: {project_roles_dir(workspace)}\n")
    if not rows:
        print("  No roles. A role is <name>.md: frontmatter (description, toolsets) + instructions.\n")
        return
    for row in rows:
        caps = f"  tools: {', '.join(row['toolsets'])}" if row.get("toolsets") else ""
        print(f"  {row['ref']:<28} {_STATE_TEXT[row['state']]}{caps}")
        if row.get("description"):
            print(f"      {row['description']}")
        if row.get("error"):
            print(f"      {row['error']}")
        if row["collides"]:
            print(f"      Same name in profile and project: a route must say profile:{row['name']} or "
                  f"project:{row['name']}.")
    print()


def cmd_roles_show(args) -> None:
    from agent.subagents.roles import SOURCES, _candidates, approval_state, compile_role
    workspace = _workspace(args)
    source, _, name = args.ref.rpartition(":")
    found = _candidates(name, workspace)
    picked = {src: path for src, path in found.items() if not source or src == source} if source in ("", *SOURCES) else {}
    if not picked:
        raise SystemExit(f"No role {args.ref!r} (see `hermes roles list`).")
    for src, path in picked.items():
        role = compile_role(path, src)
        print(f"\n  {role.ref}  ({_STATE_TEXT[approval_state(role, workspace)]})\n  file:   {path}\n"
              f"  sha256: {role.digest}\n  tools:  {', '.join(role.toolsets) if role.toolsets else '(route decides)'}"
              f"\n\n{role.instructions}\n")


def cmd_roles_approve(args) -> None:
    from agent.subagents.roles import approve
    role = approve(args.name, _workspace(args))
    print(f"Approved project role '{role.name}' (sha256 {role.digest[:12]}) for {_workspace(args)} in this profile. "
          f"Editing the file revokes it until you approve again.")


def cmd_roles_revoke(args) -> None:
    from agent.subagents.roles import revoke
    if revoke(args.name, _workspace(args)):
        print(f"Revoked approval of project role '{args.name}'.")
    else:
        print(f"Project role '{args.name}' was not approved here.")


_SUBCOMMANDS = {
    **dict.fromkeys((None, "", "list", "ls"), cmd_roles_list), "show": cmd_roles_show,
    "approve": cmd_roles_approve, "revoke": cmd_roles_revoke,
}


def cmd_roles(args) -> None:
    """Top-level dispatcher for ``hermes roles [subcommand]``."""
    try:
        _SUBCOMMANDS[getattr(args, "roles_command", None)](args)
    except DelegationRouteError as exc:
        raise SystemExit(str(exc)) from exc
