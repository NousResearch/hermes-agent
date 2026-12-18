"""``hermes cloud``: list your Hermes Cloud agents, copy this computer's agents into one, and undo that.

``transfer`` copies this computer's agents (profiles) into an existing cloud machine (``--agent``)
or a new one (``--new``), beside the agents already there, as Settings ▸ Backup & Transfer does in
Desktop (:mod:`hermes_cli.cloud_agents.cli_profiles`). ``--replace`` instead replaces the whole
cloud agent with this Hermes (:mod:`hermes_cli.cloud_agents.transfer`). With neither ``--agent`` nor
``--new`` it asks which. Every portal call uses this install's Nous sign-in; one without the Cloud
scope is told to sign in again.
"""

from __future__ import annotations

import contextvars
import socket
import sys
from typing import Any, Optional

from hermes_cli.cloud_agents import accounts, portal, transfer
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.state import SCOPE_REFUSED

_SIGN_IN = ("Run `hermes auth add nous` and keep \"Open, create and start your Hermes Cloud machines\" "
            "ticked on the Connect screen, then try again.")
_SIGN_IN_CODES = frozenset({SCOPE_REFUSED, "portal_signin_required", "invalid_grant", "org_access_denied",
                            "org_not_found", "org_selection_required", "exchange_unsupported"})
_BLOCKED = {
    "rollout_capacity": "Hermes Cloud is not taking new agents right now. Join the waitlist on Nous Portal.",
    "insufficient_balance": "Your team needs at least ${min:g} of credit on Nous Portal to create an agent.",
}
_REPLACES = ("This replaces {name} with this Hermes: its memory, persona, skills, conversations, scheduled "
             "jobs, agents, settings and API keys become this machine's. {name} keeps its Nous Portal "
             "sign-in, model and provider, Hermes Cloud tools, dashboard sign-in and scheduler settings, "
             "and takes a backup of itself first, so you can undo it.")
_NEW_NAME_MAX = 64


def _say(text: str) -> None:
    print(f"  {text}", flush=True)


def _fraction(value: float) -> None:
    sys.stdout.write(f"\r  Copied {value * 100:5.1f}%")
    sys.stdout.flush()
    if value >= 1:
        sys.stdout.write("\n")


def _agents() -> list[dict[str, Any]]:
    found = portal.discover(accounts.session_for(None)[1])
    if found.get("needsOrgSelection"):
        raise CloudAgentsError("This Nous sign-in is not pinned to one team.", 409, "org_selection_required")
    return found["agents"]


def _match(agents: list[dict[str, Any]], wanted: str) -> dict[str, Any]:
    hits = [a for a in agents if a["id"] == wanted] or [a for a in agents if a["name"].lower() == wanted.lower()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(f"{a['name']} ({a['id']})" for a in agents) or "none"
    if hits:
        raise transfer.TransferError(f"Several cloud agents are named {wanted}; pass its id instead: {names}")
    raise transfer.TransferError(f"No cloud agent is named {wanted}. Your cloud agents: {names}")


def _label(agent: dict[str, Any]) -> str:
    return f"{agent['name']}  ({agent['status'].lower()}, {agent['id']})"


def _pick(agents: list[dict[str, Any]], replace: bool) -> Optional[dict[str, Any]]:
    """The agent to replace or copy into, ``{}`` for a new one, None when cancelled."""
    from hermes_cli.curses_ui import curses_single_select

    verb, question = (("Replace", "Move this Hermes into which Hermes Cloud agent?") if replace
                      else ("Copy into", "Copy your agents into which Hermes Cloud machine?"))
    labels = [f"{verb} {_label(a)}" for a in agents] + ["Create a new cloud agent"]
    picked = curses_single_select(question, labels)
    if picked is None:
        return None
    return agents[picked] if picked < len(agents) else {}


def _confirm(question: str, args) -> bool:
    if args.yes:
        return True
    if not sys.stdin.isatty():
        raise transfer.TransferError("Pass --yes to confirm when not running in a terminal.")
    from hermes_cli.cli_output import prompt_yes_no

    return prompt_yes_no(question, default=False)


def _default_name() -> str:
    return (socket.gethostname().split(".")[0] or "hermes")[:_NEW_NAME_MAX]


def _price(eligible: dict[str, Any]) -> str:
    sizes = ((eligible.get("options") or {}).get("sizes")) or []
    size = next((s for s in sizes if isinstance(s, dict) and s.get("isDefault")), None)
    running = ((size or {}).get("priceUsdPerDay") or {}).get("running")
    if (size or {}).get("includedInPlan"):
        return " It is included in your plan."
    return f" It costs ${running:g} a day while running." if isinstance(running, (int, float)) else ""


def _new_agent(args) -> Optional[dict[str, Any]]:
    name = (args.new if isinstance(args.new, str) and args.new.strip() else _default_name()).strip()
    if len(name) > _NEW_NAME_MAX:
        raise transfer.TransferError(f"A cloud agent's name is at most {_NEW_NAME_MAX} characters.")
    eligible = portal.eligibility(accounts.session_for(None)[1])
    if not eligible.get("canCreate"):
        reason = eligible.get("blockedReason") or ""
        text = _BLOCKED.get(reason, f"Nous Portal cannot create a cloud agent right now ({reason or 'no reason given'}).")
        raise transfer.TransferError(text.format(min=float(eligible.get("minBalanceUsd") or 0)))
    what = "move this Hermes into it" if getattr(args, "replace", True) else "copy your agents into it"
    if not _confirm(f"Create a new Hermes Cloud agent named {name} and {what}?{_price(eligible)}", args):
        return None
    return transfer.create_and_wait(name, _say)


def _existing(agent: dict[str, Any], args) -> Optional[dict[str, Any]]:
    if getattr(args, "replace", True):  # copying agents in asks once it knows which agents and names
        _say(_REPLACES.format(name=agent["name"]))
        if not _confirm(f"Replace {agent['name']}?", args):
            return None
    return transfer.wake(agent, _say)


def _target(args) -> Optional[dict[str, Any]]:
    """The running cloud agent to move into (created if asked), None when the user backed out."""
    if args.new is not None:
        return _new_agent(args)
    agents = _agents()
    if args.agent:
        return _existing(_match(agents, args.agent), args)
    if not sys.stdin.isatty():
        raise transfer.TransferError("Pass --agent <name or id> to choose a cloud agent, or --new [name] to "
                                     "create one. Your cloud agents: "
                                     + (", ".join(_label(a) for a in agents) or "none"))
    picked = _pick(agents, getattr(args, "replace", True))
    if picked is None:
        return None
    return _existing(picked, args) if picked else _new_agent(args)


def _report(agent: dict[str, Any], result: transfer.TransferResult) -> None:
    print()
    _say(f"Done: {agent['name']} is now this Hermes.")
    if result.messaging_off:
        _say(f"Messaging bots that came over switched off: {', '.join(result.messaging_off)}. A bot token works "
             "on one Hermes at a time: switch each off here, then on for the cloud agent on its Messaging page.")
    if result.routines_paused:
        _say(f"{result.routines_paused} scheduled job(s) came over paused, so they keep running only here. Pause "
             "each here and resume it on the cloud agent when you are ready.")
    if result.gateway_down:
        _say("The files arrived but the cloud agent's gateway did not start again: restart it from Nous Portal.")
    _say(f"To undo: hermes cloud undo --agent {agent['id']} --archive {result.undo_archive}")


def _run_transfer(args) -> int:
    args.replace = bool(getattr(args, "replace", False))
    if args.replace and getattr(args, "profile", None):
        raise transfer.TransferError("--profile chooses agents to copy; --replace moves this whole Hermes.")
    agent = _target(args)
    if agent is None:
        _say("Nothing was changed.")
        return 1
    if not args.replace:
        from hermes_cli.cloud_agents import cli_profiles
        return cli_profiles.run(agent, args, _say, _fraction, _confirm)
    dashboard = transfer.dashboard_for(agent)
    try:
        result = transfer.transfer(dashboard, agent["name"], _say, _fraction, source=args.source_context)
    except transfer.TransferRestoreError as exc:
        _say(f"The restore on {agent['name']} failed: {exc}")
        if exc.undo_archive:
            _say(f"Put it back with: hermes cloud undo --agent {agent['id']} --archive {exc.undo_archive}")
        return 1
    _report(agent, result)
    return 0


def _run_undo(args) -> int:
    agent = transfer.wake(_match(_agents(), args.agent), _say)
    transfer_id = getattr(args, "transfer", None)
    question = (f"Remove the agents transfer {transfer_id} added to {agent['name']}?" if transfer_id
                else f"Restore {agent['name']} from {args.archive}?")
    if not _confirm(question, args):
        _say("Nothing was changed.")
        return 1
    if transfer_id:
        from hermes_cli.cloud_agents import transfer_profiles
        done = transfer_profiles.undo(transfer.dashboard_for(agent), transfer_id)
        _say(f"Removed from {agent['name']}: {', '.join(done.get('removed') or []) or 'nothing'}.")
        for failed in done.get("failed") or []:
            _say(f"Could not remove {failed.get('name')}: {failed.get('error')}")
        return 0 if done.get("ok") else 1
    transfer.undo(transfer.dashboard_for(agent), args.archive, _say)
    _say(f"{agent['name']} is back the way it was before the transfer.")
    return 0


def _run_list(_args) -> int:
    agents = _agents()
    if not agents:
        _say("You have no Hermes Cloud agents. Create one with: hermes cloud transfer --new")
    for agent in agents:
        _say(_label(agent))
    return 0


_ACTIONS = {"list": _run_list, "transfer": _run_transfer, "undo": _run_undo}


def cmd_cloud(args) -> int:
    handler = _ACTIONS.get(getattr(args, "cloud_action", None) or "list", _run_list)
    # The Nous sign-in lives in the default profile's scope; the backup is of the Hermes home this
    # command runs for, so it runs in the context from before that scope.
    args.source_context = contextvars.copy_context()
    try:
        with accounts.default_scope():
            return handler(args)
    except CloudAgentsError as exc:
        print(f"  {exc}", file=sys.stderr)
        if exc.code in _SIGN_IN_CODES:
            print(f"  {_SIGN_IN}", file=sys.stderr)
        return 1
    except transfer.TransferError as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n  Stopped. A restore that had already started keeps running on the cloud agent.", file=sys.stderr)
        return 130
