"""``hermes cloud transfer`` without ``--replace``: copy this computer's agents into a cloud machine,
beside the agents already there (:mod:`hermes_cli.cloud_agents.transfer_profiles`).

``--only NAME[=NEWNAME]`` (repeatable) picks which agents and what each is called there; without
it every agent comes. A name the cloud machine already uses is asked for again in a terminal; with
``--yes`` (or no terminal) such a collision must be settled with ``--only NAME=NEWNAME`` first.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional

from hermes_cli.cloud_agents import transfer, transfer_profiles
from hermes_cli.cloud_agents.transfer_profiles import Choice, name_problem
from hermes_cli.profile_transfer import LocalProfile, local_profiles, suggest_name


def parse_specs(specs: Optional[list[str]]) -> dict[str, str]:
    """``{local name: new name or ""}`` from ``--only`` values, in order."""
    from hermes_cli.profiles import normalize_profile_name
    out: dict[str, str] = {}
    for spec in specs or []:
        local, _, new = spec.partition("=")
        try:
            out[normalize_profile_name(local)] = new.strip()
        except ValueError as exc:
            raise transfer.TransferError(f"--only {spec}: {exc}") from None
    return out


def chosen_profiles(specs: dict[str, str]) -> list[LocalProfile]:
    profiles = local_profiles()
    if not specs:
        return profiles
    known = {p.name: p for p in profiles}
    missing = [name for name in specs if name not in known]
    if missing:
        raise transfer.TransferError(f"No agent here is called {', '.join(missing)}. Your agents: "
                                     + ", ".join(p.name for p in profiles))
    return [known[name] for name in specs]


def _free_name(choice: Choice, settled: list[Choice], rest: list[Choice], taken: list[str]) -> str:
    """*choice*'s planned name when it can be used, else a fresh suggestion free on the cloud machine
    and in this batch."""
    if not name_problem(choice, [*settled, choice, *rest], taken):
        return choice.name
    return suggest_name(choice.profile, [*taken, *(c.name for c in (*settled, *rest))])


def settle_names(choices: list[Choice], taken: list[str], clashes: set[str], *,
                 ask: bool, prompt: Callable[[str], str] = input) -> list[Choice]:
    """*choices* with every name usable. With *ask*, each of *clashes* (local names the cloud machine
    already uses) is asked for a new name, the suggestion as its default, and so is any name that
    still cannot be used; without it, any such name is refused with the ``--only`` that settles it."""
    settled: list[Choice] = []
    for index, choice in enumerate(choices):
        # The default stays a FREE name across refusals, never the name just refused.
        default = _free_name(choice, settled, choices[index + 1:], taken)
        current, must_ask = choice, choice.profile.name in clashes
        while must_ask or (problem := name_problem(current, [*settled, current, *choices[len(settled) + 1:]], taken)):
            if not ask:
                problem = name_problem(current, [*settled, current, *choices[index + 1:]], taken) or (
                    f"The cloud machine already has an agent called {choice.profile.name}.")
                raise transfer.TransferError(
                    f"{choice.profile.label}: {problem} Pass --only {choice.profile.name}=<new name>.")
            if not must_ask:
                print(f"  {problem}")
            else:
                print(f"  The cloud machine already has an agent called {choice.profile.name}. "
                      f"Pick a new name for {choice.profile.label}.")
            answer = prompt(f"  New name for {choice.profile.label} [{default}]: ").strip()
            current, must_ask = Choice(choice.profile, answer or default), False
        settled.append(current)
    return settled


def collisions(choices: list[Choice], taken: list[str], explicit: dict[str, str]) -> list[Choice]:
    """The choices whose own name the cloud machine already uses and that the user did not rename."""
    used = {name.casefold() for name in taken}
    return [c for c in choices if c.profile.name in used and not explicit.get(c.profile.name)]


def run(agent: dict[str, Any], args, say: Callable[[str], None], fraction: Callable[[float], None],
        confirm: Callable[[str, Any], bool]) -> int:
    dashboard = transfer.dashboard_for(agent)
    status = transfer.wait_reachable(dashboard, say)
    transfer_profiles.check_receivable(status, agent["name"])
    taken = transfer_profiles.cloud_names(dashboard)
    explicit = parse_specs(getattr(args, "only", None))
    choices = transfer_profiles.plan(chosen_profiles(explicit), taken, {k: v for k, v in explicit.items() if v})
    interactive = sys.stdin.isatty() and not args.yes
    clashes = collisions(choices, taken, explicit)
    if clashes and not interactive:
        names = " ".join(f"--only {c.profile.name}={c.name}" for c in clashes)
        raise transfer.TransferError(f"{agent['name']} already has an agent with the same name as "
                                     f"{', '.join(c.profile.label for c in clashes)}. Name each one first, "
                                     f"for example: {names}")
    choices = settle_names(choices, taken, {c.profile.name for c in clashes}, ask=interactive)
    for choice in choices:
        renamed = f" as {choice.name}" if choice.name != choice.profile.name else ""
        say(f"{choice.profile.label}{renamed}")
    say(f"Nothing on {agent['name']} is replaced, and nothing on this computer changes. Messaging bots arrive "
        "switched off and routines paused; sign-ins (auth.json) stay here.")
    if not confirm(f"Copy {len(choices)} agent(s) to {agent['name']}?", args):
        say("Nothing was changed.")
        return 1
    result = transfer_profiles.transfer(dashboard, agent["name"], choices, say, fraction, source=args.source_context)
    report(agent, result, say)
    return 0 if not (result.failed or result.error) else 1


def report(agent: dict[str, Any], result: transfer_profiles.ProfilesResult, say: Callable[[str], None]) -> None:
    print()
    if result.error:
        say(f"The transfer stopped: {result.error}")
    if result.created:
        say(f"{len(result.created)} agent(s) are now on {agent['name']}, beside the ones already there: "
            + ", ".join(result.created))
    for name, error in result.failed:
        say(f"Not added: {name}: {error}")
    for name, off in result.messaging_off.items():
        say(f"{name}: messaging bots switched off ({', '.join(off)}). Switch each off here, then on there.")
    for name, count in result.routines_paused.items():
        say(f"{name}: {count} routine(s) arrived paused. Resume them there when you pause them here.")
    for name, providers in result.sign_ins.items():
        say(f"{name}: sign in again there to {', '.join(providers)} (sign-ins never leave this computer).")
    if result.created or result.error:
        say(f"To undo: hermes cloud undo --agent {agent['id']} --transfer {result.action_id}")
