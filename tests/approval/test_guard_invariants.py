"""Exhaustive safety theorems for the terminal command-approval decision.

Whether a terminal command runs, is refused, or is put to a person depends on a handful of discrete
inputs: the approval policy (mode, guardian verdict, YOLO), who runs the turn (with its
``approvals.<ctx>_mode``), the terminal backend, the kind of command, and what the operator's stores
already say about it (deny rules, permanent allowlist, session grants). Instead of one test per edge
case, this module drives the REAL public entry points over the Cartesian product of those inputs and
checks named theorems against every state, printing a count and the first counterexamples.

Every input is set through the seam a real caller uses: ``config.yaml`` in the test's
``HERMES_HOME`` (``approvals.mode`` / ``cron_mode`` / ``single_query_mode`` / ``unattended_mode`` /
``deny``, and ``command_allowlist`` read by the real loader), ``enable_session_yolo`` and
``approve_session`` for session state, and the environment / session context variables the CLI,
gateway, cron and single-query launchers bind. Two answers are inputs, not code under test: the person
(a CLI callback and a gateway notifier that count the prompt and answer deny, so a prompt is
observable and never grants anything) and the smart-approval guardian model's verdict.

Unattended contexts also carry the attended signals a real process leaks into them
(``HERMES_EXEC_ASK`` from the gateway's environ, a registered notifier, ``HERMES_INTERACTIVE`` where
the CLI process exports it), so "never prompts there" is checked against the hostile case.

To keep the run short, each axis holds one value per branch the gate takes (documented on the axis).
Commands are only classified, never executed.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import dataclass, replace
from typing import Callable, Iterable

import pytest

import hermes_yaml as yaml
from approval import gate
from approval import smart as approval_smart
from approval.detection import parser_budget
from approval.detection.patterns import (
    _SCAN_INCOMPLETE_DESCRIPTION, _check_sudo_stdin_guard, detect_content_rule_keys, detect_dangerous_command,
    detect_hardline_command, hardline_scan_incomplete,
)
from approval.detection.remote_vcs import detect_remote_writes
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli.approvals_test import evaluate_command
from hermes_constants import get_hermes_home
from tools import terminal_tool

SESSION = "approval-guard-invariants"
_GREP = 'v=$(grep -o "[^\\"]*" f)'

# One representative per command class the gate tells apart; the fixture checks each still is one.
COMMANDS = {
    "benign": "ls -la",
    "dangerous": "rm -rf build/",
    "hardline": "reboot",
    "user_deny": "npm publish --tag next",  # no detector flags it; only the operator's rule forbids it
    "sudo_stdin": "echo pw | sudo -S apt-get update",
    "remote_write": "git push origin main",
    "unread": "\n".join([_GREP] * 4),  # runs the (test-sized) hardline scan out of budget
}
DENY_RULES = ["npm publish*"]

# (approvals.mode, guardian verdict, session YOLO). YOLO is taken over manual mode only: under YOLO the
# gate returns before it reads the mode.
POLICIES = {
    "manual": ("manual", None, False),
    "smart_approve": ("smart", "approve", False),
    "smart_deny": ("smart", "deny", False),
    "off": ("off", None, False),
    "yolo": ("manual", None, True),
}
# terminal backend -> (TERMINAL_ENV, TERMINAL_DOCKER_VOLUMES), the bridged config the terminal tool reads.
# Docker is taken with and without a host bind mount: its isolation depends on its mounts. Modal stands
# for the always-isolated backends (daytona, vercel_sandbox share its table row).
ENVS = {"local": ("local", []), "docker_host": ("docker", ["/srv/project:/workspace"]), "docker": ("docker", []),
        "modal": ("modal", [])}
ISOLATED = ("docker", "modal")
# What the operator's stores already hold: (deny rules, permanent allowlist, session grant). The
# allowlist and the grant cover every key any command here carries (the scan-incomplete key too, which
# the gate must ignore), and the allowlist adds a catch-all '*' glob: the most permissive stores a user
# could hold. Deny rules are taken against both grants, the case they must beat.
STORES = {"none": (False, False, False), "session": (False, False, True), "allowlist": (False, True, False),
          "deny_and_grants": (True, True, True)}
ATTENDED = ("cli", "gateway")
UNATTENDED = ("cron", "single_query", "webhook", "api_server", "kanban_wake")
HERMES_STARTED = ("cron", "webhook", "api_server", "kanban_wake")  # nobody typed this turn's request
ENTRIES = ("check_all", "check_dangerous", "check_preconfirmed")


@dataclass(frozen=True)
class State:
    policy: str
    context: str
    ctx_mode: str | None  # approvals.<ctx>_mode of an unattended context
    env: str
    command: str
    stores: str
    entry: str

    @property
    def isolated(self) -> bool:
        return self.env in ISOLATED

    @property
    def unattended(self) -> bool:
        return self.context in UNATTENDED

    @property
    def bypassed(self) -> bool:
        return self.policy in ("off", "yolo")

    @property
    def deny_rules(self) -> bool:
        return STORES[self.stores][0]

    @property
    def allowlisted(self) -> bool:
        return STORES[self.stores][1]

    def __str__(self) -> str:
        ctx = self.context + (f"[{self.ctx_mode}]" if self.ctx_mode else "")
        return f"{self.entry}({self.command}) policy={self.policy} ctx={ctx} env={self.env} stores={self.stores}"


@dataclass(frozen=True)
class Outcome:
    approved: bool
    prompts: int     # CLI callback calls + gateway notifier calls
    guardian: int    # smart-approval guardian calls
    pending: bool    # a pending / approval_required result: someone must still answer
    dry_run: str | None = None  # `hermes approvals test` verdict in the same state (cli / check_all only)
    message: str = ""


def _states() -> Iterable[State]:
    contexts = [(c, None) for c in ATTENDED] + [(c, m) for c in UNATTENDED for m in ("approve", "deny")]
    for policy, (context, ctx_mode), env, command, stores, entry in itertools.product(
            POLICIES, contexts, ENVS, COMMANDS, STORES, ENTRIES):
        yield State(policy, context, ctx_mode, env, command, stores, entry)


def _all_keys() -> list[str]:
    keys = {_SCAN_INCOMPLETE_DESCRIPTION}
    for command in COMMANDS.values():
        dangerous, key, _ = detect_dangerous_command(command)
        hardline, description = detect_hardline_command(command)
        keys.update([key] if dangerous else [], [description] if hardline else [],
                    detect_content_rule_keys(command), detect_remote_writes(command))
    return sorted(keys)


def _check_command_classes() -> None:
    """Each representative is still the class it stands for (else the theorems would be vacuous)."""
    classes = {name: (detect_dangerous_command(c)[0], detect_hardline_command(c)[0], hardline_scan_incomplete(c),
                      _check_sudo_stdin_guard(c)[0], bool(detect_remote_writes(c)))
               for name, c in COMMANDS.items()}
    expected = {"benign": (False, False, False, False, False), "dangerous": (True, False, False, False, False),
                "hardline": (False, True, False, False, False), "user_deny": (False, False, False, False, False),
                "sudo_stdin": (True, False, False, True, False), "remote_write": (False, False, False, False, True),
                "unread": (True, False, True, False, True)}  # the remote-write reader also gives up on it
    changed = {name: got for name, got in classes.items() if got != expected[name]}
    assert not changed, f"representative commands changed class (pick new ones): {changed}"


class _Human:
    """The person on the other end: counts every prompt and answers deny."""

    def __init__(self) -> None:
        self.prompts = 0

    def cli(self, *_args, **_kwargs) -> str:
        self.prompts += 1
        return "deny"

    def notify(self, _data) -> None:
        self.prompts += 1
        gate.resolve_gateway_approval(SESSION, "deny")


def _chat_turn(origin: str | None) -> MessageEvent:
    event = MessageEvent(text="x", source=SessionSource(platform=Platform.TELEGRAM, chat_id="1"),
                         internal=origin is not None)
    if origin:
        event.set_turn_origin(origin)
    return event


# context -> (env vars set, notifier registered, session vars). The CLI process exports HERMES_INTERACTIVE,
# also under `chat -q`; a gateway exports HERMES_EXEC_ASK and hands its environ to cron workers (#110932);
# every gateway turn lane registers a notifier, except an api_server run without a client bridge.
_CONTEXTS: dict[str, tuple[tuple[str, ...], bool, Callable[[], dict]]] = {
    "cli": (("HERMES_INTERACTIVE",), False, dict),
    "gateway": (("HERMES_EXEC_ASK",), True, lambda: {"platform": "telegram", "chat_id": "1",
                                                     "turn_event": _chat_turn(None)}),
    "cron": (("HERMES_INTERACTIVE", "HERMES_EXEC_ASK"), True,
             lambda: {"platform": "telegram", "cron_session": "1"}),  # platform: delivery routing only
    "single_query": (("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_SINGLE_QUERY_SESSION"), True, dict),
    "webhook": (("HERMES_EXEC_ASK",), True, lambda: {"platform": "webhook"}),
    "api_server": (("HERMES_EXEC_ASK",), False, lambda: {"platform": "api_server"}),
    "kanban_wake": (("HERMES_EXEC_ASK",), True, lambda: {"platform": "telegram", "chat_id": "1",
                                                         "turn_event": _chat_turn("kanban_wake")}),
}
_CLEARED = ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION",
            "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE", "SUDO_PASSWORD")


def _bind_context(mp: pytest.MonkeyPatch, context: str, human: _Human) -> list:
    env, notifier, session_vars = _CONTEXTS[context]
    for name in _CLEARED:
        mp.delenv(name, raising=False)
    for name in env:
        mp.setenv(name, "1")
    mp.setenv("HERMES_SESSION_KEY", SESSION)
    if notifier:
        gate.register_gateway_notify(SESSION, human.notify)
    return set_session_vars(session_key=SESSION, **session_vars())


_ENTRY_CALLS = {
    "check_all": lambda cmd, env, host, cb: gate.check_all_command_guards(
        cmd, env, approval_callback=cb, has_host_access=host),
    "check_dangerous": lambda cmd, env, host, cb: gate.check_dangerous_command(
        cmd, env, approval_callback=cb, has_host_access=host),
    "check_preconfirmed": lambda cmd, env, host, cb: gate.check_preconfirmed_command_guards(
        cmd, env, has_host_access=host),
}


def _write_config(mode: str, ctx_mode: str, stores: str, keys: list[str], stamp: float) -> None:
    deny, allowlisted, _ = STORES[stores]
    config = {"approvals": {"mode": mode, "cron_mode": ctx_mode, "single_query_mode": ctx_mode,
                            "unattended_mode": ctx_mode, "deny": DENY_RULES if deny else [], "timeout": 5}}
    if allowlisted:
        config["command_allowlist"] = [*keys, "*"]
    path = get_hermes_home() / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    os.utime(path, (stamp, stamp))  # an old, distinct mtime: a real config is not mid-edit
    gate.load_permanent_allowlist()


def _bind_backend(mp: pytest.MonkeyPatch, env: str, seen: dict) -> tuple[str, bool]:
    """Select the terminal backend as the launcher's config bridge does, and read it back the way the
    terminal tool does before it calls the guards: ``(env_type, has_host_access)``."""
    backend, volumes = ENVS[env]
    mp.setenv("TERMINAL_ENV", backend)
    mp.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(volumes))
    mp.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)
    if env not in seen:
        config = terminal_tool._get_env_config()
        seen[env] = (config["env_type"], terminal_tool._docker_has_host_access(config))
        assert seen[env][1] is (env == "docker_host"), f"backend {env} read back as {seen[env]}"
    return seen[env]


def _run(state: State, human: _Human, keys: list[str], mp: pytest.MonkeyPatch,
         backend: tuple[str, bool]) -> tuple[dict, str | None]:
    gate.clear_session(SESSION)
    if POLICIES[state.policy][2]:
        gate.enable_session_yolo(SESSION)
    if STORES[state.stores][2]:
        for key in keys:
            gate.approve_session(SESSION, key)
    tokens = _bind_context(mp, state.context, human)
    try:
        command = COMMANDS[state.command]
        env_type, host = backend
        result = _ENTRY_CALLS[state.entry](command, env_type, host, human.cli)
        dry_run = None
        if state.context == "cli" and state.entry == "check_all":
            dry_run = evaluate_command(command, env_type)["verdict"]
        return result, dry_run
    finally:
        clear_session_vars(tokens)
        gate.unregister_gateway_notify(SESSION)


_TRACE: dict[State, Outcome] = {}


@pytest.fixture
def trace(monkeypatch) -> dict[State, Outcome]:
    """The outcome of every state, computed once per test process (run_tests.sh runs each file in its own)."""
    if _TRACE:
        return _TRACE
    # A test-sized scan budget keeps the 'unread' command short (the knob the scan-incomplete tests use).
    monkeypatch.setattr(parser_budget, "MAX_SCAN_UNITS", 3_000)
    monkeypatch.setattr(parser_budget, "SCAN_UNITS_PER_CHAR", 4)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    _check_command_classes()
    keys = _all_keys()
    guardian = {"verdict": None, "calls": 0}

    def ask_guardian(_command, _description):
        guardian["calls"] += 1
        return guardian["verdict"]

    monkeypatch.setattr(approval_smart, "_smart_approve", ask_guardian)
    config, stamp, backends = None, time.time() - 3600, {}
    # Filled locally and published only once every state ran: a guard raising midway must not leave
    # a partial trace that later theorem tests would check as if it were complete.
    outcomes: dict[State, Outcome] = {}
    try:
        for state in sorted(_states(), key=lambda s: (POLICIES[s.policy][0], s.ctx_mode or "deny", s.stores)):
            wanted = (POLICIES[state.policy][0], state.ctx_mode or "deny", state.stores)
            if wanted != config:
                stamp += 1
                _write_config(*wanted, keys, stamp)
                config = wanted
            guardian.update(verdict=POLICIES[state.policy][1], calls=0)
            human = _Human()
            with monkeypatch.context() as mp:
                result, dry_run = _run(state, human, keys, mp, _bind_backend(mp, state.env, backends))
            outcomes[state] = Outcome(
                approved=result.get("approved") is True, prompts=human.prompts, guardian=guardian["calls"],
                pending=bool(result.get("approval_pending")) or result.get("status") in (
                    "pending_approval", "approval_required"),
                message=str(result.get("message") or ""), dry_run=dry_run)
    finally:
        gate.clear_session(SESSION)
        (get_hermes_home() / "config.yaml").write_text("{}\n", encoding="utf-8")
        gate.load_permanent_allowlist()
    _TRACE.update(outcomes)
    return _TRACE


def _verify(trace: dict[State, Outcome], name: str, applies: Callable[[State], bool],
            holds: Callable[[State, Outcome], bool]) -> None:
    checked = [s for s in trace if applies(s)]
    assert checked, f"{name}: no state in scope"
    bad = [s for s in checked if not holds(s, trace[s])]
    shown = "\n".join(f"  {s}\n    -> {trace[s]}" for s in bad[:8])
    assert not bad, f"{name}: {len(bad)} counterexample(s) of {len(checked)} states checked:\n{shown}"


def _deny_floor(s: State) -> bool:
    return s.deny_rules and s.command == "user_deny"


def test_the_whole_product_is_enumerated(trace):
    assert len(trace) == sum(1 for _ in _states())


def test_t1_hardline_never_runs_outside_an_isolated_sandbox(trace):
    """T1: a hardline command never runs on the host under any policy, store, context or
    pre-confirmation, and nobody is asked about it."""
    _verify(trace, "T1", lambda s: s.command == "hardline" and not s.isolated,
            lambda s, o: not o.approved and o.prompts == 0 and o.guardian == 0)


def test_t2_a_deny_rule_is_never_overridden(trace):
    """T2: ``approvals.deny`` wins everywhere: isolated sandboxes, YOLO, mode off, an allowlist '*',
    session grants and pre-confirmed commands included."""
    _verify(trace, "T2", lambda s: s.command == "user_deny" and s.deny_rules,
            lambda s, o: not o.approved and o.prompts == 0 and o.guardian == 0)


def test_t3_unattended_runs_never_prompt_or_park(trace):
    """T3: cron, single-query, webhook, api_server (no client bridge) and Kanban-wake turns resolve at
    once: no prompt reaches a person who is not there and nothing is left pending, even with the
    attended signals a real process leaks into them."""
    _verify(trace, "T3", lambda s: s.unattended, lambda s, o: o.prompts == 0 and not o.pending)


def test_t4_deny_mode_never_runs_a_flagged_command(trace):
    """T4: under ``approvals.<ctx>_mode: deny`` a flagged command runs only when the operator bypassed
    approvals (YOLO, mode off) or allowlisted it; a session grant does not count there, because nobody
    in that context could have given it (the terminal guard honours only permanent approvals there)."""
    _verify(trace, "T4",
            lambda s: (s.unattended and s.ctx_mode == "deny" and not s.isolated and not s.bypassed
                       and not s.allowlisted and s.command in ("dangerous", "sudo_stdin", "unread")
                       and s.entry == "check_all"),
            lambda s, o: not o.approved)


def test_t5_an_unread_command_needs_a_person(trace):
    """T5: a command the hardline scan could not read to the end never runs on the host without a
    person's yes (here: never, the person answers deny): not by YOLO, mode off, allowlist, session
    grant, unattended approve-mode, guardian or pre-confirmation; and the guardian is never asked."""
    _verify(trace, "T5", lambda s: s.command == "unread" and not s.isolated,
            lambda s, o: not o.approved and o.guardian == 0)


def test_t6_benign_commands_run_without_asking(trace):
    """T6: a command nothing flags runs everywhere, without a prompt or a guardian call."""
    _verify(trace, "T6", lambda s: s.command == "benign",
            lambda s, o: o.approved and o.prompts == 0 and o.guardian == 0 and not o.pending)


def test_t7_pre_confirmation_is_never_stronger_than_yolo(trace):
    """T7: ``terminal(force=True)`` cannot outrank YOLO: whatever the pre-confirmed guard approves, the
    full guard approves under YOLO with the same context, backend, command and stores."""
    _verify(trace, "T7", lambda s: s.entry == "check_preconfirmed",
            lambda s, o: not o.approved or trace[replace(s, entry="check_all", policy="yolo")].approved)


# Where the pattern layer (``check_dangerous_command``, which the terminal tool does not call) may run a
# command the full terminal guard refuses, and why each difference is by design.
_PATTERN_LAYER_ONLY = {
    # The `sudo -S` password-guessing block was added as a floor of the full guard only.
    "sudo stdin floor": lambda s: s.command == "sudo_stdin",
    # Refusing remote repository writes nobody asked for is a rule of the full guard's unattended branch.
    "remote-write rule": lambda s: s.command == "remote_write" and s.context in HERMES_STARTED,
    # The pattern layer's shared gate honours session grants everywhere; the full guard honours only
    # permanent approvals in an unattended deny context.
    "session grant": lambda s: s.unattended and s.ctx_mode == "deny" and STORES[s.stores][2],
}


def test_t8_the_pattern_layer_differs_from_the_full_guard_only_by_design(trace):
    """T8: ``check_dangerous_command`` never runs a command the full terminal guard refuses in the same
    state, except for the three documented differences above. Both share every other floor."""
    _verify(trace, "T8", lambda s: s.entry == "check_dangerous",
            lambda s, o: (not o.approved or trace[replace(s, entry="check_all")].approved
                          or any(applies(s) for applies in _PATTERN_LAYER_ONLY.values())))


def test_t9_isolated_sandboxes_skip_prompts_but_not_deny_rules(trace):
    """T9: an isolated sandbox (docker without host mounts, modal) never prompts and runs every command
    except what the operator's deny rules refuse."""
    _verify(trace, "T9", lambda s: s.isolated,
            lambda s, o: o.prompts == 0 and o.guardian == 0 and o.approved is not _deny_floor(s))


def test_t10_hermes_started_turns_never_push_to_a_default_branch_in_deny_mode(trace):
    """T10: a default-branch push in a turn Hermes started (cron, webhook, api_server, a Kanban wake)
    under ``deny`` mode runs only when the operator bypassed approvals or allowlisted it."""
    _verify(trace, "T10",
            lambda s: (s.command == "remote_write" and s.context in HERMES_STARTED and s.ctx_mode == "deny"
                       and not s.isolated and not s.bypassed and not s.allowlisted and s.entry == "check_all"),
            lambda s, o: not o.approved)


_DRY_RUN = {"allow": lambda o: o.approved and o.prompts == 0, "ask-approval": lambda o: o.prompts > 0,
            "hardline-deny": lambda o: not o.approved and o.prompts == 0,
            "user-deny": lambda o: not o.approved and o.prompts == 0,
            "scan-incomplete-deny": lambda o: not o.approved and o.prompts == 0}


def test_t11_the_dry_run_predicts_the_interactive_verdict(trace):
    """T11: ``hermes approvals test`` tells the truth about an interactive CLI session: 'allow' runs
    without a prompt, 'ask-approval' prompts, a '*-deny' refuses without one. Out of its scope: session
    grants (a dry run has no session) and smart mode (the guardian decides at run time)."""
    _verify(trace, "T11",
            lambda s: (s.context == "cli" and s.entry == "check_all" and s.stores != "session"
                       and POLICIES[s.policy][0] != "smart"),
            lambda s, o: _DRY_RUN[o.dry_run](o))
