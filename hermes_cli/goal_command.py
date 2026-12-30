"""The CLI's /goal semantics, shared by every goal command surface.

Adapters supply authorization and schedule the returned prompt; this module alone
parses subcommands and mutates goal state. It never changes conversation history.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import logging
import re
from typing import Callable

from hermes_cli import goals
from persistence.core.errors import PersistenceError
from session_rules.automation import goal_round_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GoalCommandResult:
    output: str
    prompt: str | None = None
    kickoff: bool = False
    clear_pending: str | None = None
    # The goal round this command actually committed against. A consumer that drops
    # queued continuations must scope its purge to this round: the goal it names is
    # the one that was mutated, not whichever goal is current when the effect runs.
    # None means the command authorized no cleanup at all (no target, or refused).
    target_round: str | None = None
    error: bool = False


def resume_token(state, prompt: str) -> str:
    """Bind a Desktop resume to its round and the exact generated suffix after any file refs."""
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    return f"{state.created_at}:{state.resumed_at}:{len(prompt)}:{digest}"


def refresh_resume(mgr, text: str, token: str, *, media: bool = False) -> str | None:
    """None cancels only a verified generated prompt with no remaining user content."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?):([1-9][0-9]{0,8}):([a-f0-9]{64})", token)
    if not match:
        return text
    size = int(match[3])
    prefix, generated = text[:-size], text[-size:]
    if len(generated) != size or hashlib.sha256(generated.encode()).hexdigest() != match[4]:
        return text
    # Desktop prepends context references. Any other prefix is an edit, not a generated send.
    if prefix and not re.fullmatch(r"(?:@\w+:[^\n]+\n)+\n", prefix):
        return text
    if mgr.state and resume_token(mgr.state, generated) == token and (prompt := mgr.next_continuation_prompt()):
        return prefix + prompt
    return prefix.removesuffix("\n\n") or ("What's in this attachment?" if media else None)


def _english(key, default, **values):
    return default.format(**values)


def _status(mgr, arg, render):
    return GoalCommandResult(mgr.status_line())


def _show(mgr, arg, render):
    return GoalCommandResult(f"{mgr.status_line()}\n{mgr.render_contract()}")


def _pause(mgr, arg, render):
    # The round comes from the state the pause actually COMMITTED, not from a read taken before it:
    # pausing re-establishes the row, so the goal may move to a newer round in between and a
    # pre-captured round would ask cleanup to remove a continuation that no longer describes it.
    state = mgr.pause(reason="user-paused")
    return GoalCommandResult(
        render("gateway.goal.paused", "⏸ Goal paused: {goal}", goal=state.goal) if state
        else render("gateway.goal.no_goal_set", "No goal set."),
        clear_pending="pause" if state else None,
        target_round=goal_round_key(state) if state else None,
    )


# Most turns one ``/goal continue <N>`` round may grant.
_MAX_CONTINUE_TURNS = 1000


def _resume(mgr, arg, render):
    """``/goal resume|continue [N]``: keep unused turns or grant a new budget."""
    turns = int(arg) if arg else None
    if turns is not None and not 1 <= turns <= _MAX_CONTINUE_TURNS:
        return GoalCommandResult(render("gateway.goal.continue_range", "/goal continue: N must be 1-{max} turns.",
                                        max=_MAX_CONTINUE_TURNS), error=True)
    state = mgr.resume(max_turns=turns)
    if state is None:
        return GoalCommandResult(render("gateway.goal.no_resume", "No goal to resume."))
    resumed = render("gateway.goal.resumed", "▶ Goal resumed: {goal}", goal=state.goal)
    budget = render("gateway.goal.round_budget", "{turns} more turns before it pauses again.",
                    turns=state.max_turns - state.turns_used)
    # The round the resumed goal now stands in, captured AFTER the mutation committed. The
    # continuation this command enqueues is authorized for exactly this round: a replacement
    # landing before the event is built must not give the old prompt the new goal's authority.
    return GoalCommandResult(
        f"{resumed}\n{budget}", prompt=mgr.next_continuation_prompt(),
        target_round=mgr.target_round())


def _clear(mgr, arg, render):
    had = mgr.has_goal()
    # Captured BEFORE the clear: it names the goal this command is about to end, and the
    # cleanup below is scoped to it. An absent target authorizes no cleanup at all, so a
    # `/goal clear` with nothing to clear cannot reach a goal set after it was issued.
    round_key = mgr.target_round() if had else None
    mgr.clear()
    return GoalCommandResult(render("gateway.goal_cleared", "✓ Goal cleared.") if had else
                             render("gateway.no_active_goal", "No active goal."),
                             clear_pending="clear" if had else None,
                             target_round=round_key)


def _unwait(mgr, arg, render):
    return GoalCommandResult("▶ Wait barrier cleared — goal loop resumes." if mgr.stop_waiting()
                             else "No wait barrier set.")


def _wait(mgr, arg):
    if not arg:
        return GoalCommandResult("Usage: /goal wait <pid> [reason]", error=True)
    tokens = arg.split(None, 1)
    try:
        pid = int(tokens[0])
    except ValueError:
        return GoalCommandResult("/goal wait: <pid> must be an integer process id.", error=True)
    reason = tokens[1].strip() if len(tokens) > 1 else ""
    mgr.wait_on(pid, reason=reason)
    suffix = f" ({reason})" if reason else ""
    return GoalCommandResult(f"⏳ Goal parked on pid {pid}{suffix}. Loop pauses until it exits.")


# Value: a double- or single-quoted path (kept whole) or a bare comma-separated list.
_FREEZE_FLAG = re.compile(r"""--freeze(?:=|\s+)(?:"([^"]*)"|'([^']*)'|(\S+))\s*""")


def _gate_add(mgr, arg):
    # Leading ``--freeze <path>[,<path>]`` flags (repeatable); everything after them is the command.
    freeze: list[str] = []
    while match := _FREEZE_FLAG.match(arg):
        quoted = match.group(1) if match.group(1) is not None else match.group(2)
        values = [quoted] if quoted is not None else match.group(3).split(",")
        if not all(values):
            # Dropping it would add the gate with less protection than was asked for.
            raise ValueError("--freeze needs a path")
        freeze.extend(values)
        arg = arg[match.end():]
    gate = mgr.add_gate(arg, freeze=freeze) if freeze else mgr.add_gate(arg)
    frozen = (f" Frozen: {', '.join(gate.frozen)} (any edit to them fails the gate)." if freeze else "")
    return GoalCommandResult(f"⚿ Gate added: $ {gate.command} "
                             f"({gate.max_retries} retries, {gate.timeout_seconds}s timeout). "
                             f"It must pass before the goal can complete.{frozen}")


def _gate_remove(mgr, arg):
    return GoalCommandResult(f"✓ Gate removed: $ {mgr.remove_gate(int(arg))}")


def _gate_clear(mgr, arg):
    count = mgr.clear_gates()
    return GoalCommandResult(f"✓ Cleared {count} gate{'s' if count != 1 else ''}.")


def _subgoals(mgr, arg, render):
    if not mgr.has_goal():
        if mgr.authority_invalid:
            raise goals.GoalStoreUnavailable(
                "Goal state could not be read back; cannot report the goal until it is")
        return GoalCommandResult(render("gateway.subgoal.no_goal", "No active goal. Set one with /goal <text>."))
    return GoalCommandResult(f"{mgr.status_line()}\n{mgr.render_subgoals()}")


def _subgoal_add(mgr, arg, render):
    if not arg:
        return GoalCommandResult("Usage: /goal add <criterion> (use /goal -- <text> for a goal that starts with 'add')",
                                 error=True)
    text = mgr.add_subgoal(arg)
    return GoalCommandResult(render("gateway.subgoal.added", "✓ Added subgoal {index}: {text}",
                                    index=len(mgr.state.subgoals), text=text))


def _subgoal_remove(mgr, arg, render):
    if arg.lower() == "all":
        count = mgr.clear_subgoals()
        if not count:
            return GoalCommandResult(render("gateway.subgoal.none_to_clear", "No subgoals to clear."))
        key = "gateway.subgoal.cleared_one" if count == 1 else "gateway.subgoal.cleared_other"
        return GoalCommandResult(render(key, "✓ Cleared {count} subgoal" + ("." if count == 1 else "s."), count=count))
    try:
        index = int(arg)
    except ValueError:
        return GoalCommandResult("Usage: /goal remove <N|all> (N is the 1-based subgoal number from /goal subgoals; "
                                 "use /goal -- <text> for a goal that starts with 'remove')", error=True)
    removed = mgr.remove_subgoal(index)
    return GoalCommandResult(render("gateway.subgoal.removed", "✓ Removed subgoal {index}: {text}",
                                    index=index, text=removed))


# The /subgoal forms as /goal verbs: ``add <text>``, ``remove <N|all>``, bare ``subgoals`` lists them.
_SUBGOAL_HANDLERS = {"add": _subgoal_add, "remove": _subgoal_remove}

_GATE_HANDLERS = {"add": _gate_add, "remove": _gate_remove, "rm": _gate_remove, "clear": _gate_clear}
_EXACT_HANDLERS = {
    "": _status, "status": _status, "show": _show, "pause": _pause,
    "resume": _resume, "continue": _resume, "unpause": _resume,
    # Without "cancel" here, `/goal cancel` REPLACED the goal with the objective "cancel" and kicked off work on it.
    "clear": _clear, "stop": _clear, "done": _clear, "cancel": _clear, "unwait": _unwait, "subgoals": _subgoals,
}
# Non-destructive control verbs: with trailing words the verb still wins, so
# `/goal resume last goal` resumes instead of silently replacing the goal text.
# clear/stop/done/cancel stay out — guessing wrong would end a goal the user meant to keep.
_BARE_CONTROL_VERBS = frozenset({"resume", "continue", "unpause", "pause", "status", "show", "unwait", "subgoals"})
_RESUME_VERBS = frozenset({"resume", "continue", "unpause"})
_TURN_COUNT = re.compile(r"[+-]?\d+")
# First words that make a command goal control (the gateway busy path dispatches these).
_CONTROL_FIRST_WORDS = _BARE_CONTROL_VERBS | {"wait", "gate", *_SUBGOAL_HANDLERS}


def _bare_control(mgr, verb, rest, render):
    result = _EXACT_HANDLERS[verb](mgr, "", render)
    return replace(result, output=result.output + (
        f"\n(ignored {rest!r}: a control command never sets goal text — use /goal -- <text> "
        "when the goal really starts with a control word.)"))


def _gate(mgr, arg, authorize_gate):
    if not arg or arg.lower() == "list":
        return GoalCommandResult(mgr.render_gates())
    tokens = arg.split(None, 1)
    verb, rest = tokens[0].lower(), tokens[1].strip() if len(tokens) > 1 else ""
    handler = _GATE_HANDLERS.get(verb)
    if handler is None or (verb == "clear" and rest) or (verb != "clear" and not rest):
        return GoalCommandResult("Usage: /goal gate [list | add [--freeze <path>] <command> | remove <N> | clear]",
                                 error=True)
    # Gates run shell commands without a later approval. The adapter must explicitly
    # authorize creation; recovery commands remain available to non-admin senders.
    if verb == "add" and (denial := authorize_gate()):
        return GoalCommandResult(denial, error=True)
    try:
        return handler(mgr, rest)
    except (RuntimeError, ValueError, IndexError) as exc:
        operation = "remove" if verb == "rm" else verb
        return GoalCommandResult(f"/goal gate {operation}: {exc}", error=True)


def _set(mgr, arg, *, drafting, last_user_message, render, progress):
    if drafting:
        if not arg:
            return GoalCommandResult("Usage: /goal draft <objective in plain language>", error=True)
        if progress is not None:
            progress("Drafting completion contract…")
        try:
            contract = goals.draft_contract(arg)
        except Exception as exc:
            logger.debug("goal draft failed: %s", exc)
            contract = None
        headline = arg
    else:
        headline, contract = goals.parse_contract(arg)
        contract = contract if not contract.is_empty() else None
    previous = mgr.state.goal if mgr.has_goal() else ""
    state = mgr.set(headline or arg, contract=contract)
    output = render("gateway.goal.set", "⊙ Goal set ({budget}-turn budget): {goal}",
                    budget=state.max_turns, goal=state.goal)
    if previous and previous != state.goal:
        output += f"\n(replaced the previous goal)\n  was: {previous}"
    if state.has_contract():
        label = "Drafted completion contract:" if drafting else "Completion contract:"
        output += f"\n{label}\n{state.contract.render_block()}"
    if drafting:
        output += ("\nTighten any field by re-setting the goal with inline lines "
                   "(e.g. verify: <command>), then /goal resume. Use /goal show to review."
                   if state.has_contract() else
                   "\nCouldn't draft a contract (aux model unavailable) — running as a "
                   "free-form goal. The per-turn judge still applies.")
    else:
        against = " against the contract above" if state.has_contract() else ""
        output += (f"\nAfter each turn, a judge model checks if the goal is done{against}. "
                   "Hermes keeps working until it is, you pause/clear it, or the budget is "
                   "exhausted. Use /goal status, /goal show, /goal pause, /goal resume, /goal clear.")
    return GoalCommandResult(output, goals.goal_kick_prompt(state.goal, last_user_message), kickoff=True)


def is_subgoal_form(arg: str) -> bool:
    """Whether this /goal command is a /subgoal form (``add``, ``remove``, ``subgoals``): the
    gateway gates it on the ``goal-add`` slash permission too."""
    words = arg.strip().split(None, 1)
    return bool(words) and (words[0].lower() in _SUBGOAL_HANDLERS or words[0].lower() == "subgoals")


def is_goal_control(arg: str) -> bool:
    """Whether this command controls an existing goal rather than replacing it."""
    normalized = arg.strip().lower()
    first = normalized.split(None, 1)[0] if normalized else ""
    return normalized in _EXACT_HANDLERS or first in _CONTROL_FIRST_WORDS


def dispatch_goal_command(
    mgr: goals.GoalManager, arg: str, *, authorize_gate: Callable[[], str | None],
    last_user_message=None, render: Callable = _english,
    progress: Callable[[str], None] | None = None,
) -> GoalCommandResult:
    """Apply one command. ``authorize_gate`` returns a denial or None (explicit approval).

    Synchronous like GoalManager: async adapters run this off-loop with copied
    ContextVars so draft credentials and persisted I/O stay in the caller's profile.
    """
    arg = arg.strip()
    tokens = arg.split(None, 1)
    verb = tokens[0].lower() if tokens else ""
    rest = tokens[1].strip() if len(tokens) > 1 else ""
    prefix = "Invalid goal"
    try:
        # A manager whose authority was invalidated holds a DROPPED state, which looks exactly like
        # "this session has no goal". Every handler below interprets absence, so establish which one
        # it is before any of them can tell the user there is nothing to clear, edit or inspect.
        if mgr.authority_invalid:
            mgr.refresh()
            if mgr.authority_invalid:
                # The row could not be read back. Reporting "no active goal" here would invite the
                # user to replace a goal that may still exist, so say the state is unavailable.
                raise goals.GoalStoreUnavailable(
                    "Goal state is unavailable. Try again when the session store is available."
                )
        if verb == "--":
            # Verbatim goal text for goals that start with a control word (`/goal -- pause the cron`).
            return _set(mgr, rest, drafting=False, last_user_message=last_user_message,
                        render=render, progress=progress)
        if handler := _EXACT_HANDLERS.get(arg.lower()):
            return handler(mgr, "", render)
        # A count, signed or not, is a count: `continue -1` is refused, never a bare resume.
        if verb in _RESUME_VERBS and _TURN_COUNT.fullmatch(rest):
            return _resume(mgr, rest, render)
        if verb in _BARE_CONTROL_VERBS:
            return _bare_control(mgr, verb, rest, render)
        if verb == "wait":
            prefix = "/goal wait"
            return _wait(mgr, rest)
        if verb == "gate":
            prefix = "/goal gate"
            return _gate(mgr, rest, authorize_gate)
        if subgoal_handler := _SUBGOAL_HANDLERS.get(verb):
            prefix = f"/goal {verb}"
            if not mgr.has_goal():
                return _subgoals(mgr, "", render)
            return subgoal_handler(mgr, rest, render)
        return _set(mgr, rest if verb == "draft" else arg,
                    drafting=verb == "draft", last_user_message=last_user_message,
                    render=render, progress=progress)
    except goals.GoalStoreUnavailable as exc:
        # A known noncommit: nothing landed and the cache was reconciled. Reported as an
        # error with no cleanup and no continuation, because a command that did not
        # commit must not authorize either. The cause stays in the message so the user
        # learns it was the store, not a stale edit.
        return GoalCommandResult(f"/goal: {exc}", error=True)
    except goals.GoalSuperseded as exc:
        # Another writer won the row. Nothing of this command landed and the manager has already
        # reconciled to what stands, so this is a conflict to retry, not a failed store write.
        return GoalCommandResult(f"/goal: {exc}", error=True)
    except (goals.GoalOutcomeUnknown, PersistenceError) as exc:
        # Uncertain: the store raised without proving the write stored nothing, so it may have
        # committed. Say exactly that — not "not saved", which would deny a write that landed —
        # and request no effect, because a result whose outcome is unknown authorizes nothing.
        return GoalCommandResult(
            f"/goal: the goal store could not confirm this change ({exc}); check /goal status "
            "before repeating it.", error=True)
    except (RuntimeError, ValueError, IndexError) as exc:
        output = (render("gateway.goal.invalid", "Invalid goal: {error}", error=str(exc))
                  if prefix == "Invalid goal" else f"{prefix}: {exc}")
        return GoalCommandResult(output, error=True)
