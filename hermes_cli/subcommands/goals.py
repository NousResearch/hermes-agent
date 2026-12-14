"""``hermes goals`` — keep, rank and retire goals without running them.

A thin renderer over ``hermes_cli.goals.portfolio``: no model call, no job and no turn. Linking a
chat records the link and shows that chat's ``/goal`` loop status read-only; starting a loop stays
an explicit ``/goal`` in that chat.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Callable

from hermes_cli.subcommands._shared import add_json_flag

_STATUS_MARK = {"active": "●", "paused": "⏸", "done": "✓", "retired": "⊘"}


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else ""


def _depth(goal, by_id: dict) -> int:
    depth, cursor = 0, goal.parent_id
    while cursor in by_id:
        depth, cursor = depth + 1, by_id[cursor].parent_id
    return depth


def _rollup_text(counts: dict[str, int]) -> str:
    if not counts:
        return ""
    parts = [f"{counts[s]} {s}" for s in ("active", "paused", "done", "retired") if counts.get(s)]
    return f"{sum(counts.values())} milestones: {', '.join(parts)}"


def _print_records(records, portfolio) -> None:
    by_id = {g.id: g for g in records}
    for goal in records:
        indent = "  " * _depth(goal, by_id)
        rolled = _rollup_text(portfolio.rollup(goal.id))
        extra = f"  [{rolled}]" if rolled else ""
        retired = f"  (retired {_when(goal.retired_at)}: {goal.retired_reason or 'no reason'})" if goal.retired_at else ""
        print(f"{indent}{_STATUS_MARK.get(goal.status, '?')} {goal.id}  {goal.title}{extra}{retired}")
        if goal.kind == "idea":
            print(f"{indent}    from {goal.origin}" + (f": {goal.evidence}" if goal.evidence else ""))


def _cmd_list(args, portfolio) -> int:
    kind = "idea" if args.ideas else "goal"
    records = portfolio.list_records(kind=kind, include_retired=args.all)
    if args.json:
        print(json.dumps([dict(g.to_dict(), rollup=portfolio.rollup(g.id)) for g in records], indent=2))
        return 0
    if not records:
        print("No ideas waiting." if args.ideas else
              "No tracked goals. Add one with: hermes goals add \"<title>\" --intent \"<why>\"")
        return 0
    print("Ideas (tentative; `hermes goals promote <id>` makes one a goal):" if args.ideas else "Tracked goals:")
    _print_records(records, portfolio)
    return 0


def _loop_status(session_id: str) -> str:
    from hermes_cli.goals.manager import load_goal

    state = load_goal(session_id)
    return f"/goal loop {state.status}: {state.goal}" if state else "no /goal loop"


def _cmd_show(args, portfolio) -> int:
    goal = portfolio.get(args.id)
    linked = portfolio.links(goal.id)
    if args.json:
        print(json.dumps(dict(goal.to_dict(), rollup=portfolio.rollup(goal.id), links=linked,
                              history=[e.__dict__ for e in portfolio.history(goal.id)]), indent=2))
        return 0
    print(f"{_STATUS_MARK.get(goal.status, '?')} {goal.title}   ({goal.kind} {goal.id}, revision {goal.revision})")
    if goal.intent:
        print(f"  Intent: {goal.intent}")
    print(f"  Status: {goal.status}" + (f" since {_when(goal.retired_at)}: {goal.retired_reason or 'no reason'}"
                                       if goal.retired_at else ""))
    if goal.parent_id:
        print(f"  Milestone of: {goal.parent_id}")
    if goal.kind == "idea" or goal.promoted_at:
        print(f"  Origin: {goal.origin}" + (f" ({goal.evidence})" if goal.evidence else ""))
    print(f"  Milestones: {_rollup_text(portfolio.rollup(goal.id)) or 'none'}")
    for sid in linked:
        print(f"  Linked chat {sid}: {_loop_status(sid)}")
    print("  History:")
    for event in portfolio.history(goal.id):
        print(f"    {_when(event.at)}  {event.action}" + (f"  {event.detail}" if event.detail else ""))
    return 0


def _cmd_add(args, portfolio) -> int:
    goal = portfolio.track(args.title, intent=args.intent or "", parent_id=args.parent)
    where = f" as a milestone of {goal.parent_id}" if goal.parent_id else ""
    print(f"Tracking {goal.id}: {goal.title}{where}. Nothing was started.")
    return 0


def _cmd_propose(args, portfolio) -> int:
    idea = portfolio.propose(args.title, origin=args.origin, evidence=args.evidence or "", intent=args.intent or "")
    print(f"Idea {idea.id} saved from {idea.origin}. It is not a goal until you run: hermes goals promote {idea.id}")
    return 0


def _cmd_promote(args, portfolio) -> int:
    goal, changed = portfolio.promote(args.id)
    print(f"Promoted {goal.id} to a goal: {goal.title}" if changed else f"{goal.id} is already a goal: {goal.title}")
    return 0


def _cmd_edit(args, portfolio) -> int:
    goal = portfolio.edit(args.id, title=args.title, intent=args.intent, expect_revision=args.expect_revision)
    print(f"Updated {goal.id} (revision {goal.revision}): {goal.title}")
    return 0


def _status_cmd(status: str) -> Callable:
    def run(args, portfolio) -> int:
        goal = portfolio.set_status(args.id, status)
        print(f"{goal.id} is {goal.status}: {goal.title}. Linked chats were not changed.")
        return 0
    return run


def _cmd_retire(args, portfolio) -> int:
    goal = portfolio.retire(args.id, args.reason or "")
    print(f"Retired {goal.id}: {goal.title}. History and links are kept; linked chats were not changed.")
    return 0


def _cmd_restore(args, portfolio) -> int:
    goal = portfolio.restore(args.id)
    print(f"Restored {goal.id} as {goal.status}: {goal.title}. Linked chats were not resumed.")
    return 0


def _cmd_nest(args, portfolio) -> int:
    goal = portfolio.set_parent(args.id, None if args.top else args.under)
    print(f"{goal.id} is now " + (f"a milestone of {goal.parent_id}." if goal.parent_id else "a top-level goal."))
    return 0


def _target_position(args, order: list[str], goal_id: str) -> int:
    here = order.index(goal_id)
    table = {"first": 0, "last": len(order) - 1, "up": here - 1, "down": here + 1}
    return table[args.step] if args.step else max(0, args.to - 1)


def _cmd_move(args, portfolio) -> int:
    goal = portfolio.get(args.id)
    current = [g.id for g in portfolio.list_records(kind=goal.kind, include_retired=True) if g.parent_id == goal.parent_id]
    expect = [s.strip() for s in args.expect_order.split(",") if s.strip()] if args.expect_order else None
    order = portfolio.reorder(goal.id, _target_position(args, current, goal.id), expect_order=expect)
    print(f"Moved {goal.id} to position {order.index(goal.id) + 1} of {len(order)}.")
    return 0


class RankSession:
    """Keyboard reorder of one sibling group: every move is painted at once, then written with the
    order on screen as its version; a refused write reloads the stored order (and titles)."""

    def __init__(self, portfolio, parent_id: str | None):
        self.portfolio, self.parent_id = portfolio, parent_id
        self.cursor, self.holding, self.message = 0, False, ""
        self.reload()

    def reload(self) -> None:
        held = self.rows[self.cursor].id if getattr(self, "rows", None) else None
        self.rows = [g for g in self.portfolio.list_records(kind="goal", include_retired=True)
                     if g.parent_id == self.parent_id]
        ids = [g.id for g in self.rows]
        self.cursor = ids.index(held) if held in ids else min(self.cursor, max(0, len(ids) - 1))

    def step(self, delta: int) -> None:
        target = self.cursor + delta
        if not 0 <= target < len(self.rows):
            return
        if not self.holding:
            self.cursor = target
            return
        seen = [g.id for g in self.rows]
        moved = self.rows.pop(self.cursor)
        self.rows.insert(target, moved)
        self.cursor = target
        try:
            self.portfolio.reorder(moved.id, target, expect_order=seen)
            self.message = f"Moved to position {target + 1}."
        except self.portfolio.PortfolioConflict:
            self.holding = False
            self.reload()
            self.message = "The order changed elsewhere; reloaded it. Your move was not saved."

    def toggle(self) -> None:
        self.holding = bool(self.rows) and not self.holding
        self.message = "Holding: arrows move it, Space drops it." if self.holding else ""


def _rank_screen(stdscr, session: RankSession) -> None:
    import curses

    from hermes_cli.curses_ui import NAV_CANCEL, NAV_DOWN, NAV_INTERRUPT, NAV_SELECT, NAV_TOGGLE, NAV_UP, read_menu_key

    curses.curs_set(0)
    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        stdscr.addnstr(0, 0, "Rank goals  (↑/↓ select · Space pick up/drop · q done)", max_x - 1, curses.A_BOLD)
        for i, goal in enumerate(session.rows[: max_y - 3]):
            mark = ("⇕ " if session.holding else "› ") if i == session.cursor else "  "
            attr = curses.A_REVERSE if i == session.cursor else curses.A_NORMAL
            line = f"{mark}{i + 1}. {_STATUS_MARK.get(goal.status, '?')} {goal.title}"
            stdscr.addnstr(i + 2, 0, line, max_x - 1, attr)
        stdscr.addnstr(max_y - 1, 0, session.message, max_x - 1, curses.A_DIM)
        stdscr.refresh()
        action = read_menu_key(stdscr)
        if action in (NAV_UP, NAV_DOWN):
            session.step(-1 if action == NAV_UP else 1)
        elif action in (NAV_TOGGLE, NAV_SELECT):
            session.toggle()
        elif action in (NAV_CANCEL, NAV_INTERRUPT):
            return


def _cmd_rank(args, portfolio) -> int:
    if not sys.stdin.isatty():
        print("`hermes goals rank` needs a terminal; use `hermes goals move` in scripts.", file=sys.stderr)
        return 2
    import curses

    parent = portfolio.get(args.parent).id if args.parent else None
    session = RankSession(portfolio, parent)
    curses.wrapper(_rank_screen, session)
    print("Stored order:")
    for i, goal in enumerate(RankSession(portfolio, parent).rows, start=1):
        print(f"  {i}. {goal.title}")
    return 0


def _cmd_link(args, portfolio) -> int:
    goal = portfolio.link_session(args.id, args.session)
    print(f"Linked chat {args.session} to {goal.id} ({_loop_status(args.session)}; not changed).")
    return 0


def _cmd_unlink(args, portfolio) -> int:
    goal = portfolio.unlink_session(args.id, args.session)
    print(f"Unlinked chat {args.session} from {goal.id}.")
    return 0


class _Cancelled(Exception):
    """Ctrl-C or end of input during a starter: nothing is saved."""


def _ask(question: str, default: str = "") -> str:
    from hermes_cli.cli_output import line_input

    suffix = f" [{default}]" if default else ""
    try:
        value = line_input(f"  {question}{suffix}: ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        raise _Cancelled from None
    return value or default


def _confirm(question: str, default: bool) -> bool:
    from agent.i18n import t

    answer = _ask(f"{question} ({t('cli.shared.yes_no_default_yes' if default else 'cli.shared.yes_no_default_no')})")
    if not answer:
        return default
    yes_initial = t("cli.shared.yes_initial").strip().lower()
    return answer.lower().startswith(("y", yes_initial) if yes_initial else "y")


def _pick_starter(starters) -> str | None:
    from agent.i18n import t
    from hermes_cli.curses_ui import curses_single_select

    index = curses_single_select(t("goal_starters.pick_title"), [starters.label(s) for s in starters.STARTERS],
                                 cancel_label=t("goal_starters.cancel"))
    return None if index is None else starters.STARTERS[index]


def _starter_plan(args, starters, interactive: bool):
    from agent.i18n import t

    name = args.starter or (_pick_starter(starters) if interactive else None)
    if name is None:
        return None
    title = args.title or ""
    if name in (starters.CUSTOM, starters.TRACK_ONLY) and not title and interactive:
        title = _ask(t(f"goal_starters.{name}.title_question"))
    answer, asked = args.answer or "", starters.question(name)
    if asked and not answer and interactive:
        answer = _ask(asked, starters.default_answer(name))
    return starters.preview(name, answer=answer, title=title)


def _print_preview(plan) -> None:
    from agent.i18n import t

    print(f"\n  {t('goal_starters.preview_heading')}")
    print(f"    {t('goal_starters.preview_goal')}: {plan.title}")
    if not plan.first_step:
        print(f"    {t('goal_starters.track.preview_note')}")
        return
    print(f"    {t('goal_starters.preview_success')}: {plan.success}")
    print(f"    {t('goal_starters.preview_first_step')}: {plan.first_step}")
    print(f"      ({t('goal_starters.preview_first_step_note')})")
    print(f"    {t('goal_starters.preview_data')}: {plan.data_needed}\n")


def _cmd_start(args, portfolio) -> int:
    from agent.i18n import t
    from hermes_cli.goals import starters

    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.json
    try:
        plan = _starter_plan(args, starters, interactive)
        if plan is None and not interactive:
            print(t("goal_starters.needs_terminal", keys=" | ".join(starters.STARTERS)), file=sys.stderr)
            return 2
        if plan is None:
            print(t("goal_starters.not_kept"))
            return 0
        if args.preview:
            if args.json:
                print(json.dumps(plan.to_dict(), indent=2))
            else:
                _print_preview(plan)
            return 0
        if interactive:
            _print_preview(plan)
            if not _confirm(t("goal_starters.confirm_keep"), True):
                print(t("goal_starters.not_kept"))
                return 0
        add_step = bool(plan.first_step) and (
            _confirm(t("goal_starters.confirm_first_step"), True) if interactive and args.first_step is None
            else bool(args.first_step))
    except _Cancelled:
        print(t("goal_starters.not_kept"))
        return 130
    goal, step = starters.keep(plan, add_first_step=add_step)
    if args.json:
        print(json.dumps({"goal": goal.to_dict(), "first_step": step.to_dict() if step else None,
                          "scheduled_anything": False}, indent=2))
        return 0
    print(t("goal_starters.kept_with_step", id=goal.id, title=goal.title, step_id=step.id) if step
          else t("goal_starters.kept", id=goal.id, title=goal.title))
    if plan.first_step and not step:
        print(t("goal_starters.first_step_skipped", id=goal.id))
    print(t("goal_starters.nothing_started"))
    return 0


_HANDLERS: dict[str, Callable] = {
    "list": _cmd_list, "show": _cmd_show, "add": _cmd_add, "propose": _cmd_propose, "promote": _cmd_promote,
    "edit": _cmd_edit, "pause": _status_cmd("paused"), "activate": _status_cmd("active"), "done": _status_cmd("done"),
    "retire": _cmd_retire, "restore": _cmd_restore, "nest": _cmd_nest, "move": _cmd_move, "rank": _cmd_rank,
    "link": _cmd_link, "unlink": _cmd_unlink, "start": _cmd_start,
}


def cmd_goals(args: argparse.Namespace) -> int:
    from hermes_cli.goals import portfolio

    action = getattr(args, "goals_action", None) or "list"
    if action == "list" and not hasattr(args, "ideas"):
        args.ideas, args.all, args.json = False, False, getattr(args, "json", False)
    try:
        return _HANDLERS[action](args, portfolio)
    except portfolio.PortfolioConflict as exc:
        print(f"Conflict: {exc}", file=sys.stderr)
        current = exc.current.to_dict() if isinstance(exc.current, portfolio.TrackedGoal) else exc.current
        print(json.dumps({"current": current}), file=sys.stderr)
        return 3
    except portfolio.PortfolioError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("id", help="Goal or idea id (a unique prefix is enough)")


def _build_list_show(sub) -> None:
    p = sub.add_parser("list", help="List tracked goals and their milestones")
    p.add_argument("--all", action="store_true", help="Include retired goals")
    p.add_argument("--ideas", action="store_true", help="List tentative ideas instead of goals")
    add_json_flag(p, "Print JSON")
    p = sub.add_parser("show", help="Show a goal's intent, milestones, linked chats and history")
    _id(p)
    add_json_flag(p, "Print JSON")


def _build_create(sub) -> None:
    p = sub.add_parser("add", help="Track a goal without starting anything")
    p.add_argument("title")
    p.add_argument("--intent", help="Why it matters or what done looks like")
    p.add_argument("--parent", help="Make it a milestone of this goal")
    p = sub.add_parser("propose", help="Save a tentative idea with its origin; it stays an idea until promoted")
    p.add_argument("title")
    p.add_argument("--origin", required=True, help="Who or what suggested it (e.g. an installed plugin's name)")
    p.add_argument("--evidence", help="What it was inferred from")
    p.add_argument("--intent")
    p = sub.add_parser("promote", help="Make an idea one of your goals (safe to repeat)")
    _id(p)
    p = sub.add_parser("edit", help="Change a goal's title or intent")
    _id(p)
    p.add_argument("--title")
    p.add_argument("--intent")
    p.add_argument("--expect-revision", type=int, help="Refuse if the goal changed since this revision")


def _build_lifecycle(sub) -> None:
    for name, help_text in (("pause", "Mark a goal paused (its milestones and siblings keep their status)"),
                            ("activate", "Mark a goal active again"), ("done", "Mark a goal done"),
                            ("restore", "Bring back a retired goal with its previous status")):
        _id(sub.add_parser(name, help=help_text))
    p = sub.add_parser("retire", help="Archive a goal you are no longer pursuing, keeping its history")
    _id(p)
    p.add_argument("--reason", help="Why it was retired")
    p = sub.add_parser("nest", help="Move a goal under another goal, or back to the top level")
    _id(p)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--under", help="New parent goal id")
    where.add_argument("--top", action="store_true", help="Make it a top-level goal")


def _build_order_links(sub) -> None:
    p = sub.add_parser("move", help="Change a goal's priority among its siblings")
    _id(p)
    to = p.add_mutually_exclusive_group(required=True)
    to.add_argument("--to", type=int, help="1-based position")
    for step in ("up", "down", "first", "last"):
        to.add_argument(f"--{step}", dest="step", action="store_const", const=step)
    p.add_argument("--expect-order", help="Comma-separated sibling ids as you last saw them; refuse if changed")
    p = sub.add_parser("rank", help="Reorder goals with the keyboard (top level, or the milestones of --parent)")
    p.add_argument("--parent", help="Rank this goal's milestones instead")
    for name, help_text in (("link", "Link a chat whose /goal loop works toward this goal (starts nothing)"),
                            ("unlink", "Remove a chat link")):
        p = sub.add_parser(name, help=help_text)
        _id(p)
        p.add_argument("session", help="Session id of the chat")


def _build_start(sub) -> None:
    p = sub.add_parser("start", help="Turn a vague ambition into a tracked goal with one first step (starts nothing)",
                       description="Pick a starter, answer one question, and preview what success looks like, the "
                                   "first step and the data it needs before anything is saved. The first step is a "
                                   "milestone you can decline; nothing is scheduled, booked or run.")
    p.add_argument("starter", nargs="?",
                   help="writing, learning, moving, custom or track (omit in a terminal to pick one)")
    p.add_argument("--title", help="Goal title (custom and track)")
    p.add_argument("--answer", help="Answer to the starter's question")
    step = p.add_mutually_exclusive_group()
    step.add_argument("--first-step", dest="first_step", action="store_const", const=True,
                      help="Add the first step as a milestone without asking")
    step.add_argument("--no-first-step", dest="first_step", action="store_const", const=False,
                      help="Keep the goal but decline the first step")
    p.add_argument("--preview", action="store_true", help="Show the preview and save nothing")
    add_json_flag(p, "Print JSON (never prompts)")


def build_goals_parser(subparsers) -> None:
    """Attach ``hermes goals`` to ``subparsers``."""
    parser = subparsers.add_parser(
        "goals", help="Keep, rank and retire goals without running them",
        description="A profile-local list of goals you are keeping. Nothing here starts a model turn, a "
                    "job or a /goal loop; link chats to see their loops, and start one with /goal in a chat.")
    add_json_flag(parser, "Print JSON (with no action: the goal list)")
    sub = parser.add_subparsers(dest="goals_action")
    _build_list_show(sub)
    _build_create(sub)
    _build_lifecycle(sub)
    _build_order_links(sub)
    _build_start(sub)
    parser.set_defaults(func=cmd_goals)
