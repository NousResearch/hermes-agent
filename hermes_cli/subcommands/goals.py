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
from datetime import date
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


def _amount(value: float, unit: str) -> str:
    return f"{value:,.10g} {unit}".strip()


def _forecast_lines(measured, forecast) -> list[str]:
    """The goal view's target section: what is known, the projected range or why there is none."""
    if measured.target is None and not measured.observations:
        return []
    unit = measured.unit
    lines = [f"  Target: {_amount(measured.target, unit)}" if measured.target is not None else "  Target: none set"]
    if measured.observations:
        latest = measured.observations[-1]
        lines.append(f"  Observations: {len(measured.observations)}, latest {_amount(latest.value, unit)} "
                     f"on {latest.on.isoformat()}")
    if forecast.status == "projected":
        when = (forecast.earliest.isoformat() if forecast.earliest == forecast.latest
                else f"between {forecast.earliest.isoformat()} and {forecast.latest.isoformat()}")
        lines.append(f"  Forecast: reaches {_amount(measured.target, unit)} {when}")
        lines.append(f"    Pace: overall {_amount(round(forecast.overall_rate, 2), unit)}/day, "
                     f"latest interval {_amount(round(forecast.recent_rate, 2), unit)}/day")
        if forecast.drift_text:
            lines.append(f"    Drift: {forecast.drift_text}")
        lines.append("    Assumptions:")
        lines.extend(f"      - {text}" for text in forecast.assumptions)
    elif forecast.status == "reached":
        lines.append("  Forecast: target reached")
    else:
        lines.append(f"  Forecast: insufficient trend. {forecast.reason}")
    return lines


def _cmd_target(args, portfolio) -> int:
    goal = portfolio.set_target(args.id, args.value, unit=args.unit or "")
    print(f"Target for {goal.id}: {_amount(portfolio.measurement(goal.id).target, args.unit or '')}. "
          f"Record progress with: hermes goals observe {goal.id} <value>")
    return 0


def _cmd_observe(args, portfolio) -> int:
    try:
        on = date.fromisoformat(args.on) if args.on else date.today()
    except ValueError:
        raise portfolio.PortfolioError(f"--on must be a date like 2026-03-31, not {args.on!r}.") from None
    goal = portfolio.observe(args.id, args.value, on=on)
    measured, forecast = portfolio.measurement(goal.id), portfolio.forecast(goal.id)
    print(f"Recorded {_amount(args.value, measured.unit)} for {goal.id} on {on.isoformat()}.")
    for line in _forecast_lines(measured, forecast):
        if line.lstrip().startswith(("Forecast:", "Drift:")):
            print(line.strip())
    return 0


def _cmd_show(args, portfolio) -> int:
    goal = portfolio.get(args.id)
    linked = portfolio.links(goal.id)
    if args.json:
        measured = portfolio.measurement(goal.id)
        print(json.dumps(dict(goal.to_dict(), rollup=portfolio.rollup(goal.id), links=linked,
                              history=[e.__dict__ for e in portfolio.history(goal.id)],
                              target=measured.target, unit=measured.unit,
                              observations=[{"on": o.on.isoformat(), "value": o.value} for o in measured.observations],
                              forecast=portfolio.forecast(goal.id).to_dict()), indent=2))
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
    for line in _forecast_lines(portfolio.measurement(goal.id), portfolio.forecast(goal.id)):
        print(line)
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


_HANDLERS: dict[str, Callable] = {
    "list": _cmd_list, "show": _cmd_show, "add": _cmd_add, "propose": _cmd_propose, "promote": _cmd_promote,
    "edit": _cmd_edit, "pause": _status_cmd("paused"), "activate": _status_cmd("active"), "done": _status_cmd("done"),
    "retire": _cmd_retire, "restore": _cmd_restore, "nest": _cmd_nest, "move": _cmd_move, "rank": _cmd_rank,
    "link": _cmd_link, "unlink": _cmd_unlink, "target": _cmd_target, "observe": _cmd_observe,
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


def _build_measure(sub) -> None:
    p = sub.add_parser("target", help="Give a goal a measurable target (e.g. 10000 --unit USD)")
    _id(p)
    p.add_argument("value", type=float, help="The number that means done")
    p.add_argument("--unit", help="Label shown with values (no conversion, no account link)")
    p = sub.add_parser("observe", help="Record where a measurable goal stands on a date")
    _id(p)
    p.add_argument("value", type=float, help="The measured value on that date")
    p.add_argument("--on", help="Date of the observation (YYYY-MM-DD; default today). Same date replaces.")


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
    _build_measure(sub)
    parser.set_defaults(func=cmd_goals)
