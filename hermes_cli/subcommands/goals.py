"""``hermes goals`` — keep, rank and retire goals without running them.

A thin renderer over ``hermes_cli.goals.portfolio``: no model call, no job and no turn. Linking a
chat records the link and shows that chat's ``/goal`` loop status read-only; starting a loop stays
an explicit ``/goal`` in that chat.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable

from hermes_cli.subcommands._shared import add_json_flag

_STATUS_MARK = {"active": "●", "paused": "⏸", "done": "✓", "retired": "⊘"}


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else ""


def _date_arg(text: str) -> float:
    """``--date``: a real calendar day, checked when the command line is read."""
    try:
        return time.mktime(time.strptime(text, "%Y-%m-%d"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date; use YYYY-MM-DD (e.g. 2026-03-01)") from None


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


def _view_json(view, dossier) -> dict:
    return dict(view.ref.__dict__, available=view.available, state=view.state, updated_at=view.updated_at,
                shared_with=dossier.shared_with(view.ref))


def _cmd_show(args, portfolio) -> int:
    from hermes_cli.goals import dossier

    goal = portfolio.get(args.id)
    linked = portfolio.links(goal.id)
    views = dossier.inspect_all(goal.id)
    if args.json:
        print(json.dumps(dict(goal.to_dict(), rollup=portfolio.rollup(goal.id), links=linked,
                              work=[_view_json(v, dossier) for v in views],
                              momentum=dossier.momentum(goal.id).__dict__,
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
    _print_momentum(dossier.momentum(goal.id))
    _print_work(views, dossier)
    print("  Recent updates:")
    for at, text in dossier.recent_updates(goal.id):
        print(f"    {_when(at)}  {text}")
    if args.history:
        print("  History:")
        for event in portfolio.history(goal.id):
            print(f"    {_when(event.at)}  {event.action}" + (f"  {event.detail}" if event.detail else ""))
    return 0


def _print_momentum(m) -> None:
    last = f", last {_when(m.last_progress_at)}" if m.last_progress_at else ""
    print(f"  Progress: {m.progress} milestone{'s' if m.progress != 1 else ''} or outcome"
          f"{'s' if m.progress != 1 else ''}{last}")
    if m.activity_chats:
        verdict = f", last verdict {m.last_verdict}" if m.last_verdict else ""
        print(f"  Activity: {m.activity_turns} /goal turns in {m.activity_chats} linked chat"
              f"{'s' if m.activity_chats != 1 else ''}{verdict} (activity is not progress)")


def _home_relative(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if home not in ("", "/") and path.startswith(home + os.sep) else path


def _print_work(views, dossier) -> None:
    if not views:
        print("  Linked work: none (hermes goals link <id> <chat id | report:<path> | card:<id> | job:<id>>)")
        return
    print("  Linked work:")
    for view in views:
        ref = view.ref
        role = "owned" if ref.owned else "linked"
        where = _home_relative(ref.ref) if ref.kind == "report" else ref.ref
        name = f"{ref.label} ({where})" if ref.label and ref.label != ref.ref else ref.ref
        others = dossier.shared_with(ref)
        print(f"    {'✓' if view.available else '✗'} {dossier.KIND_NAMES[ref.kind]} {name}  [{role}] {view.state}"
              + (f"; also linked by {', '.join(others)}" if others else ""))
        if ref.last_error:
            print(f"        {ref.last_action} on {_when(ref.last_action_at)}: {ref.last_error}")
        elif ref.last_action:
            print(f"        {ref.last_action} on {_when(ref.last_action_at)}")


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


def _print_outcomes(outcomes) -> None:
    from hermes_cli.goals.dossier import KIND_NAMES

    for outcome in outcomes:
        ref = outcome.ref
        detail = outcome.error or outcome.note
        print(f"  {outcome.action:9} {KIND_NAMES[ref.kind]} {ref.label or ref.ref}" + (f"  ({detail})" if detail else ""))


def _cmd_retire(args, portfolio) -> int:
    from hermes_cli.goals import dossier

    outcomes = dossier.retire(args.id, args.reason or "", pause_owned=args.pause_owned)
    goal = portfolio.get(args.id)
    print(f"Retired {goal.id}: {goal.title}. History and links are kept; linked chats were not changed.")
    if outcomes:
        print("Linked work:")
        _print_outcomes(outcomes)
    failed = [o for o in outcomes if o.action == "failed"]
    if failed:
        print(f"{len(failed)} write(s) failed; `hermes goals show {goal.id}` keeps listing them.", file=sys.stderr)
    return 1 if failed else 0


def _cmd_resolve(args, portfolio) -> int:
    from hermes_cli.goals import dossier

    outcome = dossier.resolve(args.id, args.ref, args.action)
    _print_outcomes([outcome])
    return 1 if outcome.action == "failed" else 0


def _cmd_progress(args, portfolio) -> int:
    from hermes_cli.goals import dossier

    goal = portfolio.get(args.id)
    if args.add:
        entry, created = dossier.record_progress(goal.id, args.add, key=args.key, at=args.date)
        print(f"Recorded {entry.key} for {goal.id}." if created else f"{entry.key} was already recorded; unchanged.")
    for key, retracted in ((args.retract, True), (args.reinstate, False)):
        if key:
            entry = dossier.correct_progress(goal.id, key, retracted=retracted)
            print(f"{'Retracted' if retracted else 'Reinstated'} {entry.key}.")
    _print_momentum(dossier.momentum(goal.id))
    for entry in dossier.progress_entries(goal.id):
        mark = "✗ retracted" if entry.retracted else "✓"
        print(f"    {_when(entry.at)}  {mark}  {entry.key}: {entry.summary}  (from {entry.source})")
    return 0


def _cmd_brief(args, portfolio) -> int:
    from hermes_cli.goals import dossier

    ref, text = dossier.open_briefing(args.id, args.report)
    print(f"── {ref.label or ref.ref}  ({_home_relative(ref.ref)})")
    print(text.rstrip("\n"))
    return 0


def _cmd_restore(args, portfolio) -> int:
    goal = portfolio.restore(args.id)
    print(f"Restored {goal.id} as {goal.status}: {goal.title}. Linked chats were not resumed.")
    return 0


def _cmd_nest(args, portfolio) -> int:
    goal = portfolio.set_parent(args.id, None if args.top else args.under)
    print(f"{goal.id} is now " + (f"a milestone of {goal.parent_id}." if goal.parent_id else "a top-level goal."))
    return 0


def _cmd_move(args, portfolio) -> int:
    expect = [s.strip() for s in args.expect_order.split(",") if s.strip()] if args.expect_order else None
    goal = portfolio.get(args.id)
    order = portfolio.reorder(goal.id, args.step or max(0, args.to - 1), expect_order=expect)
    print(f"Moved {goal.id} to position {order.index(goal.id) + 1} of {len(order)}.")
    return 0


class RankSession:
    """Keyboard reorder of one sibling group. ``step`` changes only the rows on screen and queues
    the write; the screen paints it, then ``flush`` writes it with the order the user saw as its
    version. A refused write reloads the stored order (and titles) and drops the queued move."""

    def __init__(self, portfolio, parent_id: str | None):
        self.portfolio, self.parent_id = portfolio, parent_id
        self.cursor, self.holding, self.message, self.scroll = 0, False, "", 0
        self.pending: tuple[str, int, list[str]] | None = None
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
        seen = self.pending[2] if self.pending else [g.id for g in self.rows]
        moved = self.rows.pop(self.cursor)
        self.rows.insert(target, moved)
        self.cursor = target
        self.pending = (moved.id, target, seen)
        self.message = f"Moving to position {target + 1}…"

    def flush(self) -> None:
        if not self.pending:
            return
        goal_id, target, seen = self.pending
        self.pending = None
        try:
            self.portfolio.reorder(goal_id, target, expect_order=seen)
            self.message = f"Saved at position {target + 1}."
        except self.portfolio.PortfolioConflict:
            self.holding = False
            self.reload()
            self.message = "The order changed elsewhere; reloaded it. Your move was not saved."

    def toggle(self) -> None:
        self.holding = bool(self.rows) and not self.holding
        self.message = "Holding: arrows move it, Space drops it." if self.holding else ""


def _rank_screen(stdscr, session: RankSession) -> None:
    import curses

    from hermes_cli.curses_ui import (
        NAV_CANCEL, NAV_DOWN, NAV_INTERRUPT, NAV_SELECT, NAV_TOGGLE, NAV_UP, _scroll_for_cursor, read_menu_key,
    )

    curses.curs_set(0)
    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        visible = max(1, max_y - 3)
        session.scroll = _scroll_for_cursor(session.scroll, session.cursor, visible, len(session.rows))
        stdscr.addnstr(0, 0, "Rank goals  (↑/↓ select · Space pick up/drop · q done)", max_x - 1, curses.A_BOLD)
        for row, i in enumerate(range(session.scroll, min(len(session.rows), session.scroll + visible))):
            goal = session.rows[i]
            mark = ("⇕ " if session.holding else "› ") if i == session.cursor else "  "
            attr = curses.A_REVERSE if i == session.cursor else curses.A_NORMAL
            line = f"{mark}{i + 1}. {_STATUS_MARK.get(goal.status, '?')} {goal.title}"
            stdscr.addnstr(row + 2, 0, line, max_x - 1, attr)
        stdscr.addnstr(max_y - 1, 0, session.message, max_x - 1, curses.A_DIM)
        stdscr.refresh()
        if session.pending:  # the move is on screen; now write it (a refusal repaints the stored order)
            session.flush()
            continue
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
    from hermes_cli.goals import dossier

    ref = dossier.link(args.id, args.session, owned=args.owned)
    state = dossier.inspect(ref).state
    role = "created for this goal" if ref.owned else "linked"
    print(f"Linked {dossier.KIND_NAMES[ref.kind]} {ref.label or ref.ref} to {ref.goal_id} ({role}; {state}; not changed).")
    return 0


def _cmd_unlink(args, portfolio) -> int:
    from hermes_cli.goals import dossier

    removed = dossier.unlink(args.id, args.session)
    print(f"Unlinked {args.session} from {portfolio.get(args.id).id}." if removed else f"{args.session} was not linked.")
    return 0


_HANDLERS: dict[str, Callable] = {
    "list": _cmd_list, "show": _cmd_show, "add": _cmd_add, "propose": _cmd_propose, "promote": _cmd_promote,
    "edit": _cmd_edit, "pause": _status_cmd("paused"), "activate": _status_cmd("active"), "done": _status_cmd("done"),
    "retire": _cmd_retire, "restore": _cmd_restore, "nest": _cmd_nest, "move": _cmd_move, "rank": _cmd_rank,
    "link": _cmd_link, "unlink": _cmd_unlink, "resolve": _cmd_resolve, "progress": _cmd_progress, "brief": _cmd_brief,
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
    p = sub.add_parser("show", help="Show a goal's intent, milestones, progress, linked work and recent updates")
    _id(p)
    p.add_argument("--history", action="store_true", help="Also print the goal's full history")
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
    p.add_argument("--pause-owned", action="store_true",
                   help="Pause scheduled jobs created for this goal that no other goal links")
    p = sub.add_parser("resolve", help="Pause, detach or delete one item linked to a goal")
    _id(p)
    p.add_argument("ref", help="The linked item: a chat id, report:<path>, card:<id> or job:<id>")
    act = p.add_mutually_exclusive_group(required=True)
    for name, help_text in (("pause", "Pause a scheduled job"), ("detach", "Remove the link, keep the item"),
                            ("delete", "Delete a job or report created for this goal (refused when shared)")):
        act.add_argument(f"--{name}", dest="action", action="store_const", const=name, help=help_text)
    p = sub.add_parser("progress", help="Record or correct real progress, kept apart from loop activity")
    _id(p)
    p.add_argument("--add", metavar="OUTCOME", help="Record a confirmed outcome or milestone reached")
    p.add_argument("--key", help="Stable key for the outcome; recording the same key again changes nothing")
    p.add_argument("--date", type=_date_arg, help="When it happened (YYYY-MM-DD; default now)")
    p.add_argument("--retract", metavar="KEY", help="Mark an outcome as not counting")
    p.add_argument("--reinstate", metavar="KEY", help="Count a retracted outcome again")
    p = sub.add_parser("brief", help="Open a goal's linked report (preferred one, else the next readable)")
    _id(p)
    p.add_argument("report", nargs="?", help="report:<path> to open first")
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
    for name, help_text in (("link", "Link a chat, report, card or job that works toward this goal (starts nothing)"),
                            ("unlink", "Remove a link")):
        p = sub.add_parser(name, help=help_text)
        _id(p)
        p.add_argument("session", metavar="ref", help="A chat id, report:<path>, card:<[board/]task id> or job:<id>")
        if name == "link":
            p.add_argument("--owned", action="store_true", help="The item was created for this goal")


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
    parser.set_defaults(func=cmd_goals)
