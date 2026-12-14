"""``hermes sessions file``: rename chats, file them into projects and archive them from one approved plan.

A plan (written by the user, a script, or an agent asked to tidy the history) names chats and the
title / project / archive state each should have. ``preview`` reads the store read-only, leaves out
what this profile cannot change, and records each remaining chat's current values and revision. That
record is the draft; its id is the digest of the exact diff, so approving an id approves that diff and
nothing else. ``apply <id>`` sends each change as one ``session.mutate sidebar`` to the gateway (the
single writer every client goes through) fenced on the revision preview read: a chat someone changed
since, from any window or client, answers ``revision_conflict`` and is skipped, never overwritten
(a direct writer that does not move the revision is caught by comparing the fields first).
``undo <id>`` writes the recorded values back fenced on the revision apply produced, so an edit made
after filing is kept. Apply and undo are idempotent per change (fixed request ids replay the owner's
receipt), so an interrupted run is finished by running it again.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

#: The largest plan one approval may cover: a diff longer than this is not one a person reads.
MAX_FILING_CHANGES = 50
_FIELDS = ("title", "project_id", "archived")
#: A change apply never sends again: filed, or filed and then undone or kept by undo.
_SETTLED = frozenset({"applied", "undone", "kept"})


class FilingError(ValueError):
    """A plan or draft this command cannot use; nothing was written."""


def _drafts_dir() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "session_filing"


def _plan_id(changes: list[dict]) -> str:
    return hashlib.sha256(json.dumps(changes, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def _read_plan(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise FilingError(f"cannot read plan {path}: {exc}") from exc
    entries = data.get("changes") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("session"), str)
                                                for e in entries):
        raise FilingError('a plan is {"changes": [{"session": "<id>", "title"?: str, "project"?: str, '
                          '"archived"?: bool}, ...]}')
    if len(entries) > MAX_FILING_CHANGES:
        raise FilingError(f"plan has {len(entries)} changes; one approval covers at most {MAX_FILING_CHANGES}. "
                          "Split it into smaller plans.")
    for entry in entries:
        if "title" in entry and (not isinstance(entry["title"], str) or not entry["title"].strip()
                                 or "\n" in entry["title"] or "\r" in entry["title"]):
            raise FilingError(f"{entry['session']}: a title is one non-empty line")
        if "project" in entry and not isinstance(entry["project"], str):
            raise FilingError(f"{entry['session']}: project is a project name, slug or id (\"\" for none)")
        if "archived" in entry and not isinstance(entry["archived"], bool):
            raise FilingError(f"{entry['session']}: archived is true or false")
    return entries


def _active_projects() -> list:
    from hermes_cli import projects_db
    from hermes_constants import get_hermes_home
    if not (get_hermes_home() / "projects.db").exists():
        return []
    with projects_db.connect_closing() as conn:
        return projects_db.list_projects(conn)


def _find_project(projects, wanted: str):
    lowered = wanted.strip().lower()
    for match in (lambda p: p.id == wanted, lambda p: p.slug == lowered, lambda p: p.name.lower() == lowered):
        found = [p for p in projects if match(p)]
        if len(found) == 1:
            return found[0]
    return None


def _exclusion(store, raw: str) -> tuple[str | None, str]:
    """The listed chat a plan line names, or why this profile cannot change it."""
    session_id = store.sessions.resolve_id(raw)
    if session_id is None:
        return None, "no such chat in this profile"
    if not store.sessions.owns_session(session_id):
        return None, "belongs to another profile"
    if store.sessions.is_kanban_owned(session_id):
        return None, "run by a Kanban task"
    tip = store.lineage.tip(session_id) or session_id
    record = store.sessions.get(tip)
    if record is None:
        return None, "no such chat in this profile"
    if record.hidden:
        return None, "hidden chat"
    return tip, ""


def _draft_change(store, projects, entry, seen) -> tuple[dict | None, str]:
    tip, why = _exclusion(store, entry["session"])
    if tip is None:
        return None, why
    if tip in seen:
        return None, "listed twice"
    record = store.sessions.get(tip)
    before = {"title": record.title, "project_id": record.project_id, "archived": bool(record.archived)}
    after, names = {}, {}
    if "title" in entry:
        after["title"] = entry["title"].strip()
    if "project" in entry:
        if entry["project"].strip():
            project = _find_project(projects, entry["project"])
            if project is None:
                return None, f"no active project named {entry['project']!r}"
            after["project_id"], names["after"] = project.id, project.name
        else:
            after["project_id"] = ""
    if "archived" in entry:
        after["archived"] = entry["archived"]
    after = {k: v for k, v in after.items() if v != before[k]}
    if not after:
        return None, "already as planned"
    seen.add(tip)
    if before["project_id"]:
        names["before"] = next((p.name for p in projects if p.id == before["project_id"]), before["project_id"])
    return {"session_id": tip, "revision": record.runtime_revision, "before": before, "after": after,
            "project_names": names}, ""


def preview(plan_path: Path) -> dict:
    """Read-only: the draft for *plan_path*, saved under its id so ``apply``/``undo`` can find it."""
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence_reader
    from utils.files import atomic_json_write
    entries = _read_plan(plan_path)
    projects = _active_projects()
    changes, left_out, seen = [], [], set()
    db = get_hermes_home() / "state.db"
    if not db.exists():
        raise FilingError("this profile has no chats yet")
    with open_persistence_reader(db) as store:
        for entry in entries:
            change, why = _draft_change(store, projects, entry, seen)
            if change is None:
                left_out.append({"session": entry["session"], "reason": why})
            else:
                changes.append(change)
    draft = {"id": _plan_id(changes), "changes": changes, "left_out": left_out}
    if changes:
        _drafts_dir().mkdir(parents=True, exist_ok=True)
        atomic_json_write(_drafts_dir() / f"{draft['id']}.json", draft, mode=0o600)
    return draft


def load_draft(plan_id: str) -> dict:
    path = _drafts_dir() / f"{plan_id}.json"
    try:
        draft = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise FilingError(f"no filing plan {plan_id!r}; run `hermes sessions file preview <plan.json>` first") from exc
    plain = [{k: c[k] for k in ("session_id", "revision", "before", "after", "project_names")}
             for c in draft.get("changes") or []]
    if draft.get("id") != plan_id or _plan_id(plain) != plan_id:
        raise FilingError(f"filing plan {plan_id} was edited after preview; preview the plan again")
    return draft


def _membership(project_id):
    if project_id is None:
        return {"state": "auto"}
    return {"state": "assigned", "project_id": project_id} if project_id else {"state": "detached"}


def _payload(values: dict) -> dict:
    out = {k: v for k, v in values.items() if k != "project_id"}
    if "project_id" in values:
        out["project_membership"] = _membership(values["project_id"])
    if out.get("title") is None and "title" in out:
        out["title"] = ""
    return out


def _current(store, session_id) -> dict:
    record = store.sessions.get(session_id)
    return {} if record is None else {
        "title": record.title, "project_id": record.project_id, "archived": bool(record.archived)}


async def _send(client, store, draft, *, undo: bool) -> None:
    """One fenced ``sidebar`` mutation per change; each outcome is journaled into the draft.

    The owner's revision fence catches every write that went through it (Desktop, TUI, another
    `hermes` window). A writer that edits the row directly does not move that revision, so the fields
    this change touches are also compared with what preview (or apply) left there before anything is
    sent; the fence then covers the moment between that read and the write."""
    from hermes_cli.gateway_client import GatewayRPCError
    from utils.files import atomic_json_write
    path = _drafts_dir() / f"{draft['id']}.json"
    for index, change in enumerate(draft["changes"]):
        if undo:
            if change.get("status") != "applied":
                continue
            values, expected = {k: change["before"][k] for k in change["after"]}, change["filed"]
            revision, request = change["applied_revision"], f"unfile-{draft['id']}-{index}"
        else:
            if change.get("status") in _SETTLED:
                continue
            values, expected = change["after"], change["before"]
            revision, request = change["revision"], f"file-{draft['id']}-{index}"
        now = _current(store, change["session_id"])
        # Already at the target: a run cut off after the owner committed, whose receipt the same
        # request id replays (or someone made the same edit, which the fence answers as a conflict).
        if (any(now.get(k) != expected[k] for k in change["after"])
                and any(now.get(k) != values[k] for k in change["after"])):
            change["status"] = "kept" if undo else "changed"
            atomic_json_write(path, draft, mode=0o600)
            continue
        try:
            result = await client.rpc("session.mutate", session_id=change["session_id"], request_id=request,
                                      expected_revision=revision, operation="sidebar", payload=_payload(values))
        except GatewayRPCError as exc:
            # The owner's bounded reason; anything else (a lost connection) propagates with the
            # journal current, and the rerun's fixed request id replays a commit it did not hear.
            reason = str(exc)
            if reason == "revision_conflict":
                change["status"] = "kept" if undo else "changed"
            elif undo:
                change["undo_error"] = reason  # still applied: the next undo retries it
            else:
                change["status"], change["reason"] = "refused", reason
        else:
            change.pop("undo_error", None)
            change["status"] = "undone" if undo else "applied"
            if not undo:
                change["applied_revision"] = result["revision"]
                change["filed"] = _current(store, change["session_id"])
        atomic_json_write(path, draft, mode=0o600)


def run(plan_id: str, *, undo: bool) -> dict:
    import asyncio
    from hermes_cli.gateway_client import connect_gateway
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence_reader
    draft = load_draft(plan_id)

    async def _run(store):
        async with connect_gateway() as client:
            await _send(client, store, draft, undo=undo)
    with open_persistence_reader(get_hermes_home() / "state.db") as store:
        asyncio.run(_run(store))
    return draft


# -- rendering -----------------------------------------------------------------

def _shown(field, value, names, side):
    if field == "archived":
        return "archived" if value else "not archived"
    if field == "project_id":
        return "no project" if not value else names.get(side, value)
    return repr(value) if value else "(untitled)"


def _diff_lines(change, *, undo: bool = False) -> list[str]:
    """The change as `old -> new`; an undo shows the way back (filed -> restored)."""
    names = change.get("project_names") or {}
    label = {"title": "title", "project_id": "project", "archived": "archive"}
    old, new = ("after", "before") if undo else ("before", "after")
    title = change["after"]["title"] if undo and "title" in change["after"] else change["before"]["title"]
    lines = [f"  {change['session_id']}  {_shown('title', title, names, old)}"]
    for field in _FIELDS:
        if field in change["after"]:
            lines.append(f"      {label[field]:<8} {_shown(field, change[old][field], names, old)}"
                         f" -> {_shown(field, change[new][field], names, new)}")
    return lines


def render_preview(draft) -> str:
    changes, left_out = draft["changes"], draft["left_out"]
    if not changes:
        lines = ["Nothing to file: no change in this plan applies to a chat this profile can change."]
    else:
        lines = [f"Filing plan {draft['id']}: {len(changes)} chat(s) change, {len(left_out)} left out."]
        for change in changes:
            lines += _diff_lines(change)
    if left_out:
        lines.append("Left out:")
        lines += [f"  {item['session']}  {item['reason']}" for item in left_out]
    if changes:
        lines.append(f"Nothing has changed yet. Apply with: hermes sessions file apply {draft['id']}")
    return "\n".join(lines)


#: Per mode: status -> (line, counts as a change not made).
_OUTCOME = {
    False: {"applied": ("filed", False), "changed": ("skipped: changed or used since preview (left as it is now)", True),
            "refused": ("refused: {reason}", True)},
    True: {"undone": ("restored", False), "kept": ("kept: changed or used after filing (left as it is now)", False),
           "applied": ("not restored: {undo_error}", True)},
}


def render_outcome(draft, *, undo: bool) -> tuple[str, int]:
    lines, failed = [], 0
    for change in draft["changes"]:
        row = _OUTCOME[undo].get(change.get("status"))
        if row is None:
            continue
        lines.append(f"  {change['session_id']}  {row[0].format(reason=change.get('reason'), undo_error=change.get('undo_error'))}")
        failed += row[1]
    verb = "Undo" if undo else "Filing"
    head = f"{verb} of plan {draft['id']}: " + ("done." if not failed else f"{failed} change(s) not made.")
    if not undo and any(c.get("status") == "applied" for c in draft["changes"]):
        lines.append(f"Undo with: hermes sessions file undo {draft['id']}")
    return "\n".join([head, *lines]), 1 if failed else 0


# -- command -------------------------------------------------------------------

def add_file_parser(sessions_subparsers) -> None:
    from hermes_cli.subcommands._shared import add_json_flag, add_yes_flag
    parser = sessions_subparsers.add_parser(
        "file", help="Rename chats, move them into projects and archive them from one reviewed plan",
        description="Preview a plan of title / project / archive changes (read-only), then apply the "
            "exact previewed diff by its id. A chat changed after the preview is skipped, never "
            "overwritten; undo restores only chats nobody changed after filing.")
    actions = parser.add_subparsers(dest="file_action", required=True)
    shown = actions.add_parser("preview", help="Show what a plan would change; writes nothing to your chats")
    shown.add_argument("plan", type=Path, help='JSON file: {"changes": [{"session": ID, "title": .., '
                       '"project": NAME ("" for none), "archived": true|false}, ...]}')
    add_json_flag(shown, "Print the draft as JSON")
    for verb, text in (("apply", "Make the previewed changes"), ("undo", "Restore what a plan changed")):
        sub = actions.add_parser(verb, help=text)
        sub.add_argument("plan_id", help="The id `hermes sessions file preview` printed")
        add_yes_flag(sub, "Do not ask for confirmation (required when stdin is not a terminal)")


def _confirmed(draft, *, undo: bool, yes: bool) -> int | None:
    if yes:
        return None
    if not sys.stdin.isatty():
        print("Refusing to change chats without confirmation on a non-interactive stdin; pass --yes.",
              file=sys.stderr)
        return 2
    pending = [c for c in draft["changes"]
               if (c.get("status") == "applied" if undo else c.get("status") not in _SETTLED)]
    if not pending:
        print(f"Nothing left to {'undo' if undo else 'apply'} in plan {draft['id']}.")
        return 0
    for change in pending:
        print("\n".join(_diff_lines(change, undo=undo)))
    try:
        answer = input(f"{'Undo' if undo else 'Apply'} these {len(pending)} change(s)? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() in {"y", "yes"}:
        return None
    print("Cancelled; nothing was changed.")
    return 1


def cmd_file(args) -> int:
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError
    try:
        if args.file_action == "preview":
            draft = preview(args.plan)
            print(json.dumps(draft, indent=2, ensure_ascii=False) if args.json else render_preview(draft))
            return 0
        undo = args.file_action == "undo"
        draft = load_draft(args.plan_id)
        refused = _confirmed(draft, undo=undo, yes=args.yes)
        if refused is not None:
            return refused
        text, code = render_outcome(run(args.plan_id, undo=undo), undo=undo)
        print(text)
        return code
    except FilingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        print(f"Error: {message}. Run the same command again to finish; finished changes are not repeated.",
              file=sys.stderr)
        return 1
