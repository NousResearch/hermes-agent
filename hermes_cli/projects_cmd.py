"""``hermes project`` CLI — manage first-class, multi-folder Projects."""

from __future__ import annotations

import argparse
import functools
import sys

from hermes_cli import projects_db as pdb


def build_parser(parent_subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Attach the ``project`` subcommand tree. Returns the top parser."""
    parser = parent_subparsers.add_parser(
        "project",
        help="Manage projects (named, multi-folder workspaces)",
        description=(
            "Projects are human-named workspaces that can span multiple "
            "folders / repos. They anchor desktop session grouping and, when "
            "bound to a kanban board, give tasks a deterministic worktree + "
            "branch convention. State is per-profile."
        ),
    )
    sub = parser.add_subparsers(dest="project_action")
    p_create = sub.add_parser("create", help="Create a new project")
    p_create.add_argument("name", help="Human name, e.g. 'Hermes Agent'")
    p_create.add_argument("folders", nargs="*", help="Folder paths to include (first = primary)")
    p_create.add_argument("--slug", default=None, help="Explicit slug override")
    p_create.add_argument("--primary", default=None, metavar="PATH", help="Primary repo path")
    for opt in ("--description", "--icon", "--color"):
        p_create.add_argument(opt, default=None)
    p_create.add_argument("--board", default=None, metavar="SLUG", help="Bind a kanban board")
    p_create.add_argument("--use", action="store_true", help="Set as the active project")
    p_list = sub.add_parser("list", aliases=["ls"], help="List projects")
    p_list.add_argument("--all", action="store_true", dest="include_archived", help="Include archived projects")

    def project_sub(name: str, help: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help)
        sp.add_argument("project", help="Project id or slug")
        return sp

    project_sub("show", "Show a project's details")
    p_add = project_sub("add-folder", "Add a folder to a project")
    p_add.add_argument("path", help="Folder path")
    p_add.add_argument("--label", default=None)
    p_add.add_argument("--primary", action="store_true", help="Mark as primary repo")
    project_sub("remove-folder", "Remove a folder from a project").add_argument("path", help="Folder path")
    project_sub("rename", "Rename a project").add_argument("name", help="New name")
    project_sub("set-primary", "Set the primary folder").add_argument("path", help="Folder path (must already be in project)")
    p_use = sub.add_parser("use", help="Set the active project")
    p_use.add_argument("project", nargs="?", default=None, help="Project id or slug (omit to clear)")
    project_sub("archive", "Archive a project")
    project_sub("restore", "Restore an archived project")
    project_sub("bind-board", "Bind a kanban board to a project").add_argument(
        "board", nargs="?", default="", help="Board slug (omit to unbind)"
    )
    p_src = project_sub("add-source", "Approve files as project sources (chats attach them with @source:<label>)")
    p_src.add_argument("paths", nargs="+", help="File paths")
    p_src.add_argument("--label", default=None, help="Label for a single file (default: its file name)")
    p_drive = project_sub("add-drive", "Attach one Google Drive file or folder by reference (read as you, at use time)")
    p_drive.add_argument("object_id", help="Drive file or folder id")
    p_drive.add_argument("--folder", action="store_true", help="The id names a folder (lists only its own files)")
    p_drive.add_argument("--account", default=None, help="Connected Drive account (name, label or id) when you have several")
    p_drive.add_argument("--label", required=True, help="Source label used as @source:<label>")
    project_sub("sources", "List a project's sources with origin, last change and availability")
    project_sub("detach-source", "Remove a source from a project (the file itself is kept)").add_argument(
        "source", help="Source label or id"
    )
    p_reply = project_sub("save-reply", "Save a session's final assistant reply as an editable project source")
    p_reply.add_argument("session", help="Session id or unique prefix")
    p_reply.add_argument("--label", default=None, help="Source label (default: reply-<session>)")
    parser.set_defaults(_project_parser=parser)
    return parser


def projects_command(args: argparse.Namespace) -> int:
    """Entry point from ``hermes project …`` argparse dispatch."""
    action = getattr(args, "project_action", None)
    if not action:
        parser = getattr(args, "_project_parser", None)
        if parser is not None:
            parser.print_help()
        else:
            print("usage: hermes project <action> [options]\nRun 'hermes project --help' for the full list.", file=sys.stderr)
        return 0
    handler = _HANDLERS.get(action)
    if handler is None:
        print(f"Unknown project action: {action}", file=sys.stderr)
        return 1
    return handler(args)


def _err(message: str) -> int:
    print(f"project: {message}", file=sys.stderr)
    return 1


def _resolve(conn, ident: str):
    proj = pdb.get_project(conn, ident)
    if proj is None:
        _err(f"no such project: {ident}")
    return proj


def _db_command(fn):
    """Open the DB and run ``fn(args, conn)``; a ``str`` result is printed (rc 0), an ``int`` is the rc;
    a ``ValueError`` prints ``project: …`` and exits 2."""

    @functools.wraps(fn)
    def wrapper(args: argparse.Namespace) -> int:
        try:
            with pdb.connect_closing() as conn:
                out = fn(args, conn)
        except ValueError as exc:
            print(f"project: {exc}", file=sys.stderr)
            return 2
        if isinstance(out, str):
            print(out)
            return 0
        return out

    return wrapper


def _with_project(fn):
    """Like ``_db_command`` but also resolves ``args.project`` into ``fn(args, conn, proj)``."""

    @functools.wraps(fn)
    def wrapper(args: argparse.Namespace, conn):
        proj = _resolve(conn, args.project)
        return 1 if proj is None else fn(args, conn, proj)

    return _db_command(wrapper)


def _print_project(proj) -> None:
    print(f"{proj.slug}  [{proj.id}]{' (archived)' if proj.archived else ''}")
    print(f"  name:    {proj.name}")
    for label, value in (("about", proj.description), ("board", proj.board_slug), ("primary", proj.primary_path)):
        if value:
            print(f"  {label}:{' ' * (8 - len(label))}{value}")
    if proj.folders:
        print("  folders:")
        for f in proj.folders:
            print(f"   {' *' if f.is_primary else '  '} {f.path}{f' ({f.label})' if f.label else ''}")


@_db_command
def _cmd_create(args, conn) -> int:
    pid = pdb.create_project(
        conn, name=args.name, slug=args.slug, folders=args.folders, primary_path=args.primary,
        description=args.description, icon=args.icon, color=args.color, board_slug=args.board,
    )
    if args.use:
        pdb.set_active(conn, pid)
    proj = pdb.get_project(conn, pid)
    if proj is None:
        print("project: vanished after create", file=sys.stderr)
        return 2
    print(f"Created project {proj.slug} ({pid})")
    _print_project(proj)
    return 0


@_db_command
def _cmd_list(args, conn):
    active = pdb.get_active_id(conn)
    projs = pdb.list_projects(conn, include_archived=getattr(args, "include_archived", False))
    if not projs:
        return "No projects yet. Create one with `hermes project create <name>`."
    for p in projs:
        flags = " (archived)" if p.archived else ""
        print(f"{'*' if p.id == active else ' '} {p.slug:<24} {p.name}{flags}  [{len(p.folders)} folder(s)]")
    return 0


@_with_project
def _cmd_show(args, conn, proj) -> int:
    _print_project(proj)
    return 0


@_with_project
def _cmd_add_folder(args, conn, proj) -> str:
    path = pdb.add_folder(conn, proj.id, args.path, label=args.label, is_primary=args.primary)
    return f"Added {path} to {proj.slug}"


@_with_project
def _cmd_remove_folder(args, conn, proj):
    if not pdb.remove_folder(conn, proj.id, args.path):
        return _err(f"folder not in project: {args.path}")
    return f"Removed {args.path} from {proj.slug}"


@_with_project
def _cmd_rename(args, conn, proj) -> str:
    pdb.update_project(conn, proj.id, name=args.name)
    return f"Renamed {proj.slug} -> {args.name}"


@_with_project
def _cmd_set_primary(args, conn, proj):
    if not pdb.set_primary(conn, proj.id, args.path):
        return _err(f"'{args.path}' is not a folder of {proj.slug}; add it first with `hermes project add-folder`.")
    return f"Set primary of {proj.slug} -> {args.path}"


@_db_command
def _cmd_use(args, conn):
    if not args.project:
        pdb.set_active(conn, None)
        return "Cleared active project"
    proj = _resolve(conn, args.project)
    if proj is None:
        return 1
    pdb.set_active(conn, proj.id)
    return f"Active project: {proj.slug}"


def _flag_command(op: str, verb: str):
    """Handler for ``pdb.<op>(conn, proj.id)`` followed by ``"<verb> <slug>"``."""
    return _with_project(lambda args, conn, proj: (getattr(pdb, op)(conn, proj.id), f"{verb} {proj.slug}")[1])


@_with_project
def _cmd_bind_board(args, conn, proj) -> str:
    pdb.update_project(conn, proj.id, board_slug=args.board)
    if not args.board.strip():
        return f"Unbound board from {proj.slug}"
    if proj.primary_path:  # best-effort: point the bound board's default_workdir at the primary repo
        try:
            from hermes_cli import kanban_db as kb

            slug = kb._normalize_board_slug(args.board)
            if slug and (slug == kb.DEFAULT_BOARD or kb.board_exists(slug)):
                kb.write_board_metadata(slug, default_workdir=proj.primary_path)
        except Exception:
            pass
    return f"Bound {proj.slug} -> board {args.board}"


def _when(ts) -> str:
    import datetime as _dt
    return _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


@_with_project
def _cmd_add_source(args, conn, proj):
    if args.label and len(args.paths) > 1:
        return _err("--label names one file; pass a single path with it")
    for path in args.paths:
        src = pdb.add_file_source(conn, proj.id, path, label=args.label)
        print(f"Added source @source:{src.label} -> {src.path}")
    return 0


@_with_project
def _cmd_add_drive(args, conn, proj):
    from tools.connectors.project_source import DRIVE, SourceUnavailable, read_source, resolve_account

    kind = "folder" if args.folder else "file"
    account = resolve_account(DRIVE, args.account)
    try:
        # Attach only what this account can read now; the text is discarded, never stored.
        read_source(DRIVE, account["connectionId"], kind, args.object_id)
    except SourceUnavailable as exc:
        return _err(f"cannot attach Drive {kind} {args.object_id}: {exc}")
    src = pdb.add_connector_source(conn, proj.id, connector=DRIVE, connection_id=account["connectionId"],
                                   object_id=args.object_id, object_kind=kind, label=args.label)
    who = account.get("alias") or account.get("label")
    return f"Added source @source:{src.label} -> Google Drive {kind} {args.object_id} (account {who}; read as you each time)"


@_with_project
def _cmd_sources(args, conn, proj):
    sources = pdb.list_sources(conn, proj.id)
    if not sources:
        return f"{proj.slug} has no sources. Add one with `hermes project add-source {proj.slug} <file>`."
    print(f"Sources of {proj.slug} (attach in a chat with @source:<label>):")
    for src in sources:
        info = src.to_dict()
        if src.kind == pdb.SOURCE_KIND_REPLY:
            origin = f"reply from session {src.origin_session_id or '?'}"
            state = f"edited {_when(src.updated_at)}"
        elif src.kind == pdb.SOURCE_KIND_CONNECTOR:
            origin = f"{src.connector} {src.object_kind} {src.object_id}"
            state = "checked at use time"
        else:
            origin = src.path if not src.origin_folder else f"{src.origin_folder} (project folder)"
            state = f"changed {_when(info['modified_at'])}" if info["available"] else "MISSING (moved or deleted)"
        print(f"  {src.label:<24} {src.kind:<5}  {state:<26} {origin}  [{src.id}]")
    return 0


@_with_project
def _cmd_detach_source(args, conn, proj):
    src = pdb.get_source(conn, proj.id, args.source)
    if src is None or not pdb.detach_source(conn, proj.id, src.id):
        return _err(f"no source '{args.source}' in {proj.slug}")
    kept = f"; {src.path} was not touched" if src.path else ""
    return f"Detached {src.label} from {proj.slug}{kept}"


def _final_assistant_reply(session_ref: str) -> tuple[str, str, str]:
    """``(session_id, message_id, text)`` of the session's last assistant reply with text. Only that
    reply's own text is kept: tool calls, tool results and reasoning around it are never copied."""
    from persistence_assembly import open_persistence_reader
    from hermes_constants import get_hermes_home
    path = get_hermes_home() / "state.db"
    if not path.exists():
        raise ValueError("no session history in this profile")
    with open_persistence_reader(path) as store:
        sid = store.sessions.resolve_id(session_ref)
        if not sid:
            raise ValueError(f"no session matching '{session_ref}'")
        rows = store.messages.read_transcript(sid)
    for row in reversed([r.as_wire_row() for r in rows]):
        content = row.get("content")
        if row.get("role") == "assistant" and isinstance(content, str) and content.strip():
            return sid, str(row.get("id") or ""), content.strip()
    raise ValueError(f"session {sid} has no assistant reply with text")


@_with_project
def _cmd_save_reply(args, conn, proj):
    sid, mid, text = _final_assistant_reply(args.session)
    src = pdb.add_reply_source(conn, proj.id, body=text, label=args.label or f"reply-{sid[:12]}",
                               session_id=sid, message_id=mid or None)
    return f"Saved reply from session {sid} (message {mid or '?'}) as @source:{src.label} in {proj.slug}"


_HANDLERS = {
    "create": _cmd_create,
    "list": _cmd_list,
    "ls": _cmd_list,
    "show": _cmd_show,
    "add-folder": _cmd_add_folder,
    "remove-folder": _cmd_remove_folder,
    "rename": _cmd_rename,
    "set-primary": _cmd_set_primary,
    "use": _cmd_use,
    "archive": _flag_command("archive_project", "Archived"),
    "restore": _flag_command("restore_project", "Restored"),
    "bind-board": _cmd_bind_board,
    "add-source": _cmd_add_source,
    "add-drive": _cmd_add_drive,
    "sources": _cmd_sources,
    "detach-source": _cmd_detach_source,
    "save-reply": _cmd_save_reply,
}
