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
    p_merge = sub.add_parser(
        "merge", help="Preview (default) or apply folding one project into another",
        description="Without --apply this only prints what would change. Applying archives the "
                    "source (never deletes it); `hermes project unmerge <source>` undoes it.")
    p_merge.add_argument("source", help="Project to fold in (id or slug)")
    p_merge.add_argument("target", help="Project that keeps going (id or slug)")
    p_merge.add_argument("--keep", action="append", default=[], metavar="FIELD=source|target",
                         help="Resolve a conflicting field (description, icon, color, board_slug)")
    p_merge.add_argument("--apply", action="store_true", help="Apply the merge instead of previewing it")
    project_sub("unmerge", "Undo a merge: restore the source and the target's own folders and fields")
    p_suggest = sub.add_parser(
        "suggest", help="Review suggested projects for chats no project owns",
        description="Matches each unfiled chat's title against project names, slugs and folder "
                    "names on this machine; no transcript is read and no model is called. Listing "
                    "moves nothing; only the chats you name with --file are filed.")
    p_suggest.add_argument("--dismiss", nargs=2, metavar=("CHAT_ID", "PROJECT"),
                           help="Stop suggesting PROJECT for CHAT_ID")
    p_suggest.add_argument("--file", action="append", default=[], metavar="CHAT_ID=PROJECT",
                           help="File this suggested chat under one of its suggested projects (repeatable)")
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


def _parse_keep(pairs: list[str]) -> dict[str, str]:
    keep = {}
    for pair in pairs:
        name, sep, choice = pair.partition("=")
        if not sep or name not in pdb.MERGE_FIELDS or choice not in pdb.MERGE_KEEP_CHOICES:
            raise ValueError(f"--keep expects FIELD=source|target with FIELD one of {', '.join(pdb.MERGE_FIELDS)}: {pair!r}")
        keep[name] = choice
    return keep


def _with_chat_store(read):
    """``read(store, resolve)`` against this profile's chat store (read-only), or None when the
    profile has no chat history yet."""
    from persistence_assembly import open_persistence_reader, profile_scope
    from tui_gateway import git_probe

    scope = profile_scope()
    if not (scope.profile_dir / "state.db").is_file():
        return None
    with open_persistence_reader(scope.profile_dir) as store:
        return read(store, git_probe.resolve)


def _merge_memberships(conn, source: str, target: str) -> list[dict] | None:
    """The chat-level dry run, or None when this profile has no chat store yet."""
    from tui_gateway.methods_projects import merge_preview

    return _with_chat_store(
        lambda store, resolve: merge_preview(pdb, conn, store, source, target, resolve)["memberships"])


def _print_merge_plan(plan, memberships: list[dict] | None, names: dict[str, str], keep: dict[str, str]) -> None:
    print(f"Merge {plan.source.slug} -> {plan.target.slug}")
    for f in plan.added_folders:
        print(f"  folder added:   {f.path}{f' ({f.label})' if f.label else ''}")
    for path in plan.shared_folders:
        print(f"  folder shared:  {path} (kept once)")
    for name, value in plan.inherited:
        print(f"  inherits:       {name} = {value}")
    for c in plan.conflicts:
        label = f"keeps {keep[c.field]}:" if c.field in keep else "needs a choice:"
        print(f"  {label:<16}{c.field}\n      target: {c.target_value}\n      source: {c.source_value}")
    if memberships is None:
        print("  chats:          none yet (no chat history in this profile)")
        return
    print(f"  chats:          {len(memberships)}")
    for row in memberships:
        before, after = names.get(row["before"], row["before"]), names.get(row["after"], row["after"])
        verb = "stays" if before == after else "moves"
        where = after if before == after else f"{before} -> {after}"
        print(f"      {verb}  {row['title'] or row['id']}  [{where}]")


@_db_command
def _cmd_merge(args, conn) -> int:
    keep = _parse_keep(args.keep)
    names = {p.id: p.slug for p in pdb.list_projects(conn, include_archived=True)}
    names["__no_project__"] = "Home"
    if not args.apply:
        plan = pdb.plan_merge(conn, args.source, args.target)
        _print_merge_plan(plan, _merge_memberships(conn, args.source, args.target), names, keep)
        missing = [c.field for c in plan.conflicts if c.field not in keep]
        hint = "".join([*(f" --keep {name}={choice}" for name, choice in keep.items()),
                        *(f" --keep {name}=CHOICE" for name in missing)])
        print(f"\nPreview only, nothing changed. To apply:\n"
              f"  hermes project merge {plan.source.slug} {plan.target.slug}{hint} --apply")
        if missing:
            print("  (replace each CHOICE with source or target)")
        return 0
    plan = pdb.merge_projects(conn, args.source, args.target, keep=keep)
    print(f"Merged {plan.source.slug} into {plan.target.slug}; {plan.source.slug} is archived, not deleted.")
    print(f"Undo: hermes project unmerge {plan.source.slug}")
    return 0


@_db_command
def _cmd_unmerge(args, conn) -> str:
    restored = pdb.unmerge_project(conn, args.project)
    return f"Restored {restored.slug}; its merge target has its own folders and fields back."


@_db_command
def _cmd_suggest(args, conn) -> int:
    from tui_gateway.methods_projects import filing_review

    if args.dismiss:
        chat, project = args.dismiss
        pdb.dismiss_filing_suggestion(conn, chat, project)
        print(f"Won't suggest {project} for {chat} again.")
        return 0
    if args.file:
        return _file_suggested(conn, _parse_picks(args.file))
    rows = _with_chat_store(lambda store, resolve: filing_review(pdb, conn, store, resolve)) or []
    if not rows:
        print("No suggestions: every chat is in a project, or no title matches a project name.")
        return 0
    print(f"{len(rows)} unfiled chat(s) with a likely project (title match only, nothing moved):")
    for row in rows:
        picks = ", ".join(f"{c['name']} (matched: {', '.join(c['matched'])})" for c in row["candidates"])
        print(f"  {row['title'] or row['id']}  [{row['id']}]")
        print(f"      {'unclear, pick one of' if row['ambiguous'] else 'suggest'}: {picks}")
    print("\nNothing was moved. File the chats you choose (others stay where they are):\n"
          "  hermes project suggest --file CHAT_ID=PROJECT [--file CHAT_ID=PROJECT ...]\n"
          "Stop suggesting a project for a chat:\n"
          "  hermes project suggest --dismiss CHAT_ID PROJECT")
    return 0


def _parse_picks(pairs: list[str]) -> dict[str, str]:
    picks = {}
    for pair in pairs:
        chat, sep, project = pair.partition("=")
        if not sep or not chat.strip() or not project.strip():
            raise ValueError(f"--file expects CHAT_ID=PROJECT: {pair!r}")
        picks[chat.strip()] = project.strip()
    return picks


def _file_suggested(conn, picks: dict[str, str]) -> int:
    """File each picked chat through the gateway's ``session.mutate`` (the write Move to project
    makes), after every pick checked out against the current review."""
    from tui_gateway.methods_projects import filing_choices

    choices = _with_chat_store(lambda store, resolve: filing_choices(pdb, conn, store, picks, resolve))
    if choices is None:
        raise ValueError("this profile has no chats yet")
    import asyncio

    from websockets.exceptions import WebSocketException

    from hermes_cli.gateway_client import GatewayClientError
    try:
        asyncio.run(_send_memberships(choices))
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        print(f"project: filing stopped, chats not listed above were not moved: {exc}", file=sys.stderr)
        return 1
    return 0


async def _send_memberships(choices: list[dict]) -> None:
    import uuid

    from hermes_cli.gateway_client import connect_gateway

    async with connect_gateway() as client:
        for choice in choices:
            await client.rpc(
                "session.mutate", session_id=choice["session_id"], request_id=f"file-{uuid.uuid4().hex}",
                expected_revision=choice["expected_revision"], operation="sidebar",
                payload={"project_membership": {"state": "assigned", "project_id": choice["project_id"]}})
            print(f"Filed \"{choice['title'] or choice['session_id']}\" under {choice['project']}.")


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
    "merge": _cmd_merge,
    "unmerge": _cmd_unmerge,
    "suggest": _cmd_suggest,
}
