"""``hermes sessions`` command.

``cmd_sessions`` routes ``args.sessions_action`` through ``_PRE_DB_HANDLERS`` (repair / recover /
import — must run without opening the session store, which a malformed schema prevents) and
``_DB_HANDLERS`` (everything else, sharing one storage interface handle). ``get_hermes_home`` is resolved through
``hermes_cli.main`` at call time so monkeypatches keep working. Picker: :mod:`hermes_cli.sessions_cmd_browse`.
"""

import json
import os
import shutil
import sqlite3
import sys
from functools import partial
from pathlib import Path

from hermes_cli.cli_output import print_truncated
from hermes_cli.sessions_cmd_browse import _relative_time, _session_browse_picker
from persistence.core.errors import CompressionInProgress, PersistenceError, PermanentStoreError, AuthorityRefusal, SessionWriteGuarded
from persistence.housekeeping.maintenance import PruneCriteria
from session_retention import prune_with_cleanup
from session_rules.session_files import session_file_stem


def get_hermes_home():
    from hermes_cli import main
    return main.get_hermes_home()


def _sessions_dir() -> Path:
    return get_hermes_home() / "sessions"


def _size_mb(path) -> float:
    return os.path.getsize(path) / (1024 * 1024) if path.exists() else 0.0


def _size_delta_label(saved_mb: float) -> str:
    """A negative delta means the file GREW (concurrent writes during a long optimize); "reclaimed
    -163.0 MB" reads as data loss, so say "grew by"."""
    return f"reclaimed {saved_mb:.1f} MB" if saved_mb >= 0 else f"grew by {-saved_mb:.1f} MB"


def _confirm_prompt(prompt: str) -> bool | None:
    """Prompt for y/N confirmation. ``None`` when stdin is not a terminal and hits EOF (/dev/null, an empty
    pipe: cron, a wrapper), which is not the same as the user saying no; Ctrl-D at a terminal is a no.
    Ctrl-C propagates: an interrupt is neither a no nor a success."""
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:
        print()
        # isatty() alone is True for Windows NUL; the console check keeps `< NUL` unattended (#113977).
        from hermes_cli.gateway_windows import _stdin_console_mode_ok, _stdin_is_interactive
        return False if _stdin_is_interactive(isatty=sys.stdin.isatty(), console_mode_ok=_stdin_console_mode_ok()) else None


def _confirm_or_exit_code(prompt: str, *, declined: str = "Cancelled.", unattended: str | None = "--yes") -> int | None:
    """``None`` to proceed, else the exit code after saying why not. A decline exits 0; a run nobody could
    answer exits 1, so a cron job or wrapper that forgot *unattended* does not read "nothing happened" as
    success."""
    try:
        answer = _confirm_prompt(prompt)
    except KeyboardInterrupt:
        print("\nInterrupted; nothing was changed.")
        return 130
    if answer:
        return None
    if answer is None:
        hint = f" Pass {unattended} to run it unattended." if unattended else " Run it from an interactive terminal."
        print(f"No answer on a non-interactive stdin; nothing was changed.{hint}")
        return 1
    print(declined)
    return 0


def _not_found(session_id) -> int:
    print(f"No session '{session_id}'. Run: hermes sessions list to find the id.")
    return 1


def _prune_args(filters) -> tuple[dict, PruneCriteria]:
    """``build_prune_filters`` output as the maintenance verbs take it: the age and source bounds, then the
    criteria."""
    criteria = dict(filters)
    bounds = {key: criteria.pop(key) for key in ("older_than_days", "source") if key in criteria}
    return bounds, PruneCriteria(**criteria)


def _media_root() -> str:
    from gateway.session_ingress_media import native_inputs_root
    return str(native_inputs_root())


def _delete(store, session_id, **fences) -> bool:
    """Delete *session_id* with its delegates unless a live lease guards one (``SessionWriteGuarded``), then run the
    post-commit work; *fences* are ``sessions.delete``'s drift fences. True when it was deleted."""
    from session_retention import after_sessions_removed
    removed = store.sessions.delete(session_id, refuse_guarded=True, media_root=_media_root(), **fences)
    after_sessions_removed(store, store.scope.profile_dir, removed, reason="delete", primary=session_id,
                           sessions_dir=_sessions_dir())
    return bool(removed)


def _print_dry_run_preview(candidates, filters) -> None:
    from hermes_cli.session_filters import describe_filters
    print(f"Would export {len(candidates)} session(s) ({describe_filters(filters)}).")
    for row in candidates[:100]:
        print(f"  {row.session_id}  {row.source or ''}")
    if len(candidates) > 100:
        print_truncated(len(candidates) - 100)


_FILTER_ARGS = (
    "older_than", "newer_than", "before", "after", "source", "title", "end_reason", "cwd", "min_messages",
    "max_messages", "model", "provider", "user", "chat_id", "chat_type", "branch", "min_tokens", "max_tokens",
    "min_tool_calls", "max_tool_calls", "min_cost", "max_cost",  # the cost bounds only reach their refusal
)


def _any_filter_args(args) -> bool:
    return any(getattr(args, a, None) is not None for a in _FILTER_ARGS)


def _export_dir(output) -> Path:
    """``--output`` dir for multi-file exports; ``~/.hermes/session-exports`` when empty or ``-``."""
    return Path(output).expanduser() if output and output != "-" else get_hermes_home() / "session-exports"


def _output_file_in_dir(output, default_name: str):
    """Single-file exports accept a directory too (``--help`` calls the positional a path, and md/qmd take
    one): an existing directory, or one spelled with a trailing separator, means ``<dir>/<default_name>``."""
    if not output or output == "-":
        return output
    if output.endswith(("/", os.sep)) or os.path.isdir(output):
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, default_name)
    return output


def _write_output(output, text, summary) -> None:
    """Write to stdout when *output* is empty or ``-``; else to the file + print *summary*."""
    if not output or output == "-":
        sys.stdout.write(text)
        return
    with open(output, "w", encoding="utf-8") as f:
        f.write(text)
    print(summary)


# -- handlers that must run BEFORE the session store is opened ----------------

def _cmd_repair(args):
    from persistence.core.admin import AdminUnsupported, HealthCheckUnavailable
    from persistence_assembly import open_store_admin, profile_scope, store_location
    db_path = store_location(profile_scope())
    if db_path is None:
        print("hermes sessions repair needs a file-backed session store; this profile's store has no file.")
        return
    admin = open_store_admin(db_path, read_only=False) if db_path.exists() else None
    if admin is None or isinstance(admin, AdminUnsupported):
        print(f"No session database at {db_path} (nothing to repair).")
        return
    # A missing canonical sessions table is not additive upgrade drift: creating
    # an empty one could hide lost history. Preserve corruption/recovery routing.
    reason = admin.opens_cleanly()
    if isinstance(reason, HealthCheckUnavailable):
        print(f"✗ Could not check {db_path}: {reason}")
        return 1
    # Opens cleanly but lags SCHEMA_SQL: additive drift (snapshot reconcile), not corruption surgery.
    drift_only = reason is None
    if drift_only:
        try:
            reason = admin.schema_drift_reason()
        except (PersistenceError, OSError) as exc:
            print(f"✗ Could not check session schema: {exc}")
            return 1
    repair = admin.repair_declarative_schema if drift_only else admin.repair_schema
    if reason is None:
        print(f"✓ {db_path} opens cleanly — no repair needed.")
        return
    print(f"✗ {db_path} does not open cleanly: {reason}")
    if getattr(args, "check_only", False):
        return 1
    print("Repairing (a backup copy is made first)…")
    report = repair(backup=not getattr(args, "no_backup", False))
    if report.get("repaired"):
        if report.get("backup_path"):
            print(f"  backup: {report['backup_path']}")
        print(f"  strategy: {report.get('strategy')}")
        try:
            n = admin.session_row_count()
            print(f"✓ Repaired — {n} sessions recovered.")
        except Exception:
            print("✓ Repaired.")
        return
    print(f"✗ Repair failed: {report.get('error')}")
    if drift_only:
        if report.get('backup_path'):
            print(f"  A backup is preserved at: {report['backup_path']}")
        return 1
    if report.get("backup_path"):
        print(f"  A backup is preserved at: {report['backup_path']}")
    # Without this pointer the user is at a dead end; lead with --inspect-only before writing.
    source_hint = report.get("backup_path") or db_path
    print(
        "  Keep state.db and the backup; do not delete them.\n"
        "\n  Next step — offline recovery (never modifies the source):\n"
        f"    hermes sessions recover --source {source_hint} \\\n"
        "        --inspect-only\n"
        "  If that reports the data is recoverable, rebuild it into\n"
        "  a NEW database (the active one is left untouched):\n"
        f"    hermes sessions recover --source {source_hint} \\\n"
        "        --output recovered-state.db"
    )
    return 1


def _cmd_recover(args):
    """Offline recovery: works on a disposable copy of the source; never touches the active database."""
    import sqlite3
    from hermes_cli.session_recovery import (
        SessionRecoveryError, inspect_session_database, recover_session_database, write_recovery_report,
    )
    source, output = args.source, getattr(args, "output", None)
    inspect_only = bool(getattr(args, "inspect_only", False))
    allow_partial = bool(getattr(args, "allow_partial", False))
    report_path = getattr(args, "report", None)
    if not inspect_only and output is not None and report_path is None:
        report_path = output.with_name(output.name + ".recovery.json")
    usage_errors = (
        (inspect_only and output is not None, "--output cannot be used with --inspect-only."),
        (inspect_only and allow_partial, "--allow-partial cannot be used with --inspect-only."),
        (not inspect_only and output is None, "--output is required unless --inspect-only is used."),
        (
            report_path is not None and os.path.lexists(report_path.expanduser()),
            f"refusing to overwrite existing report: {report_path}",
        ),
    )
    for bad, msg in usage_errors:
        if bad:
            print(f"Error: {msg}")
            return 2
    work_dir = getattr(args, "work_dir", None)
    try:
        if inspect_only:
            report = inspect_session_database(source, work_dir=work_dir)
        else:
            print("Recovering canonical session data into a new database…")
            progress = _RecoveryProgress()
            report = recover_session_database(
                source, output, work_dir=work_dir, chunk_size=getattr(args, "chunk_size", 1000),
                progress_cb=progress, allow_partial=allow_partial,
            )
            progress.finish()
    except (SessionRecoveryError, OSError, sqlite3.DatabaseError) as exc:
        print(f"Error: session recovery failed: {exc}\nThe supplied source database was not replaced or deleted.")
        return 1
    if report_path is None:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        try:
            print(f"Recovery report: {write_recovery_report(report_path, report)}")
        except (FileExistsError, OSError) as exc:
            print(f"Error: could not write recovery report: {exc}")
            return 1
    if inspect_only:
        return 0 if report.get("recoverable") else 1
    return _print_recovery_verdict(report, output, allow_partial)


class _RecoveryProgress:
    """`recover` progress printer: one live-updating ``  <table>: n/total`` line per table."""

    table = None

    def __call__(self, info):
        table = info.get("table")
        if table != self.table:
            self.finish()
            print(f"  {table}: ", end="", flush=True)
            self.table = table
        total = info.get("source_rows")
        suffix = f"/{int(total):,}" if total is not None else ""
        print(f"\r  {table}: {int(info.get('copied_rows') or 0):,}{suffix}", end="", flush=True)

    def finish(self):
        if self.table is not None:
            print()


def _print_recovery_verdict(report, output, allow_partial) -> int:
    if report.get("complete"):
        print(
            f"✓ Recovered database verified at: {output}\n"
            "  The active session database was not changed.\n"
            "  Review the JSON report before installing this database."
        )
        return 0
    if allow_partial and report.get("verified"):
        counts = report.get("verification", {}).get("table_counts", {})
        if report.get("best_effort"):
            print(
                f"✓ BEST-EFFORT page-level salvage verified at: {output}\n"
                "  The source table schemas were unreadable; rows were rebuilt from raw pages "
                "via sqlite3 .recover and mapped heuristically."
            )
        else:
            print(f"✓ Partial recovery output verified at: {output}")
        sessions_n, messages_n = int(counts.get("sessions") or 0), int(counts.get("messages") or 0)
        print(
            f"  Recovered {sessions_n:,} sessions and {messages_n:,} messages.\n"
            "  The active session database was not changed.\n"
            "  This output is incomplete. Review every skipped range and orphan count in the "
            "JSON report before installing it."
        )
        return 0
    print(
        "✗ Recovery output did not pass every verification check.\n"
        "  Do not install it. Review the JSON report for partial data or errors."
    )
    return 1


def _cmd_import(args):
    from hermes_cli.foreign_sessions import run_sessions_import
    # Explicit path but nothing imported -> non-zero for scripts. Picker cancel (no path) -> exit 0.
    if run_sessions_import(args) is None and getattr(args, "path", None):
        return 1


# -- handlers that receive the open store handles ------------------------------

def _default_exclude(args):
    """Hide third-party tool sessions by default, but honour explicit --source."""
    return None if getattr(args, "source", None) else ["tool"]


# Sources nobody types into: a cron tick writes a row every run (most stay empty), webhook and push
# deliveries one each. They buried the conversations you resume, so the human list leaves them out.
_AUTOMATED_SOURCES = ("cron", "webhook", "push", "kanban", "tool", "oneshot")


def _listing_scope(args) -> dict:
    """``list_sessions_rich`` scope of ``sessions list`` / ``browse``: human threads ranked by their
    last message, one row per compression lineage (the tip you resume). ``--all`` brings back
    automated (``tool`` included) and empty rows; an explicit ``--source`` does for its own rows."""
    source = getattr(args, "source", None)
    show_all = getattr(args, "all", False)
    unfiltered = show_all or bool(source)
    exclude = None if show_all else _default_exclude(args) if source else list(_AUTOMATED_SOURCES)
    return dict(source=source, exclude_sources=exclude, min_message_count=0 if unfiltered else 1,
                order_by_last_active=True)


def _surface_reader(store):
    """``--source cli`` also matches a gateway row stored as ``local`` with that created surface."""
    from hermes_cli.gateway_session_store import SurfaceLabelReader
    return SurfaceLabelReader(store)


def _cmd_list(args, *, persistence=None):
    from persistence.conversation.sessions import workspace_key as _ws_key
    # LIMIT lives in the query, so probe one row past the cap: it is the only way to know the
    # page was cut without a second COUNT query (``--limit 0`` is ``LIMIT 0``: no rows, no probe).
    limit = getattr(args, "limit", 20)
    sessions = _surface_reader(persistence).list_sessions_rich(
        limit=limit + 1 if limit > 0 else limit, **_listing_scope(args))
    truncated = limit > 0 and len(sessions) > limit
    sessions = sessions[:limit] if truncated else sessions

    # Workspace filter: workspace key (git repo root, else cwd) — path substring or exact basename.
    _ws_filter = (getattr(args, "workspace", None) or "").strip()
    if _ws_filter:
        _needle = _ws_filter.lower()
        keyed = ((s, (_ws_key(s) or "").lower()) for s in sessions)
        sessions = [
            s for s, key in keyed if key and (_needle in key or _needle == os.path.basename(key.rstrip("/\\")))
        ]
    if not sessions:
        print("No sessions found.")
        return

    # Workspace column only when some session carries a key (or when filtering): unbound listings read as before.
    has_ws = bool(_ws_filter) or any(_ws_key(s) for s in sessions)
    has_titles = any(s.get("title") for s in sessions)

    def _ws(s):  # repo/dir basename, "—" when unbound
        key = _ws_key(s)
        return ((os.path.basename(key.rstrip("/\\")) or key) if key else "—")[:16]
    _title = lambda s, n: (s.get("title") or "—")[:n]
    _preview = lambda s, n: s.get("preview", "")[:n]
    _ago = lambda s: _relative_time(s.get("last_active"), session_id=s["id"])

    def _src(s):  # current routing platform; "<created>→<current>" when provenance diverged (#56439)
        created = s.get("created_source") or ""
        return f"{created}→{s['source']}" if created and created != s["source"] else s["source"]
    layouts = {  # (has_ws, has_titles): header, rule width, row formatter
        (True, True): (f"{'Title':<28} {'Workspace':<18} {'Last Active':<13} {'ID'}", 110,
                       lambda s: f"{_title(s, 26):<28} {_ws(s):<18} {_ago(s):<13} {s['id']}"),
        (True, False): (f"{'Preview':<38} {'Workspace':<18} {'Last Active':<13} {'Src':<16} {'ID'}", 110,
                        lambda s: f"{_preview(s, 36):<38} {_ws(s):<18} {_ago(s):<13} {_src(s):<16} {s['id']}"),
        (False, True): (f"{'Title':<32} {'Preview':<40} {'Last Active':<13} {'ID'}", 110,
                        lambda s: f"{_title(s, 30):<32} {_preview(s, 38):<40} {_ago(s):<13} {s['id']}"),
        (False, False): (f"{'Preview':<50} {'Last Active':<13} {'Src':<16} {'ID'}", 105,
                         lambda s: f"{_preview(s, 48):<50} {_ago(s):<13} {_src(s):<16} {s['id']}"),
    }
    header, rule, fmt = layouts[(has_ws, has_titles)]
    print(header + "\n" + "─" * rule)
    for s in sessions:
        print(fmt(s))
    if truncated:
        print_truncated(None, f"use --limit {limit * 2} to see more")


# -- export -----------------------------------------------------------------

def _cmd_export(args, *, persistence=None):
    from hermes_cli.session_filters import build_prune_filters
    filters = None
    if _any_filter_args(args):
        try:
            filters = build_prune_filters(args)
        except ValueError as e:
            print(f"Error: {e}")
            return 1
        # A backup includes protected rows; prune's keep rules must not omit them.
        filters["archived"] = None
        filters["include_pinned"] = True
    if args.session_id and not persistence.sessions.resolve_id(args.session_id):
        return _not_found(args.session_id)

    def _redact(data):
        if not args.redact or data is None:
            return data
        from hermes_cli.session_export_md import redact_session_data
        return redact_session_data(data)

    from hermes_cli.session_export import (
        SAVE_TRANSCRIPT_FORMATS, assert_exports_safe, export_projection, to_legacy_export_dict,
    )
    # --only is a transcript view too (md/jsonl of what the user saw); md/qmd without --only go to _export_markdown.
    shown = args.format in SAVE_TRANSCRIPT_FORMATS or bool(getattr(args, "only", None))
    projection = export_projection(shown)

    def _too_large(session_ids=None) -> bool:
        """The transfer projection holds every stored row in memory: the console export's per-session
        ``sessions.max_export_messages`` guard (0 disables) runs before any is loaded. ``None`` = the
        sessions a bare export loads."""
        from persistence.conversation.sessions import SessionWindow
        from persistence.core.errors import ExportTooLarge
        from storage_limits import resolved_max_export_messages
        if shown:
            return False
        limit = resolved_max_export_messages()
        if limit == 0:
            return False  # resolved before the bare-path scan: a disabled guard costs nothing
        if session_ids is None:
            entries = persistence.sessions.search_sessions(window=SessionWindow(limit=100000))
            session_ids = [entry.session.session_id for entry in entries]
        try:
            assert_exports_safe(persistence, session_ids, max_messages=limit)
        except ExportTooLarge as exc:
            print(f"Error: {exc}")
            return True
        return False

    def _collect_sessions():
        """--session-id / filters / bare export -> redacted session dicts, None after a dry-run preview,
        or an exit code after printing an error."""
        def _one(session_id):
            export = persistence.maintenance.export_session(session_id, **projection)
            return _redact(to_legacy_export_dict(export) if export else None)
        if args.session_id:
            resolved = persistence.sessions.resolve_id(args.session_id)
            if resolved and _too_large([resolved]):
                return 1
            data = _one(resolved) if resolved else None
            if not data:
                return _not_found(args.session_id)
            return [data]
        if filters:
            bounds, criteria = _prune_args(filters)
            candidates = persistence.maintenance.list_prune_candidates(**bounds, criteria=criteria)
            if args.dry_run:
                return _print_dry_run_preview(candidates, filters)
            if _too_large([row.session_id for row in candidates]):
                return 1
            return [s for s in (_one(row.session_id) for row in candidates) if s]
        if args.dry_run:
            print("--dry-run requires at least one filter.")
            return 1
        if _too_large():
            return 1
        return [_redact(to_legacy_export_dict(s)) for s in persistence.maintenance.export_all(None, **projection)]
    if getattr(args, "only", None):
        return _export_flat("only", args, _collect_sessions)
    if args.format == "trace":
        return _export_trace(persistence, args, filters)
    if args.format in _FLAT_EXPORTERS:
        return _export_flat(args.format, args, _collect_sessions)
    return _export_markdown(persistence, args, filters, _redact)


def _render_only(args, sessions):
    """--only user-prompts: one prompt record per line (jsonl) or headed sections (md)."""
    from hermes_cli.session_export import export_record_count, render_sessions_export
    rendered = render_sessions_export(sessions, fmt="markdown" if args.format == "md" else "jsonl", only=args.only)
    count, noun = export_record_count(sessions, only=args.only)
    return rendered, f"Exported {count} {noun}{'' if count == 1 else 's'} to {args.output}"


def _render_html(args, sessions):
    """One self-contained file (single session, or multi-session with sidebar)."""
    from hermes_cli.session_export_html import generate_html_export, generate_multi_session_html_export
    single = len(sessions) == 1
    content = generate_html_export(sessions[0]) if single else generate_multi_session_html_export(sessions)
    return content, f"Exported {len(sessions)} {'session' if single else 'sessions'} to {args.output} (HTML)"


def _render_jsonl(args, sessions):
    lines = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sessions)
    return lines, f"Exported {len(sessions)} {'session' if args.session_id else 'sessions'} to {args.output}"


#: kind -> (usage error when the --output/--format combination is unusable, renderer)
_FLAT_EXPORTERS = {
    "only": (
        lambda a: a.format not in ("jsonl", "md"), "--only user-prompts supports --format jsonl or md.", _render_only
    ),
    "html": (lambda a: not a.output or a.output == "-", "HTML export requires an output file path.", _render_html),
    "jsonl": (lambda a: not a.output, "JSONL export requires an output path (use - for stdout).", _render_jsonl),
}


def _export_flat(kind, args, collect):
    """Single-file export: validate the output target, collect sessions, render, write."""
    unusable, message, render = _FLAT_EXPORTERS[kind]
    if unusable(args):
        print(message)
        return 1
    sessions = collect()
    if isinstance(sessions, int):
        return sessions
    if sessions is not None:
        from hermes_cli.session_export import default_save_filename
        name = (default_save_filename(sessions[0].get("id", ""), args.format) if len(sessions) == 1
                else f"hermes_sessions.{args.format}")
        args.output = _output_file_in_dir(args.output, name)
        _write_output(args.output, *render(args, sessions))


def _export_trace(store, args, filters):
    """Claude Code JSONL trace export — local file or HF upload. Redaction is ON by default (traces
    leave the machine with --upload); --no-redact opts out."""
    session_id = args.session_id
    if not session_id and not filters:  # "the last thing I did"
        from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
        rows = store.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE), SessionWindow(limit=1))
        session_id = rows[0].session.session_id if rows else None
        if not session_id:
            print("No session found to export. Pass --session-id.")
            return 1
    from agent.trace_upload import TraceRedactionError, build_trace_jsonl, upload_session_trace
    redact_trace = not getattr(args, "no_redact", False)
    if getattr(args, "upload", False):
        if not session_id:
            print("--upload exports one session: pass --session-id (or drop filters to use the most recent).")
            return 1
        resolved = store.sessions.resolve_id(session_id)
        store.close()
        print(upload_session_trace(resolved, cwd="", redact=redact_trace, private=not getattr(args, "public", False)))
        return
    if session_id:
        ids = [store.sessions.resolve_id(session_id)]
    else:
        bounds, criteria = _prune_args(filters)
        candidates = store.maintenance.list_prune_candidates(**bounds, criteria=criteria)
        if args.dry_run:
            return _print_dry_run_preview(candidates, filters)
        ids = [row.session_id for row in candidates]

    def _render_trace(sid):
        meta = store.sessions.get(sid)
        messages = [message.as_openai_message() for message in store.messages.read_conversation(sid)]
        if not messages:
            return None
        model = (meta.model if meta else None) or ""
        return build_trace_jsonl(messages, session_id=sid, model=model, cwd="", redact=redact_trace)
    try:
        if len(ids) == 1:
            jsonl = _render_trace(ids[0])
            if not jsonl:
                print(f"No transcript to export for session '{ids[0]}'.")
                return 1
            args.output = _output_file_in_dir(args.output, f"{session_file_stem(ids[0])}.trace.jsonl")
            _write_output(args.output, jsonl, f"Exported 1 session trace to {args.output}")
        else:
            out_dir = _export_dir(args.output)
            out_dir.mkdir(parents=True, exist_ok=True)
            exported = 0
            for sid in ids:
                jsonl = _render_trace(sid)
                if jsonl:
                    (out_dir / f"{session_file_stem(sid)}.trace.jsonl").write_text(jsonl, encoding="utf-8")
                    exported += 1
            print(f"Exported {exported} session trace(s) to {out_dir}")
    except TraceRedactionError:
        print("Redaction failed; refusing to export unredacted trace content.")
        return 1


def _export_markdown(store, args, filters, redact):
    """Markdown / QMD export: one file per session plus a manifest entry."""
    from hermes_cli.session_export import to_legacy_export_dict
    from hermes_cli.session_export_md import append_manifest_entry, write_session_markdown
    if args.output == "-":
        print("Markdown/QMD export writes files; stdout (-) is only supported with --format jsonl.")
        return 1
    output_dir = _export_dir(args.output)

    def _export_one(session_id: str, *, include_lineage: bool = False):
        # The history the user sees, not only the live rows: in-place compaction archives earlier turns under
        # the same id, and --delete-after-verified removes every row of it.
        export = store.maintenance.export_session_lineage if include_lineage else store.maintenance.export_session
        record = export(session_id, include_compacted=True)
        if not record:
            return None, None, None
        raw_data = to_legacy_export_dict(record, session_id=session_id)
        snapshots = {
            segment["id"]: segment.get("messages") or []
            for segment in (raw_data.get("segments") or [raw_data]) if segment.get("id")
        }
        data = redact(raw_data)
        path = write_session_markdown(data, output_dir, fmt=args.format, force=args.force)
        append_manifest_entry(output_dir, data, path, fmt=args.format)
        return data, path, snapshots
    if args.delete_after_verified and not args.yes:
        print("--delete-after-verified requires --yes.")
        return 1
    if args.delete_after_verified and not args.session_id:
        print("--delete-after-verified is only supported with --session-id.")
        return 1
    lineage_is_logical = getattr(args, "lineage", "single") == "logical"
    if args.session_id:
        return _export_markdown_single(store, args, _export_one, output_dir, lineage_is_logical)
    if not filters:
        print("Refusing bulk export without a filter. Pass --session-id or "
              "at least one filter (e.g. --older-than 90, --source telegram).")
        return 1
    bounds, criteria = _prune_args(filters)
    candidates = store.maintenance.list_prune_candidates(**bounds, criteria=criteria)
    if args.dry_run:
        return _print_dry_run_preview(candidates, filters)
    exported = 0
    for row in candidates:
        try:
            data, exported_path, _ = _export_one(row.session_id, include_lineage=lineage_is_logical)
        except FileExistsError as e:
            print(f"Skipping existing export: {e}. Pass --force to overwrite.")
            continue
        if data and exported_path:
            exported += 1
    print(f"Exported {exported} session(s) to {output_dir}")


def _export_markdown_single(store, args, export_one, output_dir, lineage_is_logical):
    """--session-id markdown export, optionally + verified delete of it and its delegates."""
    from hermes_cli.session_export_md import verify_export_file
    resolved_session_id = store.sessions.resolve_id(args.session_id)
    delete_target_ids = (
        list(store.sessions.delete_targets(resolved_session_id)) if args.delete_after_verified
        else [resolved_session_id]
    )
    exported_items = []
    for target_id in delete_target_ids:
        try:
            data, exported_path, snapshots = export_one(
                target_id, include_lineage=(target_id == resolved_session_id and lineage_is_logical),
            )
        except FileExistsError as e:
            print(f"Export already exists: {e}. Pass --force to overwrite.")
            return 1
        if not data or not exported_path:
            print(f"Session '{target_id}' disappeared during export; nothing was deleted.")
            return 1
        exported_items.append((data, exported_path, snapshots))
    message_count = sum(len(data.get("messages") or []) for data, _path, _ in exported_items)
    n = len(exported_items)
    print(f"Exported {n} session{'' if n == 1 else 's'} ({message_count} message{'' if message_count == 1 else 's'}) "
          f"to {exported_items[0][1] if n == 1 else output_dir}")
    if not args.delete_after_verified:
        return
    # verify_export_file proves file == dict; store == dict is decided inside the delete's transaction
    # (expected_display), where no writer can slip between the check and the delete.
    expected_messages = {}
    for data, exported_path, snapshots in exported_items:
        ok, reason = verify_export_file(exported_path, data)
        if not ok:
            print(f"Export verification failed; not deleting session '{data.get('id')}': {reason}")
            return 1
        expected_messages.update(snapshots)
    try:
        if not _delete(store, resolved_session_id, expected_ids=delete_target_ids, expected_display=expected_messages):
            print(f"Exported, but session '{resolved_session_id}' was not deleted because its history or delegate set "
                  "changed after export.")
            return 1
    except SessionWriteGuarded as exc:
        print(f"Exported, but not deleted: {exc}")
        return 1
    delegates = len(delete_target_ids) - 1
    delegate_suffix = f" and {delegates} delegate session{'' if delegates == 1 else 's'}" if delegates else ""
    print(f"Deleted exported session '{resolved_session_id}'{delegate_suffix}.")


# -- delete / prune / archive -------------------------------------------------

def _cmd_delete(args, *, persistence=None):
    resolved_session_id = persistence.sessions.resolve_id(args.session_id)
    if not resolved_session_id:
        return _not_found(args.session_id)
    # The delete is honored (explicit id), but a pin is a "keep" flag: say so instead of silently destroying it.
    record = persistence.sessions.get(resolved_session_id)
    _pinned_note = " (this session is PINNED)" if record is not None and record.pinned else ""
    if not args.yes:
        refused = _confirm_or_exit_code(f"Delete session '{resolved_session_id}'{_pinned_note} and all its messages? [y/N] ")
        if refused is not None:
            return refused
    elif _pinned_note:
        print(f"Warning: deleting a pinned session '{resolved_session_id}'.")
    try:
        if not _delete(persistence, resolved_session_id):
            return _not_found(args.session_id)
    except SessionWriteGuarded as exc:
        print(f"Cannot delete active session: {exc}")
        return 1
    except AuthorityRefusal as exc:
        # The ledger refuses to delete a session with accepted, unfinished turns; say what to do.
        if exc.reason == 'unknown_execution':
            print(f"Cannot delete session '{resolved_session_id}': a turn was lost across a gateway restart. "
                  f"Acknowledge it first with: hermes sessions discard {resolved_session_id}")
        elif exc.reason == 'session_busy':
            print(f"Cannot delete session '{resolved_session_id}': it has a queued or running turn. "
                  "Wait for it to finish (or stop it), then retry.")
        else:
            print(f"Cannot delete session '{resolved_session_id}': {exc.reason}")
        return 1
    print(f"Deleted session '{resolved_session_id}'.")


#: Age floor for `prune --never-active`; generous: a young never-active row may be a chat nobody replied to yet.
_NEVER_ACTIVE_DEFAULT_DAYS = 30.0


def _prune_never_active_keyed(store, args):
    """`prune --never-active`: drop keyed gateway rows opened and never used (mostly escaped test
    fixtures). Separate from the shared prune/archive selector, which is pinned to `ended_at IS NOT
    NULL` — never-closed rows sit outside it by construction.

    The population is dominated by escaped test fixtures (#82770), which the hermetic-isolation guard can
    only stop from being *created* — rows already written to a developer's state.db need a sweep to leave.
    """
    from hermes_cli.session_filters import format_epoch, parse_duration_seconds
    older_than = getattr(args, "older_than", None)
    days = _NEVER_ACTIVE_DEFAULT_DAYS
    if older_than is not None:
        seconds = parse_duration_seconds(str(older_than))
        if seconds is None:
            print(f"Error: --older-than '{older_than}' is not a duration. "
                  "Use a bare number of days or a form like '2d' / '1w'.")
            return 1
        days = seconds / 86400.0
    candidates = store.routing.never_active_keyed_sessions(older_than_days=days)
    if not candidates:
        print(f"No never-active keyed sessions older than {days:g} day(s).")
        return
    shown = candidates if args.dry_run else candidates[:15]
    print(f"{len(candidates)} never-active keyed session(s) older than {days:g} day(s) "
          "— no messages, tokens, tool calls or title:")
    for s in shown:
        print(f"  {s.session_id}  {format_epoch(s.started_at):<17} {(s.source or '-'):<10} "
              f"{s.session_key or '-'}")
    if len(candidates) > len(shown):
        print_truncated(len(candidates) - len(shown))
    if args.dry_run:
        print("Dry run — nothing deleted.")
        return
    if not args.yes and (refused := _confirm_or_exit_code(f"Delete {len(candidates)} session(s)? [y/N] ",
                                                          declined="Aborted.")) is not None:
        return refused
    owner = getattr(args, "owner_endpoint", None)
    if owner is not None:
        from hermes_cli.gateway_client import GatewayClientError
        from hermes_cli.sessions_owner import owner_prune, report_owner_failure
        try:
            result = owner_prune(owner, never_active_days=days)
        except (GatewayClientError, OSError, TimeoutError) as exc:
            return report_owner_failure(exc)
        deleted, routing_deleted, skipped = result["deleted"], result["routing_deleted"], result["skipped"]
    else:
        from session_retention import after_sessions_removed
        outcome = store.routing.prune_never_active(older_than_days=days, media_root=_media_root())
        if outcome.deleted_ids or outcome.sessions_skipped:  # the delete ran: its post-commit work follows
            single = len(outcome.deleted_ids) == 1 and not outcome.sessions_skipped
            after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason="delete",
                                   primary=outcome.deleted_ids[0] if single else None, sessions_dir=_sessions_dir())
            store.routing.sweep_routing_entries_for_sessions(outcome.deleted_ids)
        deleted, routing_deleted, skipped = (
            outcome.sessions_deleted, outcome.routing_entries_deleted, outcome.sessions_skipped)
    print(f"Deleted {deleted} never-active session(s) and {routing_deleted} stale routing entr(ies).")
    if skipped:
        print(f"Skipped {skipped} session(s) with a live turn or compression lock.")


def _note_pinned_skipped(store, filters, action):
    """Tell the user how many pinned rows bulk prune/archive spared (pin = durable keep; only
    `prune --include-pinned` opts in, archive always spares them)."""
    # Count matching pinned rows only: neither the unpinned ancestors a pinned tip spares nor the
    # unpinned continuations a pinned segment protects carry the pin.
    bounds, criteria = _prune_args(filters)
    skipped = int(store.maintenance.count_prune_matches(**bounds, criteria=criteria, pinned_only=True))
    if not skipped:
        return
    suffix = "" if skipped == 1 else "s"
    if action == "prune":
        verb = "deleted"
        optin = "Pass --include-pinned to delete them anyway, or unpin first with `hermes sessions unpin <id>`."
    else:
        verb, optin = "archived", "Unpin first with `hermes sessions unpin <id>` to include them."
    print(f"Note: {skipped} pinned session{suffix} also match these filters but will NOT be {verb} "
          f"(pin is a keep flag). {optin}")


def _cmd_prune_or_archive(args, action, *, persistence=None):
    prune = action == "prune"
    if prune and getattr(args, "never_active", False):
        return _prune_never_active_keyed(persistence, args)
    from hermes_cli.session_filters import build_prune_filters, describe_filters, format_epoch
    # Bare `prune` keeps the historical "older than 90 days" default. ANY filter — including --source —
    # suppresses the implicit cutoff (`prune --source cron` matches ALL cron sessions); the preview +
    # confirmation below is the safety net.
    if prune and not _any_filter_args(args):
        args.older_than = "90"
    try:
        filters = build_prune_filters(args)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    if not prune and not any(v for k, v in filters.items() if k != "older_than_days"):
        print("Refusing to archive every ended session: pass at least one "
              "filter (e.g. --newer-than 5h, --source cli, --title codex).")
        return 1

    # Prune skips archived rows unless --include-archived; archive only targets not-yet-archived rows.
    filters["archived"] = None if prune and getattr(args, "include_archived", False) else False
    filters["include_pinned"] = getattr(args, "include_pinned", False)
    # Archive flips a compression lineage as a unit, matched through its tip (an old ancestor alone
    # never qualifies); the preview must show the same rows the archive will touch.
    filters["lineage_tips_only"] = not prune
    # Desktop sessions never set ended_at, so the shared ended-only selector hides them from archive
    # entirely (#139597); --include-open opts in for archive only — pruning is not reversible.
    include_open = not prune and getattr(args, "include_open", False)
    if include_open:
        filters["include_open"] = True
    if not filters["include_pinned"]:
        _note_pinned_skipped(persistence, filters, action)
    bounds, criteria = _prune_args(filters)
    # Prune deletes a compression lineage only as a unit; the preview must list the rows it deletes.
    candidates = persistence.maintenance.list_prune_candidates(**bounds, criteria=criteria, whole_lineages=prune)
    # Archive expands each matched tip to its compression lineage, so a direct-open count would
    # misdescribe its effect.
    skipped_open = (persistence.maintenance.count_open_prune_matches(**bounds, criteria=criteria)
                    if (prune or not include_open) else 0)
    if skipped_open and prune:
        print(f"Note: {skipped_open} open session{'' if skipped_open == 1 else 's'} also match these filters but "
              "will be skipped because prune only deletes ended sessions. Use `hermes sessions delete <id>` "
              "to remove one explicitly.")
    elif skipped_open:
        print(f"Note: {skipped_open} matching session{'' if skipped_open == 1 else 's'} still open — "
              "skipped because archive defaults to ended sessions. Use --include-open to archive "
              "them too.")
    if not candidates:
        print(f"No sessions match ({describe_filters(filters)}).")
        return
    # Candidates are oldest-activity-first; show the span so a long-lived but recently used
    # conversation cannot look old merely by creation date.
    _span = (
        f"oldest activity {format_epoch(candidates[0].last_active)}, "
        f"newest activity {format_epoch(candidates[-1].last_active)}"
    )
    if args.dry_run or not args.yes:
        shown = candidates if args.dry_run else candidates[:15]
        print(f"{len(candidates)} session(s) match ({describe_filters(filters)}; {_span}):")
        for s in shown:
            model = (s.model or "-").split("/")[-1][:24]
            print(f"  {s.session_id}  {format_epoch(s.last_active):<17} {s.source:<10} {model:<24} "
                  f"{s.message_count:>4} msgs  {(s.title or '')[:36]}")
        if len(candidates) > len(shown):
            print_truncated(len(candidates) - len(shown))
        if args.dry_run:
            print(f"Dry run — nothing {'deleted' if prune else 'archived'}.")
            return
    verb = "Delete" if prune else "Archive"
    if not args.yes and (refused := _confirm_or_exit_code(
            f"{verb} these {len(candidates)} session(s) ({_span})? [y/N] ")) is not None:
        return refused
    if prune and getattr(args, "owner_endpoint", None) is not None:
        # The live gateway owns the store: it deletes, through the housekeeping retirement path.
        from hermes_cli.gateway_client import GatewayClientError
        from hermes_cli.sessions_owner import owner_prune, report_owner_failure
        try:
            print(f"Pruned {owner_prune(args.owner_endpoint, filters=filters)['deleted']} session(s).")
        except (GatewayClientError, OSError, TimeoutError) as exc:
            return report_owner_failure(exc)
    elif prune:
        outcome = prune_with_cleanup(
            persistence, persistence.scope.profile_dir, _sessions_dir(), **bounds, criteria=criteria,
            exclude_active_write_guards=True, media_root=_media_root())
        print(f"Pruned {outcome.count} session(s).")
    else:
        from session_retention import archive_sessions
        archived = archive_sessions(persistence, persistence.scope.profile_dir, **bounds, criteria=criteria)
        print(f"Archived {archived} session(s). They're hidden from listings "
              "but fully recoverable (nothing was deleted).")


# -- titles / pins -----------------------------------------------------------

def _cmd_rename(args, *, persistence=None):
    resolved_session_id = persistence.sessions.resolve_id(args.session_id)
    if not resolved_session_id:
        return _not_found(args.session_id)
    title = " ".join(args.title)
    # Empty titles render as "—" and newlines corrupt the `list` table; length is validated in set_title.
    if not title.strip():
        print("Error: title cannot be empty or whitespace-only.")
        return 1
    if "\n" in title or "\r" in title:
        print("Error: title cannot contain newlines.")
        return 1
    try:
        if not persistence.sessions.set_title(resolved_session_id, title):
            return _not_found(args.session_id)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    print(f"Session '{resolved_session_id}' renamed to: {title}")


def _turn_boundary_row(persistence, session_id, turn: int):
    """The last active row id of the session's ``turn``-th turn (1-based over its active user rows): the turn
    ends before the next user row. None when that turn does not exist."""
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    rows = persistence.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ACTIVE))
    user_rows = [row.id for row in rows if row.role == "user"]
    if turn < 1 or turn > len(user_rows):
        return None
    start = user_rows[turn - 1]
    end = user_rows[turn] if turn < len(user_rows) else None
    turn_rows = [row for row in rows if row.id >= start and (end is None or row.id < end)]
    if not any(row.role == "assistant" for row in turn_rows):   # a completed turn has an assistant response
        return None
    return max(row.id for row in turn_rows)


def _fork_closure_rows(persistence, session_id, through_row_id):
    """The rows the fork verb will copy (the ACTIVE transcript through the boundary; with a boundary, an
    assistant row plus its directly following tool rows, the verb's own rule), closed through the one call
    site, returned as ``NewMessage`` rows for the verb to write after the copy (empty unless the tail is a
    raw tool result)."""
    from agent.message_sanitization import close_forked_prefix
    from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
    full = list(persistence.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ACTIVE)))
    rows = full
    if through_row_id is not None:                        # validated only when a boundary was supplied, by exact membership
        if not any(row.id == through_row_id for row in full):
            raise ValueError(f"--through-row {through_row_id} is not a row of session '{session_id}' (it has {len(full)} active rows)")
        cut = next(index for index, row in enumerate(full) if row.id == through_row_id)
        rows = [row for row in full[:cut + 1] if row.id <= through_row_id]
        if full[cut].role == "assistant":
            for row in full[cut + 1:]:  # the verb's rule: an assistant boundary pulls in its directly following tool rows
                if row.role != "tool":
                    break
                rows.append(row)
    dicts = [{f: getattr(row, f) for f in row.__dataclass_fields__} for row in rows]
    appended = close_forked_prefix(dicts)
    return [NewMessage(role=row["role"], content=row["content"], api_content=row.get("api_content"),
                       display_kind=row.get("display_kind"), finish_reason=row.get("finish_reason"),
                       display_metadata=row.get("display_metadata")) for row in appended]


def _canonical_closure_rows():
    """The canonical interrupted closure row ``close_forked_prefix`` produces, as ``NewMessage`` rows the verb
    accepts (content-independent: built from a one-row synthetic tool tail, converted exactly as
    ``_fork_closure_rows`` converts)."""
    from agent.message_sanitization import close_forked_prefix
    from persistence.conversation.messages import NewMessage
    appended = close_forked_prefix([{"role": "tool", "content": ""}])
    return [NewMessage(role=row["role"], content=row["content"], api_content=row.get("api_content"),
                       display_kind=row.get("display_kind"), finish_reason=row.get("finish_reason"),
                       display_metadata=row.get("display_metadata")) for row in appended]


def _cmd_fork(args, *, persistence=None):
    """``hermes sessions fork``: a branch child through the store verb, which copies the parent's rows through
    the boundary and never writes the parent (unlike /branch, the parent stays open). A raw tool tail is
    closed through the one call site and its closure row travels to the verb as ``closure_rows``."""
    assert persistence is not None  # the dispatcher opens the store before any _DB_HANDLERS call
    from datetime import datetime
    from persistence.core.errors import NotFound
    from session_rules.session_ids import new_session_id
    resolved_session_id = persistence.sessions.resolve_id(args.session_id)
    if not resolved_session_id:
        return _not_found(args.session_id)
    through_row_id = getattr(args, "through_row", None)
    after_turn = getattr(args, "after_turn", None)
    if after_turn is not None:
        through_row_id = _turn_boundary_row(persistence, resolved_session_id, after_turn)
        if through_row_id is None:
            print(f"Error: turn {after_turn} does not exist in session '{resolved_session_id}'.")
            return 1
    try:
        closure_rows = _fork_closure_rows(persistence, resolved_session_id, through_row_id)
        fork_args = dict(child_session_id=new_session_id(datetime.now()), through_row_id=through_row_id,
                         title=getattr(args, "title", None))
        try:
            result = persistence.sessions.fork_from_turn(resolved_session_id, closure_rows=closure_rows, **fork_args)
        except AuthorityRefusal as refusal:
            # ONE structured retry in both directions of the closure mismatch (the refused call wrote nothing):
            if refusal.field != "closure_rows":
                raise
            detail = refusal.detail or ""
            if closure_rows and "does not end on a tool row" in detail:
                retry_rows = ()                  # the store copied only to its pre-turn ceiling: a finished prefix
            elif not closure_rows and "ends on an unfinished tool turn" in detail:
                retry_rows = _canonical_closure_rows()   # the watermark ended on the tool result: the canonical closure
            else:
                raise
        else:
            retry_rows = None
        if retry_rows is not None:               # outside the inner try: a refusal on the retry propagates (exit 1)
            fork_args["child_session_id"] = new_session_id(datetime.now())
            result = persistence.sessions.fork_from_turn(resolved_session_id, closure_rows=retry_rows, **fork_args)
    except NotFound:
        return _not_found(args.session_id)
    except AuthorityRefusal as exc:
        print(f"Error: could not fork '{resolved_session_id}': {exc.reason}" + (f" ({exc.detail})" if exc.detail else ""))
        return 1
    except ValueError as exc:   # a duplicate or overlong title surfaces as a refusal, never a traceback
        print(f"Error: could not fork '{resolved_session_id}': {exc}")
        return 1
    except CompressionInProgress as exc:   # an active compression lock: the reason printed, nothing written
        print(f"Error: could not fork '{resolved_session_id}': {exc}")
        return 1
    print(f"Forked '{resolved_session_id}' into '{result.child_session_id}' ({result.copied_rows} messages copied).")
    # --label / --summary land on the new child through the branch metadata verbs; a refusal keeps the child.
    from persistence.conversation.sessions import MetadataTooLong
    for name, write in (("label", _write_label), ("summary", _write_summary)):
        text = getattr(args, name, None)
        if not text:            # the help's contract: an empty value is skipped like an absent option
            continue
        try:
            if not write(persistence.sessions, result.child_session_id, text):
                print(f"Error: could not set the {name} on '{result.child_session_id}': the child was not found.")
                return 1
        except MetadataTooLong as exc:
            print(f"Error: could not set the {name} on '{result.child_session_id}': {exc} The forked child stays.")
            return 1
    return 0


def _write_label(repository, session_id, text):
    return repository.set_session_label(session_id, text)


def _write_summary(repository, session_id, text):
    return repository.set_branch_summary(session_id, text)


def _cmd_branch_metadata(args, name, write, *, persistence=None):
    """``hermes sessions label <id> <text>`` / ``summary <id> <text>``: the branch metadata verbs through the real
    command path. Exit 0 when the row changed (an empty text clears); exit 1 with the reason on an unknown session
    or a ``MetadataTooLong`` refusal, nothing written in either case."""
    assert persistence is not None  # the dispatcher opens the store before any _DB_HANDLERS call
    from persistence.conversation.sessions import MetadataTooLong
    resolved_session_id = persistence.sessions.resolve_id(args.session_id)
    if not resolved_session_id:
        return _not_found(args.session_id)
    try:
        changed = write(persistence.sessions, resolved_session_id, args.text)
    except MetadataTooLong as exc:
        print(f"Error: could not set the {name} of '{resolved_session_id}': {exc} Nothing written.")
        return 1
    if not changed:
        print(f"Error: session '{resolved_session_id}' was not found; nothing written.")
        return 1
    print(f"{'Cleared' if not args.text else 'Set'} the {name} of '{resolved_session_id}'" + (f" to {args.text!r}." if args.text else "."))
    return 0


def _list_tree_sessions(persistence):
    """Every session record the tree needs (children and archived members included), paged through
    ``SessionWindow`` inside one read generation (``messages.read_snapshot()``): the listing's order key is mutable,
    so a page read after another writer moved a session could repeat one row and skip another. When the snapshot's
    check (called) reports the read inconsistent (a write landed inside the block), the enumeration runs ONCE more."""
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    entries = []
    for _attempt in range(2):
        with persistence.messages.read_snapshot() as check:
            entries, offset = [], 0
            while True:                                   # paged: no single window sized to the whole store
                page = persistence.sessions.list_sessions(
                    SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True, include_archived=True),
                    SessionWindow(limit=_TREE_PAGE_SIZE, offset=offset))
                entries.extend(page)
                if len(page) < _TREE_PAGE_SIZE:
                    break
                offset += _TREE_PAGE_SIZE
            if check():                                   # ReadCheck is callable: True when the read stayed consistent
                break
    return entries


def _cmd_tree(args, *, persistence=None):
    """``hermes sessions tree [id]``: the whole tree of a session through the read verbs only: the root by walking
    ``parent_session_id`` up through the record read verb, children enumerated through ``list_sessions`` with
    ``include_children=True``, labels and summaries from each session's record. A session with no tree prints
    itself; an unknown id exits 1 with the reason. No new lineage verb."""
    assert persistence is not None  # the dispatcher opens the store before any _DB_HANDLERS call
    from datetime import datetime
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    raw = getattr(args, "session_id", None)
    if raw:
        start = persistence.sessions.resolve_id(raw)
        if not start:
            return _not_found(raw)
    else:
        rows = persistence.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE), SessionWindow(limit=1))
        if not rows:
            print("No session found. Run: hermes sessions list")
            return 1
        start = rows[0].session.session_id
    record = persistence.sessions.get(start)
    root = start
    while record is not None and record.parent_session_id is not None:      # up through the record read verb
        root = record.parent_session_id
        record = persistence.sessions.get(root)
    entries = _list_tree_sessions(persistence)
    children: dict = {}
    archived = set()
    for entry in entries:
        if entry.session.archived:
            archived.add(entry.session.session_id)
        parent = entry.session.parent_session_id
        if parent is not None:
            children.setdefault(parent, []).append(entry.session.session_id)

    def show(session_id, depth, seen):
        if session_id in seen:
            return
        seen.add(session_id)
        rec = persistence.sessions.get(session_id)
        if rec is None:
            return
        when = datetime.fromtimestamp(rec.started_at).strftime("%Y-%m-%d %H:%M") if rec.started_at else "-"
        label = f"  [{rec.label}]" if rec.label else ""
        mark = " (archived)" if session_id in archived else ""
        print(f"{'    ' * depth}{session_id}  {rec.title or '(untitled)'}{label}  {when}  ({rec.message_count} messages){mark}")
        if rec.branch_summary:
            print(f"{'    ' * depth}    summary: {rec.branch_summary}")
        for child in sorted(children.get(session_id, ())):
            show(child, depth + 1, seen)

    show(root, 0, set())
    return 0


def _cmd_pin(args, pinning, *, persistence=None):
    """Durable "keep" flag (exempt from sessions.auto_archive, always listed); every surface shares the store."""
    failures = 0
    # Pinned sessions are exempt from the sessions.auto_archive stale sweep and always surface in listings;
    # until now only the Desktop sidebar could write the flag. Inspired by Perplexity Computer's
    # conversational session management (pin/archive from any surface): pin state is operational
    # infrastructure, so every surface — GUI, TUI, CLI, scripts — needs read/write access to the same store.
    # See #52955.
    for raw_id in args.session_ids:
        resolved = persistence.sessions.resolve_id(raw_id)
        if resolved and persistence.sessions.set_pinned(resolved, pinning):
            title = persistence.sessions.get_title(resolved)
            print(f"{'Pinned' if pinning else 'Unpinned'} session '{resolved}'.{f'  ({title})' if title else ''}")
        else:
            failures += _not_found(raw_id)
    return 1 if failures else None


def _cmd_pinned(args, *, persistence=None):
    from persistence.conversation.sessions import SessionQuery, SessionWindow
    # limit=1 keeps the recency page minimal; include_pinned back-fills ALL pinned rows the page missed.
    rows = persistence.sessions.list_sessions(
        SessionQuery(include_pinned=True, exclude_sources=tuple(_default_exclude(args) or ())), SessionWindow(limit=1))
    pinned_rows = [s for s in rows if s.session.pinned]
    if getattr(args, "json", False):
        print(json.dumps([{"id": s.session.session_id, "title": s.session.title, "source": s.session.source,
                           "last_active": s.last_active, "message_count": s.session.message_count}
                          for s in pinned_rows], indent=2))
        return
    if not pinned_rows:
        print("No pinned sessions. Pin one with: hermes sessions pin <session_id>")
        return
    print(f"{'Title':<32} {'Last Active':<13} {'Src':<9} {'ID'}\n" + "─" * 100)
    for s in pinned_rows:
        sid = s.session.session_id
        title = (s.session.title or s.preview or "—")[:30]
        print(f"{title:<32} {_relative_time(s.last_active, session_id=sid):<13} {(s.session.source or '-'):<9} {sid}")


def _cmd_retitle_skills(args, *, persistence=None):
    from session_rules.turns import describe_skill_invocation
    from agent.title_generator import generate_title
    limit = max(1, int(getattr(args, "limit", 200) or 200))
    apply_changes = bool(getattr(args, "apply", False))
    candidates = persistence.sessions.list_skill_scaffolded_sessions(limit=limit)
    if not candidates:
        print("No sessions were titled from a /skill invocation.")
        return
    mode = "" if apply_changes else " (dry run — pass --apply to write)"
    print(f"{len(candidates)} session(s) opened with a /skill{mode}:")
    changed = 0
    for row in candidates:
        session_id = row.session_id
        typed = describe_skill_invocation(row.content) or ""
        new_title = generate_title(typed)
        if not new_title or new_title == row.title:
            continue
        if not new_title[0].isalnum():
            # Non-title: an auxiliary model occasionally answers the prompt instead of titling it
            # ('$ df -h /'). This is a REPAIR — never replace a serviceable title with that.
            print(f"  {session_id}\n    kept {row.title!r} — got {new_title!r}")
            continue
        print(f"  {session_id}\n    {row.title!r}\n    → {new_title!r}")
        changed += 1
        if not apply_changes:
            continue
        try:
            persistence.sessions.set_title(session_id, new_title)
        except ValueError:  # unique-title collision: dedupe like the live auto-titler (base #2, #3, ...)
            deduped = persistence.sessions.next_title_in_lineage(new_title)
            try:
                persistence.sessions.set_title(session_id, deduped)
                print(f"    (renamed to {deduped!r} — title was taken)")
            except ValueError as e:
                print(f"    skipped: {e}")
                changed -= 1
    if not changed:
        print("  every title already reflects the user's request.")
    elif apply_changes:
        print(f"✓ Re-titled {changed} session(s).")


def _cmd_browse(args, *, persistence=None):
    limit = getattr(args, "limit", 500) or 500
    sessions = _surface_reader(persistence).list_sessions_rich(limit=limit, **_listing_scope(args))
    if not sessions:
        persistence.close()
        print("No sessions found.")
        return
    try:  # keep the store open: the picker uses it for status tags and 'd' delete
        selected_id = _session_browse_picker(sessions, store=persistence)
    finally:
        persistence.close()
    if not selected_id:
        print("Cancelled.")
        return
    print(f"Resuming session: {selected_id}")
    from hermes_cli.relaunch import relaunch
    relaunch(["--resume", selected_id])  # won't return after execvp


# -- storage maintenance -----------------------------------------------------

def _store_admin(persistence):
    """The writable admin handle on *persistence*'s store and the store's file; ``(None, None)`` on a backend
    without the admin capability."""
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin, store_location
    admin = open_store_admin(persistence.scope, read_only=False)
    return (None, None) if isinstance(admin, AdminUnsupported) else (admin, store_location(persistence.scope))


def _print_size_change(admin, db_path, before_mb, prefix=""):
    """Report before/after size, preferring SQLite's page accounting over stat(): in WAL mode a VACUUM's
    rewrite sits in the -wal file until a checkpoint (refused while a live gateway holds a read-mark),
    so the main file lags and stat() can even go negative."""
    logical_after = admin.logical_size_bytes()
    after_mb = logical_after / (1024 * 1024) if logical_after is not None else _size_mb(db_path)
    delta = _size_delta_label(before_mb - after_mb)
    print(f"{prefix}Database size: {before_mb:.1f} MB -> {after_mb:.1f} MB ({delta})")


def _cmd_optimize(args, *, persistence=None):
    admin, db_path = _store_admin(persistence)
    if admin is None:
        return
    before_mb = _size_mb(db_path)
    print("Optimizing session store (FTS merge + VACUUM)…")
    try:
        n = admin.vacuum()  # merges FTS5 segments then VACUUMs; returns indexes merged
    except Exception as e:
        print(f"Error: optimization failed: {e}")
        return 1
    print(f"Optimized {n} FTS index(es).")
    _print_size_change(admin, db_path, before_mb)


def _cmd_clean_markers(args, *, persistence=None):
    print(f"{'Dry run — scanning' if args.dry_run else 'Scanning'} for stale tool-call marker rows (#78148)…")
    report = persistence.messages.purge_stale_tool_call_markers(dry_run=args.dry_run, backup=not args.no_backup)
    if report.rows_affected == 0:
        print("✓ No affected rows found — nothing to clean.")
    elif args.dry_run:
        print(f"Would clear {report.rows_affected} row(s): ids {list(report.row_ids)}")
    else:
        if report.backup_path:
            print(f"  backup: {report.backup_path}")
        print(f"✓ Cleared {report.rows_affected} row(s).")


_BACKFILL_LABELS = {"backfill": "Rebuilding index"}
_COUNTED_PHASES = frozenset({*_BACKFILL_LABELS, "teardown"})


def _optimize_progress_line(info) -> str:
    phase, pct = info.get("phase"), f"{info.get('percent', 0):3d}%"
    counts = f"({info.get('indexed', 0):,}/{info.get('total', 0):,}"
    paced = " — paced: another process is using the database" if info.get("paced") else ""
    if phase in _BACKFILL_LABELS:
        return f"  {_BACKFILL_LABELS[phase]}: {pct} {counts} messages){paced}"
    if phase == "teardown":
        table = str(info.get("table", "")).removeprefix("fts_v22_trash_")
        return (f"  Reclaiming old index: table {info.get('table_index', 0)}/{info.get('table_count', 0)} "
                f"({table}) {pct} {counts} rows){paced}")
    elapsed = int(info.get("elapsed", 0))
    return (f"  Compacting database (VACUUM): {elapsed // 60}m {elapsed % 60:02d}s elapsed, "
            f"{info.get('size_bytes', 0) / 2**20:,.1f} MB → ~{info.get('estimated_bytes', 0) / 2**20:,.1f} MB")


class _OptimizeProgress:
    """``optimize_fts_storage`` progress: one self-overwriting line per phase (and per old-index
    table), space-padded over the previous text (``ESC[K`` leaks under prompt_toolkit)."""

    def __init__(self):
        self._key, self._last, self._line = None, None, ""

    def __call__(self, info) -> None:
        phase = info.get("phase")
        key = (phase, info.get("table"))
        if key != self._key:
            # The phase or table moved on, so the previous one ran to completion.
            self.close(completed=True)
            self._key = key
        if phase == "done" or (phase in _COUNTED_PHASES and not info.get("total") and not info.get("table")):
            return
        self._last = info
        self._draw(_optimize_progress_line(info))

    def _draw(self, line: str) -> None:
        if line == self._line:  # a table's final chunk, its DROP and the switch all report 100%
            return
        print(f"\r{line}{' ' * max(0, len(self._line) - len(line))}", end="", flush=True)
        self._line = line

    def close(self, completed: bool = False) -> None:
        last = self._last
        if completed and last and last.get("phase") in _COUNTED_PHASES:
            self._draw(_optimize_progress_line({**last, "percent": 100, "indexed": last.get("total", 0)}))
        if self._line:
            print(flush=True)
        self._last, self._line = None, ""


def _cmd_optimize_storage(args, *, persistence=None):
    admin, db_path = _store_admin(persistence)
    if admin is None or not admin.fts_optimize_available():
        print("Search index is already on the compact layout — nothing to do.")
        return
    before_bytes = os.path.getsize(db_path) if db_path.exists() else 0
    before_mb = before_bytes / (1024 * 1024)
    # Disk preflight: the new index is built before the old is torn down, and VACUUM needs a full
    # second copy — require headroom ≈ current file size.
    do_vacuum = not getattr(args, "no_vacuum", False)
    try:
        free_bytes = shutil.disk_usage(db_path.parent).free
    except Exception:
        free_bytes = None
    need_bytes = before_bytes if do_vacuum else int(before_bytes * 0.3)
    print(f"Search-index optimization for {db_path}\n  Current database size: {before_mb:.1f} MB")
    if free_bytes is not None:
        print(f"  Free disk: {free_bytes / (1024*1024):.0f} MB "
              f"(need ~{need_bytes / (1024*1024):.0f} MB to complete{' incl. VACUUM' if do_vacuum else ''})")
        if free_bytes < need_bytes:
            print("\n⚠ Not enough free disk to complete safely. Free up space, or run with --no-vacuum "
                  "(rebuilds the index but doesn't reclaim space until a later VACUUM).")
            return 1
    if before_mb > 500:
        print("  This may take a while on a large database. It runs in the foreground with progress below; "
              "safe to Ctrl-C and re-run (it resumes).")
    if not getattr(args, "yes", False) and (refused := _confirm_or_exit_code("Proceed? [y/N] ")) is not None:
        return refused
    # optimize_fts_storage re-scans for holders itself (--force past one, or a writer that opens the
    # store mid-run) and paces while one is there; the progress line says so.
    progress = _OptimizeProgress()
    print("Optimizing search-index storage…")
    try:
        result = admin.optimize_fts_storage(progress_cb=progress, vacuum=do_vacuum)
    except KeyboardInterrupt:
        progress.close()
        print("Interrupted — no data was lost; re-run to resume.")
        return 130
    except Exception as e:
        progress.close()
        print(f"Error: optimization failed: {e}\nNo data was lost. Re-run to resume.")
        return 1
    progress.close()
    if not result.get("ok"):
        print(f"Could not optimize: {result.get('reason', 'unknown')}")
        return 1
    print("✓ Search index optimized.")
    _print_size_change(admin, db_path, before_mb, prefix="  ")
    if result.get("vacuum_skipped") == "in_use":
        print("  (VACUUM skipped: another process is using the database. Re-run `hermes sessions optimize` "
              "with it closed to reclaim freed space.)")
    elif result.get("vacuumed") is False:
        print("  (VACUUM was skipped or failed — run `hermes sessions optimize` later to reclaim freed space.)")


def _cmd_repair_routing(args, *, persistence=None):
    records = persistence.routing.orphaned_sessions(max_gap_s=getattr(args, "max_gap_seconds", None))
    adoptable = [r for r in records if r.adoptable]
    for record in records:
        print(f"{record.orphan_id}  ({record.source}, {record.message_count} messages)")
        if record.adoptable:
            print(f"  → adopt into {record.session_key} (from {record.donor_id}, "
                  f"evidence: {record.evidence})")
        else:
            print(f"  ✗ not repairable — {record.reason}")
    if not records:
        print("✓ No gateway sessions are missing their routing identity.")
        return
    if not adoptable:
        print(f"\n{len(records)} orphaned session(s) found, none unambiguously repairable. Nothing to do.")
        return
    if not getattr(args, "apply", False):
        print(f"\n{len(adoptable)} of {len(records)} orphaned session(s) can be repaired. "
              "Re-run with --apply to perform them.")
        return
    print("\nStop the gateway before applying — a running gateway still holds the old routing mapping in memory.")
    refused = _confirm_or_exit_code(f"Adopt {len(adoptable)} orphaned session(s)? [y/N] ",
                                    declined="Aborted — nothing was changed.", unattended=None)
    if refused is not None:
        return refused
    repaired = 0
    for record in adoptable:
        if persistence.routing.adopt_orphan(record.orphan_id, record.donor_id):
            repaired += 1
            print(f"✓ {record.orphan_id} now owns {record.session_key}")
        else:
            print(f"✗ {record.orphan_id} was not adopted (the row changed since it was reported)")
    print(f"\nRepaired {repaired} of {len(adoptable)} session(s).")


def _repair_prompts_pin_names(record) -> list[str] | None:
    """Resolve legacy name-list and current versioned tools[] pins to tool names.

    Any malformed or unknown shape is unverifiable and therefore never eligible for automatic
    repair. Current pins store full tool definitions in a versioned object; older rows may contain
    a JSON list of names directly.
    """
    pin = record.tool_pin
    tools = pin.get("tools") if isinstance(pin, dict) else pin
    if not isinstance(tools, list):
        return None
    names: list[str] = []
    for item in tools:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            function = item.get("function")
            name = function.get("name") if isinstance(function, dict) else None
        else:
            return None
        if not isinstance(name, str) or not name:
            return None
        names.append(name)
    return names


def _repair_prompts_lacks_skill_safety(record) -> bool:
    # Only the skill_manage guidance is a reliable marker: <available_skills> is legitimately absent when no
    # skills are installed, but the guidance is emitted whenever skill_manage is. A prompt stored before the
    # Skill Safety Rule moved to compaction carries that heading, under whichever opening line it was built with.
    from agent.compaction.attempt import SKILL_SAFETY_HEADING
    from agent.prompt_builder import SKILLS_GUIDANCE
    prompt = (record.system_prompt or "").strip()
    return bool(prompt and SKILLS_GUIDANCE not in prompt and SKILL_SAFETY_HEADING not in prompt)


def _cmd_repair_prompts(args, *, persistence=None):
    """Report (or clear) stored system prompts degraded to a reduced-toolset build (#122822).

    Automatic repair requires positive tools[] evidence. Rows with missing/malformed pins are
    reported as unverifiable and never changed by a scan. An explicit session_id remains the
    operator escape hatch and clears that row regardless of detector evidence.
    """
    findings = []
    unverifiable = []
    target = getattr(args, "session_id", None)
    if target:
        session_id = persistence.sessions.resolve_id(target)
        if not session_id:
            print(f"No session matches {target!r}.")
            return 1
        record = persistence.sessions.get(session_id)
        if record and record.system_prompt:
            findings.append({
                "id": record.session_id, "reason": "targeted clear", "prompt_chars": len(record.system_prompt),
            })
    else:
        from persistence.conversation.sessions import SessionQuery, SessionWindow
        query = SessionQuery(include_children=True, include_archived=True, include_hidden=True)
        seen = set()
        offset = 0
        while True:
            batch = persistence.sessions.list_sessions(query, SessionWindow(limit=200, offset=offset), compact_rows=True)
            if not batch:
                break
            offset += len(batch)
            for summary in batch:
                # OFFSET paging can re-serve a row when sessions are inserted mid-scan.
                if summary.session.session_id in seen:
                    continue
                seen.add(summary.session.session_id)
                record = persistence.sessions.get(summary.session.session_id)
                if not record or not _repair_prompts_lacks_skill_safety(record):
                    continue
                pin = _repair_prompts_pin_names(record)
                entry = {"id": record.session_id, "prompt_chars": len(record.system_prompt)}
                if "skill_manage" in (pin or ()):
                    findings.append({
                        **entry,
                        "reason": "skill_manage guidance missing while the tools[] pin carries skill_manage",
                    })
                elif pin is None:
                    unverifiable.append({
                        **entry,
                        "reason": "skills markers missing but the tools[] pin is unavailable or unreadable",
                    })
                elif set(pin) == {"memory"}:
                    # Not proof: toolsets=[memory] is also a legitimate user config whose healthy
                    # prompt has no skills markers, so auto-clearing it would repeat every run.
                    unverifiable.append({
                        **entry,
                        "reason": "memory-only tools[] pin may be a user toolset; clear explicitly by SESSION_ID",
                    })

    apply = bool(getattr(args, "apply", False))
    as_json = bool(getattr(args, "json", False))

    def _payload(cleared):
        return {
            "findings": findings,
            "unverifiable": unverifiable,
            "apply": apply,
            "cleared": cleared,
        }

    if not findings:
        if as_json:
            print(json.dumps(_payload([]), indent=2))
        elif target:
            print(f"{session_id} already has no stored prompt; nothing to clear.")
        else:
            print("No degraded stored system prompts found.")
            if unverifiable:
                print(f"{len(unverifiable)} row(s) lacked enough tools[] evidence and were left unchanged.")
        return 0

    if not as_json:
        for finding in findings:
            print(f"  {finding['id']}  ({finding['prompt_chars']} chars) - {finding['reason']}")
        if unverifiable:
            print(f"\nSkipped {len(unverifiable)} unverifiable row(s) without enough tools[] evidence.")

    if not apply:
        if as_json:
            print(json.dumps(_payload([]), indent=2))
        else:
            print(f"\n{len(findings)} stored prompt(s) can be repaired. Re-run with --apply to clear them; "
                  "the next turn rebuilds a healthy prompt (one prefix-cache break per session).")
        return 0

    # JSON mode is the non-interactive automation surface; --apply is the explicit mutation opt-in.
    if not as_json and (refused := _confirm_or_exit_code(
            f"Clear {len(findings)} stored prompt(s)? [y/N] ", declined="Aborted - nothing was changed.",
            unattended="--json")) is not None:
        return refused

    cleared = []
    for finding in findings:
        persistence.sessions.update_system_prompt(finding["id"], None)
        cleared.append(finding["id"])

    if as_json:
        print(json.dumps(_payload(cleared), indent=2))
    else:
        print(f"\nCleared {len(cleared)} stored prompt(s); the next turn for each rebuilds and persists "
              "a healthy prompt.")
        print("One 'Stored system prompt ... is null' warning per repaired session is expected on that rebuild.")
    return 0


def _cmd_refresh_prompts(args, *, persistence=None):
    """Ask continuing sessions to rebuild their stored system prompt once, on their next turn.

    For operators who update SOUL.md, skills or context files under a running profile: the
    request is a refresh epoch in this profile's state.db, so it works with the gateway running
    and survives a restart. History and session ids are untouched.
    """
    target = getattr(args, "session", None)
    session_id = None
    if target:
        session_id = persistence.sessions.resolve_id(target)
        if not session_id:
            print(f"No session matches {target!r}.")
            return 1
        # A compressed conversation continues on its tip; a request keyed on the ended root never fires.
        session_id = persistence.lineage.tip(session_id) or session_id
        row = persistence.sessions.get(session_id)
        count = 1 if row is not None and row.system_prompt else 0
    if not target:
        count = persistence.sessions.count_with_stored_prompt()
    epoch = persistence.sessions.request_prompt_refresh(session_id)
    if getattr(args, "json", False):
        print(json.dumps({"epoch": epoch, "session_id": session_id, "sessions": count}))
        return 0
    scope = session_id or "every session in this profile"
    print(f"Requested a system prompt refresh for {scope} ({count} session(s) with a stored prompt).")
    print("Each rebuilds its prompt from the current SOUL.md, skills and context files on its next turn "
          "(one prompt-cache miss per session); conversation history is kept.")
    return 0


def _cmd_stats(args, *, persistence=None):
    from persistence_assembly import store_location
    reader = _surface_reader(persistence)
    print(f"Total sessions: {persistence.sessions.count_sessions()}\nTotal messages: {persistence.messages.count_all()}")
    for src in ("cli", "telegram", "discord", "whatsapp", "slack"):
        if (c := reader.session_count(source=src)) > 0:
            print(f"  {src}: {c} sessions")
    db_path = store_location(persistence.scope)
    if db_path is not None and db_path.exists():
        print(f"Database size: {_size_mb(db_path):.1f} MB")


# -- dispatch -----------------------------------------------------------------

def _cmd_repair_profiles(args):
    from hermes_cli.sessions_cmd_repair_profiles import cmd_repair_profiles
    return cmd_repair_profiles(args)


def _cmd_set_journal_mode(args):
    from hermes_cli.sessions_cmd_journal_mode import cmd_set_journal_mode
    return cmd_set_journal_mode(args)


def _cmd_discard(args):
    from hermes_cli.sessions_discard import cmd_discard
    return cmd_discard(args)


def _cmd_adopt(args):
    from hermes_cli.sessions_adopt import cmd_adopt
    return cmd_adopt(args)


_PRE_DB_HANDLERS = {
    "repair": _cmd_repair, "recover": _cmd_recover, "import": _cmd_import,
    "repair-profiles": _cmd_repair_profiles,  # opens every profile's store itself
    "set-journal-mode": _cmd_set_journal_mode,  # offline: must not open the store it converts
    "discard": _cmd_discard,  # a gateway control (prompt.resolve_unknown), never a direct store write
    "adopt": _cmd_adopt,  # native resumes on the owner; reads its own store read-only
}
_TREE_PAGE_SIZE = 500                                   # the tree's listing page: one window per page, never the whole store
_OBSERVATIONAL_DB_ACTIONS = frozenset({"list", "stats", "pinned", "tree"})   # tree reads records only
_DB_HANDLERS = {
    "list": _cmd_list, "export": _cmd_export, "delete": _cmd_delete, "rename": _cmd_rename, "fork": _cmd_fork,
    "label": partial(_cmd_branch_metadata, name="label", write=_write_label),
    "summary": partial(_cmd_branch_metadata, name="summary", write=_write_summary),
    "tree": _cmd_tree,
    "pinned": _cmd_pinned,
    "prune": partial(_cmd_prune_or_archive, action="prune"), "pin": partial(_cmd_pin, pinning=True),
    "archive": partial(_cmd_prune_or_archive, action="archive"), "unpin": partial(_cmd_pin, pinning=False),
    "retitle-skills": _cmd_retitle_skills, "browse": _cmd_browse, "optimize": _cmd_optimize,
    "clean-markers": _cmd_clean_markers, "optimize-storage": _cmd_optimize_storage,
    "repair-routing": _cmd_repair_routing, "repair-prompts": _cmd_repair_prompts, "stats": _cmd_stats,
    "refresh-prompts": _cmd_refresh_prompts,
}


def _print_empty_store(action: str, args) -> None:
    """A profile that never created state.db: report empty instead of opening a writer that creates it."""
    if action == "stats":
        print("Total sessions: 0\nTotal messages: 0")
    elif action == "pinned":
        print("[]" if getattr(args, "json", False) else "No pinned sessions. Pin one with: hermes sessions pin <session_id>")
    else:
        print("No sessions found.")


# VACUUM, the FTS-layout rebuild and bulk deletes rewrite the store; underneath a live gateway/Desktop/cron
# writer that is the second-writer class behind the retired-WAL refusal (#110054). `--force` is the override.
_HELD_STORE_ACTIONS = frozenset({"optimize", "optimize-storage", "prune"})


def cmd_sessions(args, sessions_parser=None):
    if args.sessions_action is None:  # bare `hermes sessions`: pick one to resume on a terminal, else the list
        args.sessions_action = "browse" if sys.stdin.isatty() and sys.stdout.isatty() else "list"
    action = args.sessions_action
    pre = _PRE_DB_HANDLERS.get(action)
    if pre is not None:
        return pre(args)
    from hermes_constants import get_hermes_home
    # Verified deletion is an explicit mutation, not a read-only export.
    deleting_export = (
        action == "export" and getattr(args, "delete_after_verified", False)
        and getattr(args, "yes", False) and getattr(args, "session_id", None)
        and getattr(args, "format", None) in ("md", "qmd")
    )
    observational = action in _OBSERVATIONAL_DB_ACTIONS or (action == "export" and not deleting_export)
    if action == "prune":
        # The always-on gateway owns the store: this process only reads the preview, the owner
        # deletes. No gateway: the local prune below, behind the holder scan, as before.
        from hermes_cli.sessions_owner import live_owner
        args.owner_endpoint = live_owner()
        observational = args.owner_endpoint is not None
    # A served-profile process has no single default home: pass the store path explicitly.
    path = get_hermes_home() / "state.db"
    from contextlib import ExitStack

    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
    handles = ExitStack()
    try:
        if observational:
            persistence = handles.enter_context(open_persistence_reader(path))
            persistence.ready()
        else:
            persistence = handles.enter_context(open_persistence(profile_scope(home=path.parent), eager=True))
    except Exception as e:
        handles.close()
        # A reader cannot create the store; a reader on a fresh profile reports empty rather than failing.
        if observational and not path.exists():
            if action == "tree" and getattr(args, "session_id", None):
                return _not_found(args.session_id)      # a named target is not "the empty store" (F11)
            return _print_empty_store(action, args)
        from storage_user_copy import disk_full_notice, out_of_space
        if out_of_space(e):  # repair needs room too, and nothing is damaged
            print(disk_full_notice("Your session history cannot be opened until there is room."))
        else:
            print("Could not open your session history database. "
                  "Run: hermes sessions repair to fix it (a backup is made first).")
        print(f"Details: {e}")
        return 1
    try:
        handler = _DB_HANDLERS.get(action)
        if handler is None:
            sessions_parser.print_help()
            return
        if (action in _HELD_STORE_ACTIONS and not getattr(args, "dry_run", False) and not getattr(args, "force", False)
                and getattr(args, "owner_endpoint", None) is None):
            from persistence.core.admin import AdminUnsupported
            from persistence_assembly import open_store_admin
            # Same path the handle above opened, so the scan never depends on the handle.
            admin = open_store_admin(path)
            refusal = None if isinstance(admin, AdminUnsupported) else admin.held_refusal(command=action)
            if refusal:
                print(refusal)
                return 1
        try:
            return handler(args, persistence=persistence)
        except (sqlite3.OperationalError, PermanentStoreError) as e:
            from sqlite_support import schema_not_built

            if not observational or not schema_not_built(e):
                raise
            # A read-only opener skips schema migration, so a store from an older release can lack a column.
            print(f"Error: session database needs migration — run any writing hermes command first ({e})")
            return 1
    finally:
        handles.close()
