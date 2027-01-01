"""HERMES_HOME state checks for hermes doctor: directories, memory files, state.db health, skills hub, memory provider, profiles.
Split out of ``hermes_cli/doctor.py``, which re-exports every name so ``hermes_cli.doctor.<name>`` keeps resolving (and monkeypatching)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from hermes_cli.doctor_report import (
    Finding, _fail_and_issue, _section, check_bool, check_info, check_ok, check_warn, doctor_check, ensure_dir,
    warn_on_error,
)
from hermes_cli.sizefmt import format_bytes as _human_bytes
from hermes_platform.resolver.git import resolve_usable_git
from persistence_assembly import open_store_admin
from storage_space import no_space_at


def _doctor_memory_config(hermes_home: Path | None = None) -> dict:
    """Return the effective memory section used by doctor diagnostics."""
    from hermes_cli.config_backend import config_exists
    from hermes_cli.doctor import HERMES_HOME
    try:
        from hermes_cli.config_effective import load_user_config_effective
        config_path = (hermes_home if hermes_home is not None else HERMES_HOME) / "config.yaml"
        if not config_exists(config_path):
            return {}
        section = load_user_config_effective(config_path).get("memory")
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


# state.db size threshold — advisory only; deliberately a module constant, not config (doctor warnings are guidance, not policy).
STATE_DB_SIZE_WARN_BYTES = 1 * 1024 * 1024 * 1024   # 1 GiB logical size


def _bits(*pairs) -> list:
    """``[fmt() for value, fmt in pairs if value is not None]`` — present-only stat fragments."""
    return [fmt() for value, fmt in pairs if value is not None]


def host_gateway_note() -> str:
    """``" (the host gateway (PID 42) serving profiles default, coder)"`` when one gateway process
    owns this host, else ``""``. Multiplex-only: the state.db holder and WAL lines used to imply a
    gateway per profile; the truth is one shared process serving N profiles, and stopping it stops
    every one of them."""
    try:
        from gateway.host_topology import host_gateway_topology
        topology = host_gateway_topology()
    except Exception:
        return ""
    return f" ({topology.describe()})" if topology is not None else ""


def _render_state_db_stats(stats: dict, holders=None, host_note: str = "") -> list:
    """Turn a collect_state_db_stats() dict into ``(kind, text, detail)`` rows, kind 'info' / 'warn'.

    Pure formatting — no I/O — so it is unit-testable without the doctor CLI. Tolerates None in every field.
    ``host_note`` names the shared host gateway among the holders (see :func:`host_gateway_note`).
    """
    lines: list = []
    stats = stats or {}
    logical, wal, freelist = (stats.get(k) for k in ("logical_size_bytes", "wal_size_bytes", "freelist_count"))
    size_bits = _bits(
        (logical, lambda: f"logical size {_human_bytes(logical)}"),
        (stats.get("page_count"), lambda: f"{stats['page_count']:,} pages"),
        (freelist, lambda: f"{freelist:,} free"),
        (wal, lambda: f"WAL {_human_bytes(wal)}"),
    )
    if size_bits:
        lines.append(("info", "state.db " + ", ".join(size_bits), ""))
    row_bits = _bits(
        (stats.get("messages"), lambda: f"{stats['messages']:,} messages"),
        (stats.get("sessions"), lambda: f"{stats['sessions']:,} sessions"),
        (stats.get("journal_mode") or None, lambda: f"journal_mode={stats['journal_mode']}"),
        (holders, lambda: f"{holders} process(es) holding the DB open{host_note}"),
    )
    if row_bits:
        lines.append(("info", ", ".join(row_bits), ""))
    fts = stats.get("fts_tables")
    if fts:
        present = [t for t, ok in fts.items() if ok]
        lines.append(("info", "FTS tables: " + (", ".join(present) if present else "none"), ""))
    deferral = stats.get("fts_rebuild_deferral")
    if isinstance(deferral, dict):
        pids = deferral.get("holder_pids") or "unknown"
        if deferral.get("futile"):
            lines.append(("warn", f"state.db FTS repair is blocked by the same holder(s) PID(s) {pids} for "
                          f"{deferral.get('holders_attempts') or '?'} consecutive deferral(s); waiting is futile",
                          "(stop ONLY the listed process(es) — the host gateway keeps running and its own "
                          "retry rebuilds within a minute of the holder leaving)"))
        else:
            lines.append(("warn", f"state.db FTS repair is blocked after {deferral.get('attempts') or '?'} deferral(s) "
                          f"by PID(s) {pids}",
                          "(stop the listed processes; the host gateway's own retry then rebuilds, or run "
                          "'hermes sessions optimize-storage' with every holder stopped)"))
    # Oversized DB: suggest auto_prune, plus the offline optimize-storage pass when the FTS rebuild is
    # pending, an earlier run stopped before tearing down the old index, or the stored FTS layout is an
    # older release's (not just a lagging marker).
    if logical is not None and logical > STATE_DB_SIZE_WARN_BYTES:
        detail = "consider enabling sessions.auto_prune in config.yaml to bound growth"
        structural_fts_upgrade = bool(stats.get("fts_storage_upgrade_needed"))
        if stats.get("fts_rebuild_pending") or stats.get("fts_teardown_pending") or structural_fts_upgrade:
            detail += "; run 'hermes sessions optimize-storage' offline (with the host gateway stopped) to compact FTS storage"
        lines.append(("warn", f"state.db is large ({_human_bytes(logical)})", f"({detail})"))
    # WAL runaway is deliberately NOT warned here: _state_db_wal already warns above 50 MB and offers --fix.
    return lines


def _memory_store_flags(hermes_home: Path) -> tuple:
    from tools.memory_tool import get_builtin_memory_store_flags
    return get_builtin_memory_store_flags({"memory": _doctor_memory_config(hermes_home)})


def check_legacy_desktop_checkout() -> None:
    """Report the unused legacy checkout under an embedded desktop install.

    Before the embedded runtime existed, the desktop app installed a git
    checkout at $HERMES_HOME/hermes-agent. An embedded app never uses it,
    so it sits on disk (1-2 GB of tree + venv). Doctor only REPORTS the
    checkout and its size — it never suggests a deletion command, and
    never deletes anything itself: a pristineness probe cannot prove no
    other client uses the tree or that every local commit is published,
    so the review-and-decide step belongs to the user.
    """
    from hermes_cli.steward import STEWARD_DESKTOP, sealed_steward

    try:
        from hermes_cli.main import PROJECT_ROOT
    except Exception:
        return

    if sealed_steward(Path(PROJECT_ROOT)) != STEWARD_DESKTOP:
        return

    from hermes_cli.doctor import HERMES_HOME, _DHH

    checkout = HERMES_HOME / "hermes-agent"
    if not (checkout / ".git").exists():
        return

    _section("Legacy Desktop Checkout")

    git_usable = resolve_usable_git(cached=False) is not None

    def _git(*args: str):
        if not git_usable:
            return None
        try:
            return subprocess.run(
                ["git", "-C", str(checkout), *args],
                capture_output=True, text=True, encoding="utf-8", timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    status = _git("status", "--porcelain")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    stashes = _git("stash", "list")

    # Conservative pristineness: every probe must succeed AND come back
    # clean. Any probe failure counts as "has local work".
    pristine = (
        status is not None and status.returncode == 0 and status.stdout.strip() == ""
        and branch is not None and branch.returncode == 0 and branch.stdout.strip() == "main"
        and stashes is not None and stashes.returncode == 0 and stashes.stdout.strip() == ""
    )

    size_note = ""
    try:
        total = sum(f.stat().st_size for f in checkout.rglob("*") if f.is_file())
        size_note = f" (~{total / 1_000_000_000:.1f} GB)"
    except OSError:
        pass

    if pristine:
        check_warn(
            f"Unused checkout at {_DHH}/hermes-agent{size_note}",
            "(the desktop app runs embedded and does not use it; the tree is clean)",
        )
        print("    Review it and decide whether to keep or remove it — doctor does not delete anything.")
    else:
        check_info(
            f"A checkout exists at {_DHH}/hermes-agent but holds local work "
            "(changes, a branch, or stashes). The desktop app does not use "
            "it; review it before you remove anything."
        )


@doctor_check()
def _check_directory_structure(should_fix: bool, f: Finding) -> None:
    """HERMES_HOME, expected subdirs, SOUL.md, and the enabled built-in memory files."""
    try:
        check_legacy_desktop_checkout()
    except Exception:
        pass  # best-effort report; must never break the directory check
    from hermes_cli.doctor import HERMES_HOME, _DHH
    hermes_home = HERMES_HOME
    ensure_dir(f, should_fix, hermes_home, f"{_DHH} directory exists", f"Created {_DHH} directory", f"{_DHH} not found")
    if no_space_at(hermes_home):
        # Every later finding (state.db "disk I/O error", an unwritable cron store) is this one condition.
        _fail_and_issue(f"The disk holding {_DHH} is full", "(Hermes cannot save sessions, settings or logs)",
                        "Free disk space: the other storage findings clear once there is room", f.issues)
    _memory_enabled, _user_profile_enabled = _memory_store_flags(hermes_home)
    memory_on = bool(_memory_enabled or _user_profile_enabled)
    # The built-in file store neither creates nor consumes memories/ when both targets are disabled.
    for subdir_name in ["cron", "sessions", "logs", "skills"] + (["memories"] if memory_on else []):
        ensure_dir(f, should_fix, hermes_home / subdir_name, f"{_DHH}/{subdir_name}/ exists",
                   f"Created {_DHH}/{subdir_name}/", f"{_DHH}/{subdir_name}/ not found")
    _check_scratch_dir(hermes_home, _DHH)
    # SOUL.md persona file
    soul_path = hermes_home / "SOUL.md"
    if soul_path.exists():
        lines = soul_path.read_text(encoding="utf-8-sig").strip().splitlines()
        if any(l.strip() and not l.strip().startswith(("<!--", "-->", "#")) for l in lines):
            check_ok(f"{_DHH}/SOUL.md exists (persona configured)")
        else:  # template comments only (no real content)
            check_info(f"{_DHH}/SOUL.md exists but is empty — edit it to customize personality")
    else:
        check_warn(f"{_DHH}/SOUL.md not found", "(create it to give Hermes a custom personality)")
        if should_fix:
            soul_path.parent.mkdir(parents=True, exist_ok=True)
            soul_path.write_text("# Hermes Agent Persona\n\n<!-- Edit this file to customize how Hermes communicates. -->\n\n"
                                 "You are Hermes, a helpful AI assistant.\n", encoding="utf-8")
            check_ok(f"Created {_DHH}/SOUL.md with basic template")
            f.fixed += 1
    # Only enabled built-in stores: users can disable either legacy file target, and stale migration files
    # must not read as active memory usage.
    memories_dir = hermes_home / "memories"
    if not memory_on:
        return check_info("Built-in memory files disabled by config")
    existed = memories_dir.exists()
    ensure_dir(f, should_fix, memories_dir, f"{_DHH}/memories/ directory exists", f"Created {_DHH}/memories/",
               f"{_DHH}/memories/ not found")
    for fname in [n for on, n in ((_memory_enabled, "MEMORY.md"), (_user_profile_enabled, "USER.md")) if on and existed]:
        if (memories_dir / fname).exists():
            check_ok(f"{fname} exists ({len((memories_dir / fname).read_text(encoding='utf-8-sig').strip())} chars)")
        else:
            check_info(f"{fname} not created yet (will be created when the agent first writes a memory)")


# Cache-root entries at least this big that no pruner covers get a doctor warning.
_UNPRUNED_CACHE_WARN_BYTES = 1 << 30
_PRUNED_CACHE_DIRS = frozenset({"scratch", "terminal"})


def unpruned_cache_hogs(hermes_home: Path, min_bytes: int = _UNPRUNED_CACHE_WARN_BYTES) -> list[tuple[str, int]]:
    """``(name, bytes)`` for ``cache/`` entries outside the pruned dirs that exceed *min_bytes*.

    Finished campaign trees parked at the cache root sat for weeks (95 GB on one host)
    because only ``scratch/`` and ``terminal/`` are reaped; doctor is where that shows."""
    from hermes_constants import scratch_dir_usage_bytes

    cache = hermes_home / "cache"
    hogs: list[tuple[str, int]] = []
    try:
        entries = [e for e in cache.iterdir() if e.is_dir() and not e.is_symlink() and e.name not in _PRUNED_CACHE_DIRS]
    except OSError:
        return hogs
    for entry in entries:
        size = scratch_dir_usage_bytes(entry)
        if size >= min_bytes:
            hogs.append((entry.name, size))
    return sorted(hogs, key=lambda item: -item[1])


def _check_scratch_dir(hermes_home: Path, _DHH: str) -> None:
    """Report the scratch dir (TMPDIR target) and its size; a user-set TMPDIR elsewhere is shown, not judged."""
    from hermes_constants import (
        SCRATCH_DIR_MARKER_ENV, SCRATCH_MAX_IDLE_HOURS, get_scratch_dir, scratch_dir_usage_bytes)
    scratch = get_scratch_dir(hermes_home, prune=False)
    size = _human_bytes(scratch_dir_usage_bytes(scratch))
    check_ok(f"{_DHH}/cache/scratch/ is the scratch dir (TMPDIR; {size}, entries pruned after {SCRATCH_MAX_IDLE_HOURS}h idle)")
    from hermes_constants_scratch_stuck import removal_hint, stuck_entries
    for entry in stuck_entries(scratch):
        check_warn(f"{_DHH}/cache/scratch/{entry.name}/ holds files you may not delete, so the prune skips it — {removal_hint(entry)}")
    for name, nbytes in unpruned_cache_hogs(hermes_home):
        check_warn(
            f"{_DHH}/cache/{name}/ is {_human_bytes(nbytes)} and outside every pruner "
            f"(only cache/scratch/ and cache/terminal/ are reaped) — move task files under "
            f"cache/scratch/<task>/ or delete it"
        )
    tmpdir = os.environ.get("TMPDIR", "")
    if tmpdir and tmpdir != os.environ.get(SCRATCH_DIR_MARKER_ENV, ""):
        check_info(f"TMPDIR={tmpdir} is set by you or the OS, so Hermes leaves it alone")


def _session_count(state_db_path: Path):
    # Read-only: doctor is a reader; a writable open of a gateway-held WAL DB is the second-writer class (#103339).
    return open_store_admin(state_db_path).session_row_count()


def _write_health_reason(state_db_path: Path, *, should_fix: bool):
    """FTS/write-health probe (a rolled-back BEGIN IMMEDIATE). Against a store a live writer holds,
    that probe is the second-writer class (#103339), so the admin probes a read-only snapshot instead; a quiet
    store is probed in place. Returns the failure reason, or None when healthy or skipped."""
    from persistence.core.admin import WRITE_PROBE_SKIPPED
    reason = open_store_admin(state_db_path).write_health_reason(should_fix=should_fix)
    if reason == WRITE_PROBE_SKIPPED:
        check_info(reason)
        return None
    return reason


# Corruption class -> (ok label, not-fixed label, failed issue, fix hint). ``{count}`` = recovered sessions.
# ``structural`` has no in-place repair: an FTS rebuild cannot fix a canonical b-tree, and the
# ``.malformed-backup`` the repair path would leave beside state.db is a copy of the same damage (#88587).
_STATE_DB_REPAIRS = {
    "fts": ("Repaired state.db FTS write health",
            "state.db FTS write-health repair did not recover automatically",
            "state.db FTS write corruption and auto-repair failed — restore from the backup copy beside state.db",
            "state.db FTS write corruption — run 'hermes doctor --fix' (or 'hermes sessions repair') to rebuild the FTS index"),
    "schema": ("Repaired state.db schema ({count} sessions recovered)",
               "state.db schema repair did not recover automatically",
               "state.db schema malformed and auto-repair failed — restore from the backup copy beside state.db",
               "state.db schema malformed — run 'hermes doctor --fix' (or 'hermes sessions repair') to recover hidden sessions"),
}
_STATE_DB_STRUCTURAL_ISSUE = (
    "state.db structural corruption (canonical tables/indexes damaged, not the FTS index) — an FTS rebuild "
    "cannot repair it. Stop the gateway, then run 'hermes {profile_arg}sessions recover --source {db_path} "
    "--inspect-only' and, if it reports recoverable, 'hermes {profile_arg}sessions recover --source {db_path} "
    "--output recovered-state.db'. Do NOT restore a .malformed-backup copy beside state.db: it is a snapshot "
    "of the same corrupt file."
)


def _repair_state_db(f: Finding, should_fix: bool, state_db_path: Path, kind: str) -> None:
    """Shared --fix path for both state.db corruption classes (FTS write health, malformed schema)."""
    if kind == "structural":
        from hermes_constants import profile_cli_selector
        return f.manual_issues.append(_STATE_DB_STRUCTURAL_ISSUE.format(
            profile_arg=profile_cli_selector(), db_path=state_db_path))
    ok_label, not_fixed_label, failed_issue, fix_hint = _STATE_DB_REPAIRS[kind]
    if not should_fix:
        return f.issues.append(fix_hint)
    report = open_store_admin(state_db_path, read_only=False).repair_schema()
    if not report.get("repaired"):
        check_warn(not_fixed_label, f"({report.get('error')}; backup: {report.get('backup_path')})")
        return f.issues.append(failed_issue)
    if "{count}" in ok_label:
        try:
            ok_label = ok_label.format(count=_session_count(state_db_path))
        except Exception:
            ok_label = ok_label.format(count="?")
    backup_name = Path(report["backup_path"]).name if report.get("backup_path") else "n/a"
    check_ok(ok_label, f"(strategy: {report.get('strategy')}; backup: {backup_name})")
    f.fixed += 1


def _report_structural_damage(f: Finding, should_fix: bool, state_db_path: Path, _DHH: str, reason) -> bool:
    """True (and reported/repaired) when the canonical b-tree, not just the FTS index, is damaged."""
    if not open_store_admin(state_db_path).has_structural_damage():
        return False
    check_warn(f"{_DHH}/state.db has structural corruption (canonical tables/indexes damaged, "
               "not the FTS index)", f"({reason})")
    _repair_state_db(f, should_fix, state_db_path, "structural")
    return True


# A malformed schema or disk image: the corruption the schema repair path handles.
_MALFORMED_DB_MARKERS = ("malformed database schema", "database disk image is malformed")


def _classify_unreadable_state_db(f: Finding, should_fix: bool, state_db_path: Path, _DHH: str, exc: Exception) -> None:
    """Structural damage first; only then schema repair. Avoids store auto-repair side effects."""
    from persistence import CorruptStoreError
    if _report_structural_damage(f, should_fix, state_db_path, _DHH, exc):
        return
    if not (isinstance(exc, CorruptStoreError) and any(m in str(exc).lower() for m in _MALFORMED_DB_MARKERS)):
        return check_warn(f"{_DHH}/state.db exists but has issues: {exc}")
    # sqlite_master itself is malformed (e.g. duplicate messages_fts): every statement fails before it runs,
    # so this is NOT a plain FTS rebuild — repair sqlite_master in place (backup first).
    check_warn(f"{_DHH}/state.db schema is malformed (sessions hidden until repaired)", f"({exc})")
    _repair_state_db(f, should_fix, state_db_path, "schema")


def _state_db_health(f: Finding, should_fix: bool, state_db_path: Path, _DHH: str) -> None:
    """Session count + FTS write-health probe; malformed-schema path when even COUNT(*) fails."""
    try:
        check_ok(f"{_DHH}/state.db exists ({_session_count(state_db_path)} sessions)")
        # COUNT(*) succeeds even when the FTS index is corrupt and every write fails through the triggers.
        _write_reason = _write_health_reason(state_db_path, should_fix=should_fix)
    except Exception as e:
        return _classify_unreadable_state_db(f, should_fix, state_db_path, _DHH, e)
    from persistence.core.admin import HealthCheckUnavailable
    if isinstance(_write_reason, HealthCheckUnavailable):
        return check_warn(f"{_DHH}/state.db write-health probe could not run", f"({_write_reason})")
    if _write_reason is not None:
        if _report_structural_damage(f, should_fix, state_db_path, _DHH, _write_reason):
            return
        check_warn(f"{_DHH}/state.db fails a write-health probe (FTS index may be corrupt)", f"({_write_reason})")
        _repair_state_db(f, should_fix, state_db_path, "fts")


def _state_db_stats(issues: list, state_db_path: Path) -> None:
    """Health/stats snapshot: strictly read-only (mode=ro) so it is safe against a live DB held by
    the gateway; any failure degrades to one info line rather than failing doctor."""
    with warn_on_error("state.db stats unavailable ({e})", "", report=lambda t, _d: check_info(t)):
        admin = open_store_admin(state_db_path)
        rows = _render_state_db_stats(admin.stats(), holders=admin.holder_count(), host_note=host_gateway_note())
        for _kind, _text, _detail in rows:
            if _kind != "warn":
                check_info(_text + (f" {_detail}" if _detail else ""))
                continue
            check_warn(_text, _detail)
            if "auto_prune" in _detail:
                issues.append("state.db is large — enable sessions.auto_prune in config.yaml"
                              + (" and run 'hermes sessions optimize-storage' offline (gateway stopped)" if "optimize-storage" in _detail else ""))


def _state_db_wal(f: Finding, should_fix: bool, state_db_path: Path) -> None:
    """WAL file size (unbounded growth indicates missed checkpoints)."""
    wal_path = state_db_path.with_name(f"{state_db_path.name}-wal")
    wal_size = lambda: wal_path.stat().st_size if wal_path.exists() else 0
    with warn_on_error(""):
        size = wal_size()
        if size > 50 * 1024 * 1024:  # 50 MB
            # Checkpoint-lock premise (#40177, #103339): a bare connect runs WAL recovery and the checkpoint
            # joins the live WAL — under a running gateway that second-writer handling corrupts state.db.
            # Holder scan first (any other process holding the DB, or an unknown, fails closed), then run the
            # checkpoint on the exclusive repair guard so an opener arriving in between is refused, not joined.
            from persistence import StoreContention
            admin = open_store_admin(state_db_path)
            title = f"WAL file is large ({size // (1024*1024)} MB)"
            _SKIP = ("Large WAL file — cannot prove state.db is quiet (stop the profile's gateway first, then "
                     "run 'hermes doctor --fix' to checkpoint)")
            # Honest disjunction (gate C1): a True here means "held OR unprovable" — never assert a live
            # writer as fact.
            if admin.live_writer_holds():
                # A large WAL is normal while Desktop or the gateway is running; a bare "run --fix" here sent
                # users straight into the second-writer trap (#110054).
                check_warn(title, "(normal while Desktop or the gateway is running, or state.db cannot be "
                                  "inspected — checkpoint only with them stopped)")
                return f.issues.append(_SKIP)
            check_warn(title, "(may indicate missed checkpoints)")
            if not should_fix:
                return f.issues.append(
                    "Large WAL file — stop the profile's gateway, then run 'hermes doctor --fix' to checkpoint")
            held = False
            try:
                with admin.exclusive_repair_guard() as guard:
                    held = True
                    guard.wal_checkpoint_passive()
            except StoreContention as guard_error:
                if held:
                    raise
                check_warn("WAL checkpoint skipped: could not take exclusive ownership of state.db",
                           f"({guard_error}; stop the profile's gateway and re-run 'hermes doctor --fix')")
                return f.issues.append(_SKIP)
            check_ok(f"WAL checkpoint performed ({size // 1024}K → {wal_size() // 1024}K)")
            f.fixed += 1
        elif size > 10 * 1024 * 1024:  # 10 MB
            check_info(f"WAL file is {size // (1024*1024)} MB (normal for active sessions)")


def _retired_wal_holders(f: Finding, state_db_path: Path, _DHH: str) -> bool:
    """Name the processes holding a retired -wal/-shm generation (#110054). Every SessionDB open is
    refused while they live, and the current inode has no holders, so the plain holder count says
    "0 holding the DB open" beside a green state.db line — the opposite of the truth."""
    from hermes_constants import profile_cli_selector
    from sqlite_support import describe_holder_pid
    pids = list(dict.fromkeys(pid for pid, _ in open_store_admin(state_db_path).deleted_sidecar_holders()))
    if not pids:
        return False
    rendered = ", ".join(describe_holder_pid(pid) for pid in pids)
    check_warn(f"{_DHH}/state.db: {len(pids)} process(es) still hold a retired WAL generation ({rendered})",
               "(every new session refuses to open until they exit; health/stats probes skipped)")
    f.issues.append(f"state.db retired WAL generation held by {rendered}{host_gateway_note()} — stop the host "
                    f"gateway, dashboard and cron writers among them ('hermes {profile_cli_selector()}gateway "
                    "stop' stops the ONE host process serving every profile, quit the Desktop app), do not "
                    "delete the WAL yourself, then rerun 'hermes doctor'")
    return True


@doctor_check()
def _check_state_db(should_fix: bool, f: Finding) -> None:
    """state.db session count, FTS write health, schema repair, stats snapshot, WAL size."""
    from hermes_cli.doctor import HERMES_HOME, _DHH
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import profile_scope, store_location
    state_db_path = store_location(profile_scope(home=HERMES_HOME))
    # Nothing to check on a backend without a store file or the physical admin capability.
    if state_db_path is None or isinstance(open_store_admin(state_db_path), AdminUnsupported):
        return
    # A read-only connect on the new generation is itself another opener, so nothing below may run.
    if _retired_wal_holders(f, state_db_path, _DHH):
        return
    if state_db_path.exists():
        _state_db_health(f, should_fix, state_db_path, _DHH)
        _state_db_stats(f.issues, state_db_path)
    else:
        check_info(f"{_DHH}/state.db not created yet (will be created on first session)")
    _state_db_wal(f, should_fix, state_db_path)


# A turn fenced ``unknown`` (the gateway never learned whether it committed) refuses EVERY new turn
# in its chat until it is discarded, and the UI shows nothing. This is the committed fence, not a
# timeout: a merely stalled ``started`` turn past its heartbeat is NOT a wedge and clears itself.
WEDGED_ADMISSION_STATUS = "unknown"
_ADMISSION_TEXT_KEYS = ("text", "content", "message", "prompt")


def _admission_text(payload_json: str, limit: int = 120) -> str:
    """A one-line snippet of the admission's prompt from its payload JSON ('' when it holds none)."""
    def walk(obj, out: list, depth: int = 0) -> None:
        if depth > 4:
            return
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, str) and value.strip() and any(k in key.lower() for k in _ADMISSION_TEXT_KEYS):
                    out.append(value.strip())
                walk(value, out, depth + 1)
        elif isinstance(obj, list):
            for value in obj[:5]:
                walk(value, out, depth + 1)

    try:
        texts: list[str] = []
        walk(json.loads(payload_json or "{}"), texts)
    except (TypeError, ValueError):
        return ""
    return " ".join(texts[0].split())[:limit] if texts else ""


def _short_session_id(session_id: str) -> str:
    """``local-64500b3f86e3...`` → ``local-64500b3f``: the kind prefix plus 8 hex chars, for one output line."""
    kind, _, digest = session_id.partition("-")
    return f"{kind}-{digest[:8]}" if digest else session_id[:8]


def collect_wedged_admissions(state_db_path: Path) -> list[dict]:
    """Every admission fenced ``unknown`` (a wedge), with its session, seq, one-line text and queued-behind count.

    Read-only: one ``mode=ro`` connection that never writes, migrates or repairs. An older store without
    the admission ledger has nothing wedged. Only ``unknown`` counts: ``started`` is a live turn and
    ``terminal`` is settled.
    """
    from contextlib import closing

    import sqlite3

    from hermes_cli.sqlite_safe_read import connect_tracked
    from persistence.sqlite._state.holders import read_only_db_uri

    if not state_db_path.is_file():
        return []
    wedges: list[dict] = []
    with closing(connect_tracked(read_only_db_uri(state_db_path), uri=True, timeout=1.0,
                                 tracking_path=state_db_path, connect_fn=sqlite3.connect)) as conn:
        try:
            lost = conn.execute(
                "SELECT admission_id, target_session_id, seq, payload_json FROM session_admissions "
                "WHERE status=? ORDER BY target_session_id, seq", (WEDGED_ADMISSION_STATUS,)).fetchall()
            for admission_id, session_id, seq, payload_json in lost:
                queued = conn.execute(
                    "SELECT COUNT(*) FROM session_admissions "
                    "WHERE target_session_id=? AND status='queued' AND seq>?",
                    (session_id, seq)).fetchone()[0]
                wedges.append({"session_id": session_id, "admission_id": admission_id, "seq": seq,
                               "queued_behind": queued, "text": _admission_text(payload_json)})
        except sqlite3.Error:
            return []  # no admission ledger yet (or unreadable): _check_state_db owns that finding
    return wedges


@doctor_check("")  # best-effort: an unreadable state.db is _check_state_db's finding
def _check_wedged_sessions(should_fix: bool, f: Finding) -> None:
    """Admissions fenced ``unknown`` that refuse every new turn in their chat, with the exact discard remedy.

    Doctor NEVER discards: it prints the command and records it as a manual issue, with or without --fix.
    """
    from hermes_cli.doctor import HERMES_HOME
    from persistence_assembly import profile_scope, store_location
    state_db_path = store_location(profile_scope(home=HERMES_HOME))
    if state_db_path is None:
        return
    wedges = collect_wedged_admissions(state_db_path)
    if not wedges:
        return check_ok("No wedged sessions (no lost turn is blocking a chat)")
    for wedge in wedges:
        short = _short_session_id(wedge["session_id"])
        behind = (f"{wedge['queued_behind']} turn(s) queued behind it" if wedge["queued_behind"]
                  else "nothing queued behind it yet")
        check_warn(f"Session {short} is wedged by a lost turn (admission {wedge['admission_id']}, "
                   f"seq {wedge['seq']}, {behind})", f"(text: {wedge['text']!r})" if wedge["text"] else "")
        command = f"hermes sessions discard {wedge['session_id']} --admission {wedge['admission_id']} --yes"
        check_info(f"remedy: {command}")
        f.manual_issues.append(
            f"Wedged session {short}: run `{command}` (acknowledges the lost turn; it is not replayed and "
            f"queued turns then run)")


@doctor_check()
def _check_cron_store(should_fix: bool, f: Finding) -> None:
    """The cron store accepts writes and its filesystem is not nearly full (jobs skip otherwise)."""
    from hermes_cli.doctor import HERMES_HOME, _DHH
    from cron.store_health import LOW_FREE_BYTES, free_bytes, probe_report
    cron_dir = HERMES_HOME / "cron"
    if (report := probe_report(cron_dir)) is not None:
        check_warn(f"{_DHH}/cron/ is NOT writable ({report['error']}) — scheduled cron jobs are being skipped")
        return f.issues.append(f"Cron store {report['store']} is not writable: {report['fix']}")
    free = free_bytes(cron_dir) if cron_dir.is_dir() else None
    if free is not None and free < LOW_FREE_BYTES:
        check_warn(f"{_DHH}/cron/ filesystem has only {_human_bytes(free)} free — cron jobs stop when it fills")
        return f.issues.append(f"Free disk space on the filesystem holding {cron_dir}")
    check_ok(f"{_DHH}/cron/ store is writable")


@doctor_check()
def _check_checkpoint_store(should_fix: bool, f: Finding) -> None:
    """/rollback store footprint: warn when checkpoints are on and the store sits above its cap."""
    from agent.checkpoints.maintenance import checkpoint_footprint_notice
    notice = checkpoint_footprint_notice()
    if notice:
        check_warn(notice)


def _plugin_provenance_rows(plugins_dir) -> list:
    """Report local provenance using the update checker's admission rules."""
    from hermes_cli.plugins_provenance import ProvenanceClass, plugins_provenance
    from hermes_cli.plugins_updates import check_local_provenance

    if plugins_dir is None or not Path(plugins_dir).is_dir():
        return [("info", "No plugins directory yet (nothing to check provenance for)", "")]
    try:
        provenances = plugins_provenance(Path(plugins_dir))
    except (OSError, ValueError, RuntimeError) as exc:
        return [("warn", "Plugin provenance could not be read", str(exc))]
    rows = []
    for provenance in provenances:
        result = check_local_provenance(provenance)
        detail = result.needs_fixing or result.reason
        if result.needs_fixing or provenance.klass is ProvenanceClass.DRIFT:
            rows.append(("warn", f"Plugin '{provenance.name}': {detail}", ""))
        elif provenance.klass is ProvenanceClass.MANUAL:
            rows.append(("info", f"Plugin '{provenance.name}' installed manually", detail))
        elif provenance.klass is ProvenanceClass.SELF_CLONED:
            rows.append(("info", f"Plugin '{provenance.name}': self-cloned", detail))
        else:
            rows.append(("ok", f"Plugin '{provenance.name}': provenance in good standing", detail))
    return rows or [("info", "No provenanced plugins found", "")]


@doctor_check("")
def _check_update_provenance(should_fix: bool, f: Finding) -> None:
    """Inspect local plugin update provenance without network or writes."""
    from hermes_constants import get_hermes_home

    printers = {"warn": check_warn, "ok": check_ok, "info": lambda text, detail: check_info(f"{text} {detail}".rstrip())}
    for kind, text, detail in _plugin_provenance_rows(get_hermes_home() / "plugins"):
        printers[kind](text, detail)


def _gh_authenticated() -> bool:
    """Check if gh CLI is authenticated via token file or device flow.

    Plain ``gh auth status`` (exit code only): gh 2.98+ dropped the ``authenticated`` JSON
    field, so ``--json authenticated`` exits 1 even when logged in. Availability is resolved
    through shutil.which (the same probe every other doctor tool check uses); an OS-level
    launch failure (a Store/MSIX shim, a deleted binary) reads as "not authenticated" rather
    than crashing the Skills Hub check. ``gh auth status`` exits 1 when ANY stored account is
    stale, so ``gh api user`` then asks whether the login gh really uses works.
    """
    from hermes_cli.doctor_tools import _safe_which

    if not _safe_which("gh"):
        return False
    try:
        return any(
            subprocess.run(["gh", *args], capture_output=True, timeout=10, check=False).returncode == 0
            for args in (("auth", "status"), ("api", "user", "--silent"))
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@doctor_check()
def _check_skills_hub(should_fix: bool, f: Finding) -> None:
    from hermes_cli.doctor import HERMES_HOME, _DHH
    hub_dir = HERMES_HOME / "skills" / ".hub"
    if check_bool(hub_dir.exists(), "Skills Hub directory exists", ("Skills Hub directory not initialized", "(run: hermes skills list)")):
        lock_file = hub_dir / "lock.json"
        if lock_file.exists():
            with warn_on_error("Lock file", "(corrupted or unreadable)"):
                import json
                count = len(json.loads(lock_file.read_text(encoding="utf-8-sig")).get("installed", {}))
                check_ok(f"Lock file OK ({count} hub-installed skill(s))")
        quarantine = hub_dir / "quarantine"
        q_count = sum(1 for d in quarantine.iterdir() if d.is_dir()) if quarantine.exists() else 0
        if q_count > 0:
            check_warn(f"{q_count} skill(s) in quarantine", "(pending review)")
    from hermes_cli.config import get_env_value
    if get_env_value("GITHUB_TOKEN") or get_env_value("GH_TOKEN"):
        check_ok("GitHub token configured", "(validity checked under API Connectivity)")
    else:
        check_bool(_gh_authenticated(), ("GitHub authenticated via gh CLI", "(full API access — no GITHUB_TOKEN needed)"),
                   ("No GITHUB_TOKEN", f"(60 req/hr rate limit — set in {_DHH}/.env for better rates)"))


# provider -> (checker, ImportError row, ImportError issue, label for "check failed"); every provider
# still bundled or catalog-installed uses the generic check.
_MEMORY_PROVIDER_CHECKS: dict = {}


def _memory_provider_generic(name: str) -> None:
    """Generic check for every memory provider (honcho, hindsight, mem0, openviking, ...)."""
    from plugins.memory import load_memory_provider
    _provider = load_memory_provider(name)
    if _provider and _provider.is_available():
        check_ok(f"{name} provider active")
    elif _provider:
        check_warn(f"{name} configured but not available", "run: hermes memory status")
    else:
        from plugins.memory import find_provider_dir
        from hermes_cli.memory_provider_migration import catalog_install_hint
        hint = catalog_install_hint(name, category="memory") if find_provider_dir(name) is None else None
        check_warn(f"{name} plugin not found", f"run: {hint or 'hermes memory setup'}")


@doctor_check()
def _check_memory_provider(should_fix: bool, f: Finding) -> None:
    from hermes_cli.doctor import HERMES_HOME
    from agent.memory_provider import is_core_memory_provider
    name = _doctor_memory_config(HERMES_HOME).get("provider", "")
    if is_core_memory_provider(name):
        check_ok("Built-in memory active", "(no external provider configured — this is fine)")
        return
    from plugins.memory import parked_provider_notice
    if notice := parked_provider_notice(name):
        check_warn(f"{name} is turned off", "(plugins.disabled lists it, so built-in memory is used)")
        f.manual_issues.append(notice.removeprefix("⚠ "))
        return
    checker, missing_row, missing_issue, label = _MEMORY_PROVIDER_CHECKS.get(name, (None, None, None, name))
    try:
        checker(f.issues) if checker else _memory_provider_generic(name)
    except ImportError as _e:
        if missing_row is None:
            check_warn(f"{label} check failed", str(_e))
        else:
            _fail_and_issue(*missing_row, missing_issue, f.issues)
    except Exception as _e:
        check_warn(f"{label} check failed", str(_e))


@doctor_check("")  # best-effort: an unreadable config is the config check's finding
def _check_plugins_disabled_by_update(should_fix: bool, f: Finding) -> None:
    """Plugins an update turned off (pm.plugin_eviction): every later update retries them."""
    from hermes_cli.doctor import HERMES_HOME
    from pm.plugins_state import RECORD, read_home_selection
    plugins = (read_home_selection(HERMES_HOME) or {}).get("plugins") or {}
    record, disabled = plugins.get(RECORD), set(plugins.get("disabled") or ())
    entries = {name: entry for name, entry in record.items() if name in disabled} if isinstance(record, dict) else {}
    if not entries:
        return
    _section("Plugins Turned Off by an Update")
    for name, entry in entries.items():
        reason = entry.get("reason", "") if isinstance(entry, dict) else ""
        check_warn(f"{name} is off", f"({reason})" if reason else "")
        f.manual_issues.append(f"Plugin '{name}' was turned off by an update; a later update retries it, "
                               f"or run: hermes plugins enable {name}")


@doctor_check("")  # best-effort: an unreadable config is the config check's finding
def _check_plugins_in_both_lists(should_fix: bool, f: Finding) -> None:
    """A plugin in both plugins.enabled and plugins.disabled loads nowhere (the disable wins). Older
    updates left plugins in that state when they had to turn them off. Judged by the loader's gate."""
    from hermes_cli.plugins_discovery import plugins_in_both_lists
    both = plugins_in_both_lists()
    if not both:
        return
    _section("Plugins Listed as Both Enabled and Disabled")
    for name in both:
        check_warn(f"{name} will not load", "(plugins.disabled wins)")
        f.manual_issues.append(f"Plugin '{name}' is in both plugins.enabled and plugins.disabled, so it is off. "
                               f"Turn it on with `hermes plugins enable {name}` (a memory provider also needs "
                               f"memory.provider set), or keep it off with `hermes plugins disable {name}`")


@doctor_check("")  # best-effort: an unreadable plugin tree is discovery's finding
def _check_shadowed_bundled_plugins(should_fix: bool, f: Finding) -> None:
    """Every copy that discovery accepts as overriding a bundled plugin in the ACTIVE profile (#125437 R),
    matched by its path as discovered under the profile's plugin root (a linked checkout counts). Agent plugins
    are loaded here, and one that fails says so with the remedy; dashboard overrides are listed neutrally."""
    from hermes_cli import plugins_overrides
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_constants import get_hermes_home

    root = get_hermes_home() / "plugins"
    agents = plugins_overrides.agent_overrides(root)
    dashboards = plugins_overrides.dashboard_overrides(root)
    if not agents and not dashboards:
        return
    _section("Bundled Plugins With an Override")
    if agents:
        try:
            discover_plugins()  # the load is attempted here, as at a start
        except Exception as exc:  # health: allow BLE001 -- doctor reports; a plugin loader crash must not end the run
            check_warn("Plugin discovery failed while checking overrides", f"({exc})")
    manager = get_plugin_manager()
    for key, path in agents:
        plugin = manager._plugins.get(key)
        if plugin is not None and getattr(plugin, "load_failed", False) \
                and os.path.normcase(os.path.abspath(str(plugin.manifest.path or ""))) == os.path.normcase(os.path.abspath(path)):
            check_warn(f"{key}: your copy at {path} failed to load", f"({plugin.error})")
            f.manual_issues.append(plugins_overrides.message(key, path, plugin.error or "unknown error"))
        else:
            check_ok(f"{key}: your copy at {path} overrides the built-in copy")
    for name, path in dashboards:
        check_ok(f"{name} (dashboard): your copy at {path} overrides the built-in copy",
                 "(its load errors show in the dashboard log)")


@doctor_check("")  # best-effort: an unreadable install record is the plugins commands' finding
def _check_enabled_plugins_missing(should_fix: bool, f: Finding) -> None:
    """Enabled plugins Hermes installed whose folder was deleted: nothing loads, and nothing else says so."""
    from hermes_cli.plugins_cmd import _discover_all_plugins, _read_install_metadata
    from hermes_cli.plugins_cmd_listing import missing_enabled_plugins, reinstall_hint
    missing = missing_enabled_plugins(_discover_all_plugins(), _read_install_metadata())
    if not missing:
        return
    _section("Enabled Plugins With Missing Files")
    for name, record in missing.items():
        check_warn(f"{name} will not load", "(its installed files are gone)")
        f.manual_issues.append(f"Plugin '{name}' is enabled but its files are gone. {reinstall_hint(name, record)}")


@doctor_check("")  # best-effort: profile enumeration must never break doctor
def _check_profiles(should_fix: bool, f: Finding) -> None:
    from hermes_constants import PROFILE_ID_RE
    from hermes_cli.config_backend import config_exists
    from hermes_cli.profiles import _wrapper_path, list_profiles, _get_wrapper_dir, profile_exists
    import re as _re
    named_profiles = [p for p in list_profiles() if not p.is_default]
    if not named_profiles:
        return
    _section("Profiles")
    check_ok(f"{len(named_profiles)} profile(s) found")
    wrapper_dir = _get_wrapper_dir()
    for p in named_profiles:
        parts = [text for cond, text in (
            (p.gateway_running, "gateway running"), (p.model, (p.model or "")[:30]),
            (not config_exists(p.path / "config.yaml"), "⚠ missing config"), (not (p.path / ".env").exists(), "no .env"),
            (p.alias_path is None, "no alias")) if cond]
        check_ok(f"  {p.name}: {', '.join(parts) if parts else 'configured'}")
    # Orphan wrappers
    if wrapper_dir.is_dir():
        for wrapper in wrapper_dir.iterdir():
            if not wrapper.is_file():
                continue
            with warn_on_error(""):
                _m = _re.search(r"hermes -p (\S+)", wrapper.read_text(encoding="utf-8-sig"))
                if _m and not profile_exists(_m.group(1)):
                    alias = wrapper.stem if _wrapper_path(wrapper.stem) == wrapper else wrapper.name
                    fix = f"hermes profile alias {alias} --remove" if PROFILE_ID_RE.match(alias) else f"delete {wrapper}"
                    check_warn(f"Orphan alias: {alias} → profile '{_m.group(1)}' no longer exists", f"(remove with: {fix})")
    # Same helper as the multiplex migration preflight, so doctor names the duplicates that make
    # `hermes gateway migrate --multiplex` refuse (and made pre-multiplex standalone gateways race).
    from hermes_cli.gateway_migrate import duplicate_credential_findings
    for line in duplicate_credential_findings():
        check_warn("Duplicate platform credential across profiles", f"({line})")
        f.manual_issues.append(line)
