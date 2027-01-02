#!/usr/bin/env python3
"""File Tools Module - LLM agent file manipulation tools.

Companions: ``file_tools_paths`` (task-aware resolution), ``file_tools_write_guards``
(write-side guards), ``file_tools_read_tracking`` (per-task dedup / loop-detection /
staleness state).
"""

import base64
import binascii
import errno
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import stat
import threading
import time
from contextlib import ExitStack
from functools import partial
from itertools import islice
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Optional

from agent.file_safety import (
    get_nt_namespace_error, get_read_block_error, get_write_denied_error, is_blocked_device_path, write_approval_key)
from tools import results as _results
from tools.results import GUARDRAIL_REFUSAL_KEY, current_archive_path, expired_archive_fields, policy_stop_fields
from tools.user_device.routes import current_machine_shell
from tools.builtin.files.fuzzy import fuzzy_find_and_replace
from tools.builtin.files.v4a import PATCH_SHAPE_ERROR, PatchShape, patch_shape
from tools.builtin.files.binary import has_binary_extension, is_sqlite_database
from tools.builtin.files.result_paths import ResultPaths
from tools.skill_provenance import is_background_review
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.search import PreviewMatch
from tools.builtin.files.models import (
    DEFAULT_READ_LIMIT, ReadResult, _strip_terminal_fence_leaks, cell_read_fields,
    count_conflict_blocks, directory_listing,
    normalize_read_pagination, normalize_search_pagination,
    tail_request, tail_start)
from tools.builtin.files.remote_listing import remote_directory_listing
from tools.builtin.files import guards as _write_guards, state as file_state
from hermes_platform.host import facts
from agent import redact
from agent.redact import _is_secret_file_arg, redact_sensitive_text
from agent.redaction.cut import CUT_LINE_MARK, seal
from hermes_constants import hermes_home_key
from terminal_backends.hosted_scope import current_sandbox_key
from terminal_backends.backends import task_env_type
from terminal_backends.workspace_paths import (
    _expand_tilde, _hosted_tilde, _path_resolution_warning, _resolve_base_dir, _resolve_entry_for_task,
    _resolve_path_for_task)
from tools.builtin.files.guards import (
    _READ_DEDUP_STATUS_MESSAGE, _approval_required_write_refusal, _check_binary_document_write,
    _check_cross_profile_path, _check_protected_instruction_write, _check_sensitive_path,
    _is_internal_file_tool_content, _stale_overwrite_blocker, _stale_write_refusal)
from tools.builtin.files.tracking import (
    _bump_consecutive, _cap_read_tracker_data,
    _check_not_found_cache, _dedup_lookup, _dedup_version,
    _file_metadata, _file_version, _invalidate_dedup_for_path, _is_unchanged, _on_host,
    _mark_verification_stale, _note_read_coverage, _note_read_served, _patch_failure_lock,
    _patch_failure_tracker, _read_tracker, _read_tracker_lock, _record_not_found,
    _record_patch_failure, _reset_patch_failures, _task_data, is_programmatic_read)

logger = logging.getLogger(__name__)


_EXPECTED_WRITE_ERRNOS = {errno.EACCES, errno.EPERM, errno.EROFS}

# Read-size guard. Model-agnostic, so characters proxy tokens: 100K chars is
# ~25-35K tokens across typical tokenisers. Configurable: file_read_max_chars.
_DEFAULT_MAX_READ_CHARS = 100_000
_ARCHIVE_GUTTER_CHARS = 16  # '<n>|' line-number gutter plus newline, generously
def _get_max_read_chars() -> int:
    """Return ``file_read_max_chars`` from config.yaml (default on missing/invalid). No module
    cache: ``load_config_readonly`` is already mtime+path cached, and a process-lifetime slot
    would pin the launch profile's value under the multiplexed gateway."""
    try:
        from hermes_cli.config import load_config_readonly
        val = load_config_readonly().get("file_read_max_chars")
    except Exception:
        val = None
    valid = isinstance(val, (int, float)) and val > 0
    return int(val) if valid else _DEFAULT_MAX_READ_CHARS


def _truncate_to_char_budget(content: str, max_chars: int) -> tuple[str, int, bool]:
    """Trim line-numbered ``read_file`` content to the last COMPLETE line within *max_chars*.

    Returns ``(kept_text, lines_kept, truncated)`` so the caller can offer a
    ``next_offset`` instead of rejecting the read. If not even the first line
    fits it is clamped mid-line so the read is never empty and the cursor advances.

    Ported in spirit from nearai/ironclaw#5029 (dual line/byte cap on ``read_file``). Where hermes
    previously hard-rejected an oversized read (forcing the model to guess a smaller ``limit`` and burn a
    round-trip returning nothing), this trims the content to the last *complete line* that fits within
    ``max_chars`` and reports how many lines were kept so the caller can offer a ``next_offset``
    continuation.
    """
    if len(content) <= max_chars:
        return content, (content.count("\n") + 1 if content else 0), False

    lines = content.split("\n")
    kept: list[str] = []
    running = 0
    for line in lines:
        addition = len(line) + (1 if kept else 0)  # +1 for the rejoining "\n"
        if running + addition > max_chars:
            break
        kept.append(line)
        running += addition
    if not kept:
        kept.append(lines[0][:max_chars])
    return "\n".join(kept), len(kept), True


def _apply_char_budget(result_dict: dict, content: str, offset: int, total_lines, max_chars: int) -> str:
    """Trim *content* to the char budget, annotate *result_dict* with the
    continuation hint, and return the trimmed text."""
    trimmed, lines_kept, _ = _truncate_to_char_budget(content, max_chars)
    next_offset = offset + lines_kept
    result_dict["content"] = trimmed
    result_dict["truncated"] = True
    result_dict["truncated_by"] = "bytes"
    result_dict["hint"] = (
        f"Output truncated at the {max_chars:,}-char read budget after "
        f"{lines_kept} line(s) (showing lines {offset}-{next_offset - 1} of "
        f"{total_lines}).")
    if not isinstance(total_lines, int) or next_offset <= total_lines:
        result_dict["next_offset"] = next_offset
        result_dict["hint"] += f" Use offset={next_offset} to continue."
    # A newline exactly at the boundary means the first line fit in full.
    if len(content) > max_chars and content.find("\n", 0, max_chars + 1) == -1:
        result_dict["truncated_lines"] = True
        result_dict["hint"] += (
            " Note: the first line alone exceeded the budget and was "
            "clamped mid-line; its remainder is not retrievable via offset.")
    return trimmed


def _redact_page(content: str, uncut: str, cut_lines: dict[int, str], offset: int, secret_file: bool) -> str:
    """*content* with its secrets hidden, without the part of one that a shortened line ends in. *uncut* is the
    page before the char budget."""
    def hide(text: str) -> str:
        return redact_sensitive_text(text, file_read=True, secret_file=secret_file)

    rows = content.split("\n")
    first = uncut.split("\n", 1)[0]
    if len(rows) == 1 and len(rows[0]) < len(first):
        rest = first[len(rows[0]):].removesuffix(CUT_LINE_MARK) + cut_lines.get(offset, "")
        rows[0] = hide(seal("", rows[0], rest, hide))
    for number, after in cut_lines.items():
        row = number - offset
        if row < len(rows) and rows[row].endswith(CUT_LINE_MARK):
            # Hidden before the mark goes on: "...", put right after a value, reads as already shortened.
            rows[row] = hide(seal("", rows[row].removesuffix(CUT_LINE_MARK), after, hide)) + CUT_LINE_MARK
    return hide("\n".join(rows))


# Above this size, a wide read (limit > 200) gets a hint toward targeted reads.
_LARGE_FILE_HINT_BYTES = 512_000

def _current_version_for_ops(
    resolved: str | None,
    file_ops,
    *,
    expected_sha256: str | None = None,
    snapshot: tuple | None = None,
) -> file_state.Version | None:
    """Mint the target backend's current Version for *resolved*.

    Non-host backends return ``UNKNOWN`` without touching the controller host's disk.
    Returns ``None`` when the path does not exist on the host or raced past *expected_sha256*.
    """
    if not resolved:
        return None
    if not _on_host(resolved) or not _file_ops_uses_host_paths(file_ops):
        return file_state.UNKNOWN
    snap = snapshot or _file_version(resolved)
    if snap is None:
        return None
    if expected_sha256 is not None and snap[-1].hex() != expected_sha256:
        return None
    return file_state.version_from_snapshot(snap)


def _file_ops_uses_host_paths(file_ops) -> bool:
    """True when *file_ops* targets the host filesystem (only then may we stat paths
    or rewrite V4A headers to host-absolute paths; sandboxes have their own namespace)."""
    env = getattr(file_ops, "env", None)
    if env is None:
        return True
    from terminal_backends.environment import env_uses_host_filesystem

    return env_uses_host_filesystem(env)


# V4A file headers: group 1 = header prefix, 2 = op, 3 = path. ``\s*`` after
# ``***`` mirrors patch_parser's leniency (``***Update File:`` applies, so it
# must be checked).
_V4A_SINGLE_HEADER_RE = re.compile(r'^(\*\*\*\s*(Update|Add|Delete)\s+File:\s*)(.+)$', re.MULTILINE)
_V4A_MOVE_HEADER_RE = re.compile(r'^(\*\*\*\s*Move\s+File:\s*)(.+?)\s*->\s*(.+)$', re.MULTILINE)


def _rewrite_v4a_patch_paths_for_host(patch: str, path_to_resolved: dict, path_to_entry: dict,
                                      file_ops, task_id: str = "default") -> str:
    """Rewrite V4A file headers to the resolved host paths (host backends only).

    The shell layer must patch the SAME files ``patch_tool`` resolved for
    locking/staleness, not re-resolve a relative header against its own cwd
    (which can differ — the git-worktree cwd bug). Delete and Move headers take
    ``path_to_entry``: they act on a symlink itself, never on its target.

    In a hosted scope only a ``~`` header changes, to the sandbox's home; every other header is the
    sandbox's to anchor and is sent as written.
    """
    from terminal_backends.hosted_scope import hosted_scope
    hosted = hosted_scope() is not None
    if not _file_ops_uses_host_paths(file_ops) and not hosted:
        return patch

    def _res(raw: str, entry: bool = False) -> str:
        raw = raw.strip()
        if hosted:
            return _hosted_tilde(raw, task_id) if raw.startswith("~") else raw
        return (path_to_entry if entry else path_to_resolved).get(raw) or raw

    def _as_written(m: re.Match) -> bool:
        return hosted and not any(g.strip().startswith("~") for g in m.groups()[1:])

    patch = _V4A_SINGLE_HEADER_RE.sub(
        lambda m: m.group(0) if _as_written(m) else f"{m.group(1)}{_res(m.group(3), entry=m.group(2) == 'Delete')}",
        patch)
    return _V4A_MOVE_HEADER_RE.sub(
        lambda m: m.group(0) if _as_written(m)
        else f"{m.group(1)}{_res(m.group(2), entry=True)} -> {_res(m.group(3), entry=True)}", patch)


def _is_blocked_device(filepath: str, base_dir: str | PurePath | None = None) -> bool:
    """True if the path (literal, any symlink hop, or final realpath) is a blocked device.

    Literal first so /dev/stdin is caught before resolving to a terminal path;
    every symlink hop is checked so an alias cannot bypass the guard.
    """
    from terminal_backends.hosted_scope import hosted_scope
    expanded = _expand_tilde(filepath)
    if base_dir is not None and not os.path.isabs(expanded):
        expanded = os.path.join(os.fspath(base_dir), expanded)
    normalized = os.path.normpath(expanded)
    if is_blocked_device_path(normalized):
        return True
    if hosted_scope() is not None:
        return False  # a sandbox path: its symlinks are not this host's to follow

    seen: set[str] = set()
    current = normalized
    for _ in range(20):
        try:
            target = os.readlink(current)
        except OSError:
            break
        if not os.path.isabs(target):
            target = os.path.join(os.path.dirname(current), target)
        target = os.path.normpath(target)
        if is_blocked_device_path(target):
            return True
        if target in seen:
            break
        seen.add(target)
        current = target

    try:
        resolved = os.path.normpath(os.path.realpath(normalized))
    except (OSError, ValueError):
        return False
    return is_blocked_device_path(resolved)


def _filter_read_blocked_search_results(result, paths: ResultPaths) -> int:
    """Remove credential/cache/env paths from a SearchResult in-place; return the omitted count."""
    omitted = 0

    def _allowed(path: str) -> bool:
        nonlocal omitted
        if paths.blocked(path):
            omitted += 1
            return False
        return True

    if getattr(result, "matches", None):
        result.matches = [m for m in result.matches if _allowed(m.path)]
    if getattr(result, "files", None):
        result.files = [f for f in result.files if _allowed(f)]
    if getattr(result, "counts", None):
        result.counts = {f: c for f, c in result.counts.items() if _allowed(f)}
    if getattr(result, "zero_match_hints", None):
        # A hint is steering text, not a result row: a denied hit leaves it silently (no
        # "_omitted" line), or a match count that tracks a guess would still be an oracle.
        result.drop_hint_paths(paths.blocked)
    return omitted


def _is_expected_write_exception(exc: Exception) -> bool:
    """Return True for expected write denials that should not hit error logs."""
    return isinstance(exc, PermissionError) or (
        isinstance(exc, OSError) and exc.errno in _EXPECTED_WRITE_ERRNOS)


# ── ShellFileOperations per terminal environment ─────────────────────────
_file_ops_lock = threading.Lock()
_file_ops_cache: dict = {}


def _create_terminal_env_for_file_ops(raw_task_id: str, task_id: str):
    """Build the terminal environment for *task_id* via the shared ``_create_configured_env``,
    so a file tool that runs before any terminal command still gets the configured backend."""
    from terminal_backends.config import _is_container_backend, coerce_ssh_remote_cwd
    from tools.terminal_tool import (
        _create_configured_env, _get_env_config, _is_mounted_host_cwd, _is_unusable_container_cwd,
        _resolve_task_host_cwd, _select_image, resolve_task_overrides, tool_session_cwd)

    config = _get_env_config()
    overrides = resolve_task_overrides(raw_task_id)
    env_type = task_env_type(config, overrides)
    try:
        recorded_cwd = tool_session_cwd(raw_task_id)
    except Exception:
        recorded_cwd = None
    cwd = coerce_ssh_remote_cwd(overrides.get("cwd") or recorded_cwd or config["cwd"], env_type)
    # Re-apply the container cwd guard: a gateway/TUI/ACP override is a raw HOST
    # path and ``docker run -w <host-path>`` makes search_files & co silently
    # return nothing. Valid in-container overrides (/workspace, /root) pass.
    # Re-apply the container cwd guard that _get_env_config() already ran on config["cwd"] (see #50636). A
    # per-task cwd override registered by the gateway/TUI/ACP for workspace tracking is a raw host path
    # (e.g. a Desktop session's /Users/<me>/workspace or C:\\Users\\<me>). On a container backend that
    # reaches ``docker run -w <host-path>`` and the container starts in a directory that doesn't exist
    # inside the sandbox, so search_files and friends silently return empty results (#54447). Sanitize it
    # back to the already-validated config["cwd"] so the override can't bypass the guard.
    host_cwd = _resolve_task_host_cwd(config, raw_task_id)
    if _is_container_backend(env_type) and _is_unusable_container_cwd(cwd, mounted_host=host_cwd):
        fallback = "/workspace" if _is_mounted_host_cwd(cwd, host_cwd) else config["cwd"]
        if cwd != fallback:
            logger.info(
                "Ignoring host/relative cwd override %r for %s backend "
                "(won't exist in sandbox). Using %r instead.",
                cwd, env_type, fallback)
        cwd = fallback
    logger.info("Creating new %s environment for task %s...", env_type, task_id[:8])
    terminal_env = _create_configured_env(
        config, env_type, image=_select_image(env_type, overrides, config), cwd=cwd,
        timeout=config["timeout"], task_id=task_id,
        host_cwd=host_cwd, overrides=overrides,
    )
    return env_type, terminal_env


def _get_file_ops(task_id: str = "default") -> ShellFileOperations:
    """Get or create ShellFileOperations for the task's terminal environment.

    Uses terminal_tool's per-task creation locks (no duplicate sandboxes).
    Subagent task_ids collapse to "default" (``_resolve_container_task_id``) so
    delegate_task children share the parent's container; RL/benchmark task_ids
    with a registered env override keep their isolation. In a hosted scope every
    task id resolves to the agent's sandbox, so these operations run there.
    """
    from tools.terminal_tool import (
        _active_environments, _env_lock, _last_activity, _start_cleanup_thread,
        _creation_locks, _creation_locks_lock, _cached_env_on_backend, _lookup_active_env,
        _planned_backends, _resolve_container_task_id, get_session_cwd, record_session_cwd)

    raw_task_id = task_id or "default"
    task_id = _resolve_container_task_id(raw_task_id)
    backends = _planned_backends(raw_task_id)

    # Fast path: cached AND built on the environment still registered for the key. The cleanup
    # thread may have killed it, and an eviction (degraded backend, sandbox image switch) drops it
    # without touching this cache, so a fresh env under the same key must not inherit the dead one.
    # An env on a backend other than the planned one is never reused (``_cached_env_on_backend``).
    # Named SSH callers share the transport, but each shell has its own PATH.
    # Keep executable lookups on a call-local wrapper around the live environment.
    shell = current_machine_shell.get()
    private_shell = shell is not None and shell.env_task == raw_task_id
    with _file_ops_lock:
        cached = None if private_shell else _file_ops_cache.get(task_id)
    if cached is not None:
        with _env_lock:
            live = _cached_env_on_backend(task_id, backends)
            if live is not None and live is cached.env:
                _last_activity[task_id] = time.time()
                return cached
            # Env was cleaned up: rescue its cwd into the session record FILL-ONLY
            # (``cached.cwd`` is the SHARED env's cwd, not this session's own).
            # Environment was cleaned up -- preserve the old cwd in the session record before invalidating
            # the stale cache entry (fixes #26211: silent file-creation failures in long-running
            # conversations). Usually a no-op: every completed command already recorded its cwd. Fill-only:
            # ``cached.cwd`` is a snapshot of the SHARED env's cwd at cache-build time, so it is not
            # attributable to this session (same class as the interrupted-command bug, #85658). Rescue a
            # session that has no record, but never overwrite a record the session wrote for itself.
            # A wrapper displaced because it runs on another backend (a local env under an ssh plan)
            # holds a directory of that backend, never one for the planned env: nothing to rescue.
            old_tag = getattr(getattr(cached, "env", None), "env_type", None)
            old_cwd = None if isinstance(old_tag, str) and old_tag not in backends else getattr(cached, "cwd", None)
            if old_cwd:
                try:
                    if get_session_cwd(raw_task_id) is None:
                        record_session_cwd(raw_task_id, old_cwd)
                except Exception:
                    pass
            with _file_ops_lock:
                _file_ops_cache.pop(task_id, None)

    with _creation_locks_lock:
        task_lock = _creation_locks.setdefault(task_id, threading.Lock())

    with task_lock:
        # Double-check: another thread may have created it while we waited.
        with _env_lock:
            terminal_env = _lookup_active_env(task_id, None, backends)
        if terminal_env is None:
            env_type, terminal_env = _create_terminal_env_for_file_ops(raw_task_id, task_id)
            with _env_lock:
                _active_environments[task_id] = terminal_env
                _last_activity[task_id] = time.time()
            _start_cleanup_thread()
            logger.info("%s environment ready for task %s", env_type, task_id[:8])

    file_ops = ShellFileOperations(terminal_env)
    if not private_shell:
        with _file_ops_lock:
            _file_ops_cache[task_id] = file_ops
    return file_ops


def clear_file_ops_cache(task_id: str | None = None, *, keep_write_baselines: bool = False):
    """Clear file-operation state for a finished task, or all tasks.

    *keep_write_baselines*: the next turn reuses *task_id* (the gateway passes its session id), so it
    keeps knowing the files it has seen in full (``FileLedger.forget_task``).
    """
    with _file_ops_lock:
        if task_id:
            _file_ops_cache.pop(task_id, None)
        else:
            _file_ops_cache.clear()

    with _read_tracker_lock:
        if task_id:
            _read_tracker.pop(task_id, None)
        else:
            _read_tracker.clear()

    with _patch_failure_lock:
        if task_id:
            _patch_failure_tracker.pop(task_id, None)
        else:
            _patch_failure_tracker.clear()

    if task_id:
        file_state.get_registry().forget_task(task_id, next_turn_reuses_id=keep_write_baselines)
    else:
        file_state.get_registry().clear()


_SPECIAL_FILE_KINDS = (
    (stat.S_ISFIFO, "a FIFO (named pipe)"),
    (stat.S_ISSOCK, "a socket"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"))


def _special_file_kind(path) -> str | None:
    """Human name for a non-regular file type that would hang a read, else None.

    Stat-based sibling of ``_is_blocked_device``: a FIFO/socket in a workspace
    hangs like ``/dev/zero`` but has no recognizable name. Host filesystems
    only; unstattable paths return None and flow to the normal read path.
    """
    try:
        mode = os.stat(os.fspath(path)).st_mode  # follows symlinks, matching a real read
    except OSError:
        return None
    if stat.S_ISREG(mode) or stat.S_ISDIR(mode):
        return None
    return next((label for predicate, label in _SPECIAL_FILE_KINDS if predicate(mode)),
                "a special (non-regular) file")


def _read_extracted_document(path: str, _resolved, offset: int, limit: int, task_id: str,
                             tail: int | None = None) -> str | None:
    """Render an extractable document (.docx/.xlsx/.pdf/...) as paginated text.

    Returns the JSON result, a tool_error for an actionable extraction failure
    (size cap, encrypted, malformed), or ``None`` to fall through to the normal
    read path. Runs BEFORE the binary-extension guard.
    """
    from terminal_backends.hosted_scope import hosted_scope
    from tools.builtin.files.extract import (
        ANYDOC_EXTENSIONS, EXTRACTABLE_EXTENSIONS, MAX_DOCUMENT_BYTES, ExtractionError,
        extract_document_bytes, is_extractable_document)
    from tools.results import get_max_line_length
    from tools.results import is_pruned_archive, pageable_archive_text
    if hosted_scope() is not None:
        return None  # extraction parses the bytes in host temp files and host tools; the binary guard answers

    # A pruned tool result is archived byte-exact, so JSON output (or any one-line output) is a line the
    # per-line cap would cut with no way to continue: page its text, long lines wrapped at the cap.
    archived = is_pruned_archive(str(_resolved))
    wrapped, wrap_width = False, 0
    if not (archived or is_extractable_document(str(_resolved))):
        return None
    file_ops = _get_file_ops(task_id)
    if archived and (sync_manager := getattr(getattr(file_ops, "env", None), "_sync_manager", None)) is not None:
        # A file-synced sandbox gets new cache files on its next (rate-limited) sync; an archive written since
        # must be there before this read, or the model is told it expired.
        try:
            sync_manager.sync(force=True)
        except Exception:  # health: allow BLE001 -- a failed push leaves the read to report what the sandbox has
            logger.debug("Archive sync before read failed for %s", path, exc_info=True)
    # The sandbox resolves its own ``~`` and cwd: _resolved expanded them with the host's, so a sandbox
    # gets the path as the model gave it, like the ordinary read in read_file_tool.
    byte_path = str(_resolved) if _file_ops_uses_host_paths(file_ops) else path
    try:
        binary = file_ops.read_file_bytes(byte_path, max_bytes=MAX_DOCUMENT_BYTES)
        if binary._not_regular and (listing := _remote_directory_listing(path, task_id)):
            return listing
        if binary.error or binary.base64_content is None:
            raise ExtractionError(binary.error or "Document bytes unavailable")
        document_bytes = base64.b64decode(binary.base64_content, validate=True)
        if archived:
            # Each wrapped line, gutter included, must also fit the read budget: a line the budget cuts
            # mid-way advances next_offset past its remainder.
            wrap_width = max(1, min(get_max_line_length(), _get_max_read_chars() - _ARCHIVE_GUTTER_CHARS))
            extracted_text, wrapped = pageable_archive_text(
                document_bytes.decode("utf-8", errors="replace"), str(_resolved), wrap_width)
        else:
            extracted_text = extract_document_bytes(document_bytes, str(_resolved))
    except (ExtractionError, ValueError, binascii.Error) as exc:
        logger.debug("document extraction failed for %s", path, exc_info=True)
        # Binary formats surface the specific failure (fallthrough would only
        # give a generic binary error); .ipynb and byte-transport errors fall through.
        _doc_ext = _resolved.suffix.lower()
        _binary_doc = _doc_ext in ANYDOC_EXTENSIONS or (
            _doc_ext in EXTRACTABLE_EXTENSIONS and _doc_ext != ".ipynb")
        if (_binary_doc and isinstance(exc, ExtractionError)
                and not str(exc).startswith("Unsupported document type")):
            return tool_error(
                f"Cannot read '{path}' ({_doc_ext}): document "
                f"extraction failed — {exc}. Use terminal utilities "
                "to inspect or convert the file.")
        return None

    lines = extracted_text.splitlines()
    total_lines = len(lines)
    offset = tail_start(total_lines, tail, offset)
    end_line = offset + limit - 1
    # A blank final row is part of the page, not a string terminator.
    cut_lines: dict[int, str] = {}
    numbered, truncated_lines = ShellFileOperations._number_lines(lines[offset - 1:end_line], offset, cut_lines)
    result_dict = {
        "content": numbered,
        "total_lines": total_lines,
        "file_size": binary.file_size,
        "truncated": total_lines > end_line,
        "extracted_document": True}
    if truncated_lines:  # clipped rows are not recoverable by paging; say so like the plain read path
        result_dict["truncated_lines"] = True
    if wrapped:  # the archive file itself is byte-exact; only this view splits its long lines
        result_dict["long_lines_wrapped_at"] = wrap_width
    if result_dict["truncated"]:
        result_dict["hint"] = (
            f"Use offset={end_line + 1} to continue reading "
            f"(showing {offset}-{min(end_line, total_lines)} of {total_lines} lines)")
    max_chars = _get_max_read_chars()
    if len(result_dict["content"]) > max_chars and not is_programmatic_read():
        _apply_char_budget(result_dict, result_dict["content"], offset, total_lines, max_chars)
    if result_dict["content"]:
        rendered = result_dict["content"]
        result_dict["content"] = _redact_page(rendered, numbered, cut_lines, offset, _is_secret_file_arg(str(_resolved)))
        redacted = result_dict["content"] != rendered
    else:
        redacted = False
    result_dict.update(cell_read_fields(result_dict["content"], is_programmatic_read(),
                                       offset=offset, limit=limit, total_lines=total_lines))
    if (offset == 1 and not result_dict["truncated"] and not redacted
            and not truncated_lines and not result_dict.get("truncated_lines")):
        # SQLite gets UNKNOWN: hashing opens and closes a descriptor, which drops this
        # process's own locks on a database it has open (#162877).
        resolved_str = str(_resolved)
        _invalidate_dedup_for_path(resolved_str, task_id)
        # A sandbox path names no file of this host, so it gets UNKNOWN too, like the plain read.
        if is_sqlite_database(resolved_str) or not _file_ops_uses_host_paths(file_ops):
            version = file_state.UNKNOWN
        else:
            snap = _file_version(resolved_str)
            version = file_state.version_from_snapshot(snap) if snap is not None else file_state.UNKNOWN
        file_state.get_ledger().saw(task_id, resolved_str, version, complete=True)
    return json.dumps(result_dict, ensure_ascii=False)


def _read_continuation(result_dict: dict, offset: int, end_line: int) -> dict | None:
    """Where a truncated read stopped (``None`` when it reached the end), in the
    fields a refusal of a repeat must carry so the model can page on."""
    if not result_dict.get("truncated"):
        return None
    return {"truncated": True, "next_offset": end_line + 1,
            "total_lines": result_dict.get("total_lines"), "shown_lines": f"{offset}-{end_line}"}


def _continuation_note(cont: dict) -> str:
    return (f" That read was truncated after lines {cont['shown_lines']} of "
            f"{cont['total_lines']}: call read_file with offset={cont['next_offset']} "
            "to read the rest.")


def _dedup_stub_or_block(task_data: dict, dedup_key: tuple, path: str) -> str:
    """Return the "unchanged" stub for a repeated identical read, escalating to a
    hard BLOCK after 2 stubs so weak tool-followers don't loop forever. A repeat of
    a TRUNCATED read names its ``next_offset`` in both, or "still current" strands
    the model on the first page with no way to the rest."""
    with _read_tracker_lock:
        hits = task_data["dedup_hits"].get(dedup_key, 0) + 1
        task_data["dedup_hits"][dedup_key] = hits
        cont = task_data.get("dedup_continuations", {}).get(dedup_key)
        _cap_read_tracker_data(task_data)
    note = _continuation_note(cont) if cont else ""

    if hits >= 2:
        return tool_error(
            f"BLOCKED: You have called read_file on this "
            f"exact region {hits + 1} times and the file "
            "has NOT changed. STOP calling read_file for "
            "this range — the content from your earlier "
            "read_file result in this conversation is "
            "still current. Proceed with your task using "
            "the information you already have." + note,
            path=path,
            already_read=hits + 1,
            **(cont or {}),
            # A REFUSAL the harness chose, not a failure the tool hit: without the
            # marker the failure classifiers count the block and a repeated read
            # escalates to `repeated_exact_failure_steer` over calls that never failed.
            **{GUARDRAIL_REFUSAL_KEY: True})

    return json.dumps({
        "status": "unchanged",
        "message": _READ_DEDUP_STATUS_MESSAGE + note,
        "path": path,
        "dedup": True,
        "content_returned": False,
        **(cont or {}),
    }, ensure_ascii=False)


def _record_successful_read(task_data: dict, task_id: str, path: str, resolved_str: str,
                            offset: int, limit: int, dedup_key: tuple, *, partial: bool,
                            redacted: bool = False, end_line: int | None = None,
                            total_lines=None, version_before=None, snapshot=None,
                            uses_host: bool = True, content: str | None = None,
                            continuation: dict | None = None) -> int:
    """Bookkeeping after a real (non-stub) read; returns the consecutive-read count."""
    ledger = file_state.get_ledger()
    snap = (snapshot or _file_version(resolved_str)) if (uses_host and version_before is not None) else None
    stable = snap is not None and snap[:-1] == version_before == _file_metadata(resolved_str)
    ledger_version = file_state.version_from_snapshot(snap) if snap is not None else file_state.UNKNOWN
    complete = seen_before = False
    with _read_tracker_lock:
        count, dedup = _note_read_served(task_data, dedup_key, path, offset, limit, content, continuation)
        task_data["read_history"].add((path, offset, limit))
        if stable and snap is not None and count < 4:
            dedup[dedup_key] = _dedup_version(snap)
            complete = seen_before = ledger.has_complete_view(task_id, resolved_str, ledger_version)
            if not complete:
                complete = not partial
                if partial and end_line is not None:
                    complete, redacted = _note_read_coverage(
                        task_data, resolved_str, snap, offset, end_line, total_lines, redacted)
                complete = complete and not redacted
        elif not uses_host:
            complete = not partial and not redacted
        if not stable or count >= 4:
            task_data["dedup"].pop(dedup_key, None)
            task_data["dedup_generation_reads"].discard(dedup_key)
        _cap_read_tracker_data(task_data)

    if ledger_version != file_state.UNKNOWN or not uses_host:
        # An earlier full view stands by itself; only a read that showed the whole file now is a new one.
        ledger.saw(task_id, resolved_str, ledger_version,
                   complete=complete and not (seen_before and (partial or redacted)))

    if complete and uses_host:
        try:
            from tools.skill_manager_guards import mark_background_review_skill_read
            mark_background_review_skill_read(Path(resolved_str))
        except Exception:
            logger.debug("background-review read-mark failed", exc_info=True)
    return count


def _read_device_base(path: str, task_id: str) -> tuple[Path | PurePosixPath | None, bool]:
    """The base the device check anchors a relative read on, and whether the read is unanchored. In a hosted scope
    with no known sandbox cwd the relative path is the sandbox's to anchor, sent as written (as search does)."""
    try:
        return (None if Path(path).expanduser().is_absolute() else _resolve_base_dir(task_id)), False
    except ValueError:
        from terminal_backends.hosted_scope import hosted_scope
        if hosted_scope() is None:
            raise
        return None, True


def _denied_or_directory_listing(resolved, task_id: str) -> str | None:
    """The denylist refusal for a read, else a host directory's listing (``ls -la``), else None.
    The denylist runs first so a protected directory is never listed."""
    block_error = get_read_block_error(str(resolved))
    if block_error:
        return tool_error(block_error)
    if _file_ops_uses_host_paths(_get_file_ops(task_id)) and os.path.isdir(resolved):
        cell = is_programmatic_read()  # a cell gets every entry; the model's table keeps to the read budget
        listing = directory_listing(str(resolved), structured=cell, max_chars=None if cell else _get_max_read_chars())
        return json.dumps(listing, ensure_ascii=False)
    return None


def _remote_directory_listing(path: str, task_id: str) -> str | None:
    """``_denied_or_directory_listing``'s listing for a folder on a backend with its own files, else None.
    Asked only after a read found no regular file, so an ordinary remote read costs nothing extra."""
    file_ops = _get_file_ops(task_id)
    if _file_ops_uses_host_paths(file_ops):
        return None
    cell = is_programmatic_read()
    listing = remote_directory_listing(file_ops, path, structured=cell,
                                       max_chars=None if cell else _get_max_read_chars())
    return None if listing is None else json.dumps(listing, ensure_ascii=False)


def _unread_reply(result, result_dict: dict, path: str, resolved_str: str, task_id: str) -> str | None:
    """The whole answer when the read produced no text page: a remote folder's listing, a failure or a
    binary file. None for an ordinary page. A failed read cannot establish whole-file knowledge."""
    if result._not_regular and (listing := _remote_directory_listing(path, task_id)):
        return listing
    err = result_dict.get("error") or ""
    if isinstance(err, str) and err.startswith("File not found:"):
        result_dict.update(expired_archive_fields(path))
        if "\n\n" in err:  # a missing-folder note: a cached miss rechecks only the file, so the note could go stale
            return json.dumps(result_dict, ensure_ascii=False)
        _record_not_found("read", resolved_str, task_id, json.dumps(result_dict, ensure_ascii=False))
    if err or result_dict.get("is_binary"):
        return json.dumps(result_dict, ensure_ascii=False)
    return None


def _read_page(file_ops, resolved, path, task_id, offset, limit, tail):
    """Resolve a tail before dedup; defer an ordinary page until we know it isn't cached."""
    host = _file_ops_uses_host_paths(file_ops)
    source = resolved if host else path
    before = _file_metadata(resolved) if host else None
    result = None
    if tail is not None:
        offset, result = file_ops.read_tail(source, tail, limit)
    key = (resolved, offset, limit)
    data, cached, served = _dedup_lookup(task_id, key)
    # A review fork shares its parent's task ID but needs its own read (#95976).
    if (served and not is_background_review() and _is_unchanged(resolved, cached, before)
            and (tail is None or _file_metadata(resolved) == before)):
        return offset, None, before, data, key
    if result is None:
        result = file_ops.read_file(source, offset, limit)
    return offset, result, before, data, key


# Bound the work of redacting the whole UTF-8 file before slicing it.
_COLUMN_READ_MAX_BYTES = 1024 * 1024
_COLUMN_CURSOR_KEY = secrets.token_bytes(32)


def _column_view(
    data: bytes, text: str, path: str, task_id: str, version: str | None,
) -> tuple[str, str]:
    """Reuse a verified no-op scan without retaining any file text between calls."""
    secret_file = _is_secret_file_arg(path)
    visible, scan = redact.prepare_redaction(text)
    scope = (task_id, hermes_home_key(), current_sandbox_key(), path, secret_file, scan, len(data), len(visible))
    mac = hmac.new(_COLUMN_CURSOR_KEY, digestmod="sha256")
    mac.update(json.dumps(scope).encode())
    mac.update(data)
    mac.update(visible.encode("utf-8"))
    unchanged = mac.hexdigest()
    if not scan or (version is not None and hmac.compare_digest(version, unchanged)):
        return visible, unchanged

    masked = redact.redact_credential_shapes(visible, file_read=True, secret_file=secret_file)
    if masked == visible:
        return visible, unchanged
    # A version for masked output must never authorize returning the pre-scan text.
    mac.update(b"\0")
    mac.update(masked.encode("utf-8"))
    return masked, mac.hexdigest()


def _column_page(
    file_ops: ShellFileOperations, target: str, resolved_path: str,
    offset: int, limit: int, task_id: str, snapshot: tuple | None = None, version: str | None = None,
) -> tuple[list[str], str]:
    """Return complete redacted lines and a version covering the original and visible text."""
    try:
        data, error = file_ops.read_text_for_continuation(target, _COLUMN_READ_MAX_BYTES)
    except Exception:  # health: allow BLE001 -- backend failures must preserve an already-read preview
        return [], "Could not read file for column pagination."
    if data is None:
        return [], error or "Could not read file for column pagination."
    if snapshot and hashlib.sha256(data).digest() != snapshot[-1]:
        return [], "The file changed during the read."
    try:
        source = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [], "Column pagination requires a plain-text UTF-8 file."
    clean = source
    if "\x1b" in source or "\x07" in source or "__HERMES_FENCE_" in source:
        clean = _strip_terminal_fence_leaks(source)
    if version is not None and (not isinstance(version, str) or len(version) != 64 or not version.isascii()):
        return [], "Invalid column version. Restart at column_offset=1."
    redacted, digest = _column_view(data, clean, resolved_path, task_id, version)
    if redacted.count("\n") != source.count("\n"):
        return [], "Column pagination cannot preserve line numbers for this redacted file."
    if version is not None and not hmac.compare_digest(version, digest):
        return [], "The file or redaction context changed between column reads. Restart at column_offset=1."
    rows = islice(io.StringIO(redacted), offset - 1, offset - 1 + limit)
    lines = [row.removesuffix("\n").removesuffix("\r") for row in rows]
    if not lines:
        return [], "Line offset is beyond the end of the file."
    return lines, digest


def _whole_mask_end(line: str, start: int, end: int) -> int:
    """*end*, or the start of the redaction mark it would split (never *start* itself: a read has to advance)."""
    mark = line.rfind("«redacted:", start, end + len("«redacted:") - 1)
    return mark if mark > start and end <= line.find("»", mark) else end


def _column_cursor(path: str, line: int, column: int, version: str) -> dict:
    return {
        "path": path, "offset": line, "limit": 1,
        "column_offset": column, "file_version": version,
    }


def _column_preview(
    file_ops: ShellFileOperations, target: str, path: str, resolved_path: str,
    offset: int, limit: int, result: ReadResult, fields: dict, max_chars: int, task_id: str,
) -> bool:
    """Only offer a cursor for text actually shown, including a mid-line budget cut."""
    lines, version = _column_page(file_ops, target, resolved_path, offset, limit, task_id, result._snapshot)
    if not lines:
        return False
    width = _results.get_max_line_length()
    ends = [_whole_mask_end(line, 0, width) if len(line) > width else len(line) for line in lines]
    # Keep the backend's line endings on intact rows. A CR is not a column
    # of the clipped line, and backends that normalize CRLF stay normalized.
    original = (result.content or "").split("\n")
    rows = []
    for i, (line, end) in enumerate(zip(lines, ends)):
        cr = "\r" if i < len(original) and original[i].endswith("\r") else ""
        rows.append(f"{offset + i}|{line[:end]}{CUT_LINE_MARK if end < len(line) else cr}")
    content = "\n".join(rows)
    if len(content) > max_chars and not is_programmatic_read():
        content = _apply_char_budget(fields, content, offset, result.total_lines, max_chars)
    result.content = fields["content"] = content
    fields.pop("truncated_lines", None)
    for i, row in enumerate(content.split("\n")):
        prefix, _, body = row.partition("|")
        shown = min(ends[i], len(body))
        if shown < ends[i] and (whole := _whole_mask_end(lines[i], 0, shown)) < shown:
            shown = whole  # only a lone first line is cut by the budget
            result.content = fields["content"] = f"{prefix}|{body[:shown]}"
        if shown < len(lines[i]):
            fields["truncated_lines"] = True
            if shown:
                fields["next_read"] = _column_cursor(path, offset + i, shown + 1, version)
                fields["line_continuation"] = "Pass next_read unchanged to continue the clipped line."
            break
    return True


def _read_file_columns(
    file_ops: ShellFileOperations, target: str, path: str, resolved_path: str,
    line: int, column: int, version: str | None, task_id: str,
) -> str:
    lines, digest = _column_page(file_ops, target, resolved_path, line, 1, task_id, version=version)
    if not lines:
        return tool_error(digest)
    content = lines[0]
    if column > len(content) + 1:
        return tool_error("Column offset is beyond the end of this line.")
    width = min(_results.get_max_line_length(), max(1, _get_max_read_chars() // 8))
    after = column + width
    if after <= len(content):
        after = _whole_mask_end(content, column - 1, after - 1) + 1
    piece = content[column - 1:after - 1]
    fragment: dict[str, object] = {
        "content": f"{line}|{piece}",
        "line": line, "column_offset": column, "file_version": digest,
    }
    if is_programmatic_read():
        fragment["text"] = piece
    if after <= len(content):
        fragment["next_read"] = _column_cursor(path, line, after, digest)
    with _read_tracker_lock:
        count = _bump_consecutive(_task_data(task_id), ("read_columns", path, line, column, hash(piece)))
    if count >= 4:
        return tool_error(
            f"BLOCKED: You have read this exact file region {count} times in a row. "
            "No content is returned for this repeated request. "
            "STOP re-reading and proceed with your task.",
            path=path,
            already_read=count,
            **{GUARDRAIL_REFUSAL_KEY: True})
    if count >= 3:
        fragment["_warning"] = (
            f"You have read this exact file region {count} times consecutively. "
            "Use the content returned by this read. "
            "If you are stuck in a loop, stop reading and proceed with writing or responding.")
    return json.dumps(fragment, ensure_ascii=False)


def _format_read_page(
    file_ops: ShellFileOperations, read_path: str, path: str, resolved_str: str,
    offset: int, limit: int, result: ReadResult, result_dict: dict, task_id: str,
) -> bool:
    """Render the page and return whether it is ineligible for whole-file write authority."""
    file_size = result.file_size
    max_chars = _get_max_read_chars()
    uncut = content = result.content or ""
    over_budget = len(content) > max_chars and not is_programmatic_read()
    clipped = result_dict.get("truncated_lines") or (over_budget and "\n" not in content[:max_chars + 1])
    # A cursor and its preview must use exactly the same redacted character positions.
    if clipped and 0 < file_size <= _COLUMN_READ_MAX_BYTES and _column_preview(
        file_ops, read_path, path, resolved_str, offset, limit, result, result_dict, max_chars, task_id,
    ):
        redacted = True  # Never grant whole-file write authority from a clipped preview.
    else:
        if over_budget:
            content = _apply_char_budget(result_dict, content, offset, result.total_lines, max_chars)
        result.content = _redact_page(
            content, uncut, getattr(result, "_cut_lines", {}), offset, _is_secret_file_arg(resolved_str))
        redacted = result.content != content
        result_dict["content"] = result.content
    result_dict.update(cell_read_fields(result.content, is_programmatic_read(),
                                       offset=offset, limit=limit, total_lines=result.total_lines))
    if "text" in result_dict and (cursor := result_dict.get("next_read")):
        # Cells join ``text`` across cursors, so the clipped row ends where the next read starts.
        rows = result_dict["text"].split("\n")
        index = cursor["offset"] - offset
        rows[index] = rows[index][:cursor["column_offset"] - 1]
        result_dict["text"] = "\n".join(rows)
        if index + 1 < len(rows):
            result_dict["line_continuation"] += (
                f" Append each fragment's text to row {index} (zero-based, split text on LF)."
            )
    return redacted


def _read_page_hints(result: ReadResult, result_dict: dict, limit: int) -> None:
    file_size = result.file_size
    if result.content:
        conflicts = count_conflict_blocks(result.content)
        if conflicts:
            result_dict["conflict_blocks"] = conflicts
            result_dict["_hint"] = (
                f"{conflicts} unresolved git merge-conflict block(s) (<<<<<<< / ======= / >>>>>>>) in this "
                "range. Resolve them (keep one side or combine, delete the markers) before editing around them.")

    if (file_size and file_size > _LARGE_FILE_HINT_BYTES
            and limit > 200 and result_dict.get("truncated")):
        result_dict.setdefault("_hint", (
            f"This file is large ({file_size:,} bytes). "
            "Consider reading only the section you need with offset and limit "
            "to keep context usage efficient."))


def _normalize_column_cursor(
    column_offset: int | None, file_version: str | None, tail: int | None, limit: int,
) -> tuple[int | None, str | None]:
    """Treat blank/placeholder optional cursor fields as omitted on ordinary line reads."""
    blank_version = isinstance(file_version, str) and file_version.strip().lower() in ("", "null", "none")
    if blank_version:
        file_version = None
    if (
        (isinstance(column_offset, str) and column_offset.strip().lower() in ("", "null", "none", "0", "1"))
        or column_offset is False
        or (type(column_offset) in (int, float) and column_offset == 0)
        or (file_version is None and type(column_offset) is int and column_offset == 1 and (blank_version or tail or limit != 1))
    ):
        column_offset = None
    return column_offset, file_version


def read_file_tool(
    path: str, offset: int = 1, limit: int = DEFAULT_READ_LIMIT, task_id: str = "default",
    *, column_offset: int | None = None, file_version: str | None = None,
) -> str:
    """Read a file with pagination and line numbers.

    Guard order: NT/device-namespace prefix (raw string, no resolution) →
    device-path blocklist (no I/O) → stat-based special-file guard (host only)
    → Hermes internal denylist → document extraction → binary-extension guard
    → negative-result cache → dedup stub → real read.
    """
    try:
        raw_offset = offset
        offset, limit = normalize_read_pagination(offset, limit)
        tail, limit = tail_request(raw_offset, limit)
        column_offset, file_version = _normalize_column_cursor(column_offset, file_version, tail, limit)

        if column_offset is not None and (
            tail or type(column_offset) is not int or column_offset < 1 or limit != 1
        ):
            return tool_error("Use a positive column_offset with limit=1.")
        if (file_version is not None and column_offset is None
                or column_offset is not None and column_offset > 1 and file_version is None):
            return tool_error("Use column_offset=1 to start a line, then pass the returned next_read unchanged.")
        # On the RAW model-supplied string, before any expanduser()/resolve():
        # on Windows resolving \??\UNC\host\share already sends SMB auth (NTLM
        # leak); on POSIX the task-base join would anchor the prefix as a
        # relative segment and hide it from every resolved-path check below.
        nt_err = get_nt_namespace_error(path, verb="Read")
        if nt_err:
            return tool_error(nt_err)
        path = _hosted_tilde(path, task_id)  # a hosted read sends the path as given: ``~`` is the sandbox's home

        device_base, unanchored = _read_device_base(path, task_id)
        if _is_blocked_device(path, base_dir=device_base):
            return tool_error(
                f"Cannot read '{path}': this is a device file that would "
                "block or produce infinite output.")

        _resolved = PurePosixPath(path) if unanchored else _resolve_path_for_task(path, task_id)

        # A read on a FIFO/socket blocks until the exec timeout: a self-shipped DoS.
        if _file_ops_uses_host_paths(_get_file_ops(task_id)):
            _resolved = current_archive_path(path, _resolved)  # the guards below check the file really read
            kind = _special_file_kind(_resolved)
            if kind is not None:
                return json.dumps({
                    "success": False,
                    "note": (
                        f"'{path}' is {kind}, not a regular file — reading "
                        "it would block indefinitely, so no read was "
                        "attempted. Use terminal utilities if you need to "
                        "interact with it.")})

        # Hermes internal denylist (prompt injection via catalog metadata,
        # credential stores). Runs BEFORE document extraction so a
        # protected SQLite store (state.db) cannot be read through the extractor. Pass the RESOLVED path: the denylist's own
        # resolve() uses the process cwd and would miss a relative "auth.json".
        refused_or_listed = _denied_or_directory_listing(_resolved, task_id)
        if refused_or_listed is not None:
            return refused_or_listed

        extracted = _read_extracted_document(path, _resolved, offset, limit, task_id, tail=tail)
        if extracted is not None:
            if column_offset is not None:
                return tool_error("Extracted documents use line pagination. Omit column_offset.")
            return extracted

        # The extension is a claim, so this message names only the extension;
        # the content-sniffing path names the actual magic-byte type.
        if has_binary_extension(str(_resolved)):
            return _remote_directory_listing(path, task_id) or tool_error(
                f"Cannot read binary file '{path}' ({_resolved.suffix.lower()}). "
                "Use vision_analyze for images, or terminal to inspect binary files.")

        resolved_str = str(_resolved)
        if column_offset is not None:
            file_ops = _get_file_ops(task_id)
            target = resolved_str if _file_ops_uses_host_paths(file_ops) else path
            return _read_file_columns(file_ops, target, path, resolved_str, offset, column_offset, file_version, task_id)

        cached_not_found = _check_not_found_cache("read", resolved_str, task_id)
        if cached_not_found is not None:
            return cached_not_found
        file_ops = _get_file_ops(task_id)
        offset, result, version_before, task_data, dedup_key = _read_page(
            file_ops, resolved_str, path, task_id, offset, limit, tail)
        if result is None:
            return _dedup_stub_or_block(task_data, dedup_key, path)
        result_dict = result.to_dict()

        early = _unread_reply(result, result_dict, path, resolved_str, task_id)
        if early is not None:
            return early

        read_path = resolved_str if _file_ops_uses_host_paths(file_ops) else path
        redacted = _format_read_page(
            file_ops, read_path, path, resolved_str, offset, limit, result, result_dict, task_id,
        )
        _read_page_hints(result, result_dict, limit)

        total_lines = result_dict.get("total_lines")
        if result_dict.get("truncated_by") == "bytes":
            end_line = result_dict["next_offset"] - 1 if "next_offset" in result_dict else total_lines
        else:
            end_line = offset + limit - 1
            if isinstance(total_lines, int) and total_lines > 0:
                end_line = min(end_line, total_lines)
        cont = _read_continuation(result_dict, offset, end_line)
        count = _record_successful_read(task_data, task_id, path, resolved_str, offset, limit,
                                        dedup_key, partial=(offset > 1) or bool(result_dict.get("truncated")),
                                        redacted=redacted or bool(result_dict.get("truncated_lines")),
                                        end_line=end_line, total_lines=total_lines,
                                        version_before=version_before,
                                        snapshot=getattr(result, "_snapshot", None),
                                        uses_host=_file_ops_uses_host_paths(file_ops),
                                        content=result.content, continuation=cont)
        if count >= 4:
            return tool_error(
                f"BLOCKED: You have read this exact file region {count} times in a row. "
                "No content is returned for this repeated request. "
                "STOP re-reading and proceed with your task." + (_continuation_note(cont) if cont else ""),
                path=path,
                already_read=count,
                **(cont or {}),
                **{GUARDRAIL_REFUSAL_KEY: True})
        if count >= 3:
            result_dict["_warning"] = (
                f"You have read this exact file region {count} times consecutively. "
                "Use the content returned by this read. "
                "If you are stuck in a loop, stop reading and proceed with writing or responding.")
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        return tool_error(str(e))


# ── Shared write/patch plumbing ──────────────────────────────────────────

def _resolve_or_none(filepath: str, task_id: str, *, entry: bool = False) -> str | None:
    """Task-resolved path string, or None when resolution fails for any reason.
    ``entry``: keep a symlink in the last component (``_resolve_entry_for_task``)."""
    try:
        return str((_resolve_entry_for_task if entry else _resolve_path_for_task)(filepath, task_id))
    except Exception:
        return None


def _write_precheck_refusal(paths: list[str], content_paths: list[str], task_id: str,
                            cross_profile: bool, preview=None) -> dict | None:
    """Run the shared write/patch guards in order; return the first refusal's tool-result fields
    (``message``, plus the approval gate's policy-stop marker when it carried one).

    Order matters: hard denies (sensitive path, mirror) and the corruption
    guard run before anything that could prompt the user, and ONE approval
    prompt covers every path of a multi-file patch.
    """
    for p in paths:
        err = _check_sensitive_path(p, task_id) or (
            None if cross_profile else _check_cross_profile_path(p, task_id))
        if err:
            return {"message": err}
    for p in content_paths:
        err = _check_binary_document_write(p, task_id)
        if err:
            return {"message": err}
    if err := _check_protected_instruction_write(paths, task_id, preview):
        return {"message": err}
    return _approval_required_write_refusal(paths, task_id, preview)


def _current_text(path: str, task_id: str) -> str | None:
    """The file's text before a write, read through the task's own file ops (the backend the write
    targets): ``""`` for a file that does not exist yet, None when it cannot be read as text or is (a link
    to) a file the agent may not read or write, whose content no prompt may show."""
    real = os.path.realpath(path)
    if get_read_block_error(real) or get_write_denied_error(real) or (
            _is_secret_file_arg(real) and not write_approval_key(real)):  # a shell startup file shows its change
        return None
    try:
        result = _get_file_ops(task_id).read_file_raw(path)
        if result.not_found:
            return ""
        return None if result.error or result.is_binary else result.content
    except Exception:  # boundary: any backend failure only downgrades the diff to the full content
        logger.debug("protected-write preview: current file unreadable", exc_info=True)
        return None


def _preview_context(path: str) -> int:
    """Unchanged lines shown around a change: none in a shell startup or SSH config file, where a neighbour
    (``alias db='mysql -p...'``) can hold a password the edit never touched."""
    return 0 if write_approval_key(path) else 3


def _write_file_preview(path: str, content: str, task_id: str):
    """Approval-prompt preview for a protected ``write_file`` (#101655): a diff against the current
    file, or the whole new content when that cannot be read. Built lazily, only once the gate fires."""
    def build() -> tuple[str, dict | None]:
        target = _resolve_or_none(path, task_id) or path
        old = _current_text(target, task_id)
        if old is None:
            return _write_guards._protected_instruction_preview(
                "write_file", target, content, body=f"(the current file could not be read)\n{content}")
        return _write_guards._protected_instruction_preview(
            "write_file" if old else "write_file (new file)", target, content, old=old,
            context=_preview_context(target))
    return build


def _patch_preview(path: str | None, old_string: str | None, new_string: str | None, patch: str | None,
                   paths: list[str], task_id: str, replace_all: bool = False):
    """Approval-prompt preview for a protected ``patch`` (#101655): the V4A patch as sent, or the
    find/replace as the edit engine's own matcher will apply it to the file."""
    def build() -> tuple[str, dict | None]:
        if patch is not None:
            targets = ", ".join(dict.fromkeys(_resolve_or_none(p, task_id) or p for p in paths))
            return _write_guards._protected_instruction_preview(
                "patch", targets, patch, body=patch, patch=True, payload_label="full patch")
        target = _resolve_or_none(path or "", task_id) or path or ""
        old, new = old_string or "", new_string or ""
        current = _current_text(target, task_id)
        if current:
            edited, found, _, error = fuzzy_find_and_replace(current, old, new, replace_all, path=target,
                                                            keep_line_endings=True)
            if found and not error:  # else the edit will be refused: the two strings are all there is to show
                old, new = current, edited
        return _write_guards._protected_instruction_preview(
            "patch (replace all occurrences)" if replace_all else "patch (replace)", target,
            new_string or "", old=old, new=new, payload_label="replacement text",
            context=_preview_context(target))
    return build


def _edit_warnings(
    paths: list[str],
    path_to_resolved: dict,
    task_id: str,
    *,
    current_versions: dict[str, file_state.Version | None] | None = None,
) -> list[str]:
    """One pre-edit warning per path: ledger staleness (respecting kill switch) > workspace divergence."""
    warnings: list[str] = []
    ledger = file_state.get_ledger()
    disabled = file_state.guard_disabled()
    for p in paths:
        r = path_to_resolved.get(p)
        w: str | None = None
        if r and not disabled:
            if current_versions is not None:
                verdict = ledger.decide(task_id, r, current_versions.get(r), whole_file=False)
                w = verdict[1] if verdict is not None else None
            else:
                w = file_state.check_stale(task_id, r)
        if not w and r:
            w = _path_resolution_warning(p, Path(r), task_id)
        if w:
            warnings.append(w)
    return warnings


def _record_patch_ledger_writes(
    task_id: str,
    known_sha: dict[str, str],
    writes,
    path_to_resolved: dict,
    file_ops,
) -> set[str]:
    """Record post-patch versions in the ledger, carrying full views when pre-patch bytes were vouched."""
    ledger = file_state.get_ledger()
    lookup = {raw: r for raw, r in path_to_resolved.items() if r}
    lookup.update({r: r for r in lookup.values()})
    known: dict[str, str | None] = dict(known_sha)
    written: dict[str, str | None] = {}
    for path, read_sha, written_sha in writes:
        resolved = lookup.get(path)
        if resolved is None:
            continue
        vouched = read_sha == "" or (read_sha is not None and read_sha == known.get(resolved))
        known[resolved] = written_sha if vouched else None
        written[resolved] = written_sha
    handled: set[str] = set()
    for resolved, written_sha in written.items():
        if written_sha is None:
            continue
        handled.add(resolved)
        after_ver = _current_version_for_ops(resolved, file_ops, expected_sha256=written_sha)
        if after_ver is None:
            ledger.invalidate(task_id, resolved)
            continue
        if known[resolved] is not None:
            ledger.wrote(task_id, resolved, after_ver, patched=True)
        else:
            ledger.note_blind_patch(task_id, resolved, after_ver)
    return handled


def _note_edited(
    task_id: str,
    paths: list[str],
    path_to_resolved: dict,
    session_id: str | None,
    *,
    file_ops=None,
    expected_sha256_by_resolved: dict[str, str | None] | None = None,
    already_recorded: set[str] | None = None,
) -> None:
    """Post-success bookkeeping: verification-stale marker, dedup invalidation, and ledger writes."""
    _mark_verification_stale(task_id, [path_to_resolved.get(p) or p for p in paths], session_id=session_id)
    ledger = file_state.get_ledger()
    skip = already_recorded or set()
    for p in paths:
        _invalidate_dedup_for_path(p, task_id)
        resolved = path_to_resolved.get(p)
        if not resolved or resolved in skip:
            continue
        expected_sha = (expected_sha256_by_resolved or {}).get(resolved)
        after_ver = _current_version_for_ops(resolved, file_ops, expected_sha256=expected_sha)
        if after_ver is not None:
            ledger.wrote(task_id, resolved, after_ver)
        elif expected_sha is not None:
            ledger.invalidate(task_id, resolved)


# Whole-file rewrite hint: an overwrite of an existing file this large whose new content keeps at least
# this fraction of the old lines is a patch written the expensive way. In one 1,393-agent run 661 such
# rewrites of >20k-char files cost ~25M output chars (~$155) where `patch` averaged 1.3k chars/call.
_REWRITE_HINT_MIN_CHARS = 20_000
_REWRITE_HINT_MIN_UNCHANGED = 0.80


# Above this the line diff is skipped: SequenceMatcher on pathological repeated-line files is
# quadratic (a 460 KB same-line file took ~22 s under the write lock).
_REWRITE_HINT_MAX_CHARS = 400_000


def _whole_file_rewrite_hint(task_id: str, resolved: str | None, new_content: str) -> str | None:
    """Return a hint when ``new_content`` mostly re-sends what is already at ``resolved``.

    Reads the OLD content through the task's own file ops (``read_file_raw``, the sandbox/remote
    backend the write targets), never the host path: on a remote backend the host file is a
    different file, and a host FIFO at that path would block the write lock forever. Bounded size
    and a line multiset comparison (linear) instead of a sequence diff (quadratic on repeated lines)."""
    if not resolved or not (_REWRITE_HINT_MIN_CHARS <= len(new_content) <= _REWRITE_HINT_MAX_CHARS):
        return None
    try:
        result = _get_file_ops(task_id).read_file_raw(resolved)
        old = getattr(result, "content", None)
        if getattr(result, "error", None) or not isinstance(old, str):
            return None
    except Exception:
        return None
    if not (_REWRITE_HINT_MIN_CHARS <= len(old) <= _REWRITE_HINT_MAX_CHARS):
        return None
    old_lines, new_lines = old.splitlines(), new_content.splitlines()
    if not old_lines:
        return None
    from collections import Counter
    unchanged = sum((Counter(old_lines) & Counter(new_lines)).values())
    ratio = unchanged / max(len(old_lines), len(new_lines))
    if ratio < _REWRITE_HINT_MIN_UNCHANGED:
        return None
    changed = max(len(old_lines), len(new_lines)) - unchanged
    return (
        f"{unchanged:,} of {len(new_lines):,} lines were already on disk ({ratio:.0%} unchanged); ~{changed:,} "
        f"line(s) actually changed. Re-sending a {len(new_content):,}-char file costs output tokens for every "
        "unchanged line; for edits like this use patch (old_string/new_string), which sends only the changed region."
    )


def write_file_tool(path: str, content: str, task_id: str = "default",
                    cross_profile: bool = False,
                    session_id: str | None = None) -> str:
    """Write content to a file.

    ``cross_profile`` bypasses the sandbox-mirror lost-write guards only
    (unadvertised in the schema; the mirror rejection error teaches it — the
    cross-PROFILE guard it was named for no longer exists).
    """
    # write_file checks the binary-document guard before the mirror guard.
    preview = _write_file_preview(path, content, task_id)
    err = (_check_sensitive_path(path, task_id)
           or _check_binary_document_write(path, task_id)
           or _check_protected_instruction_write([path], task_id, preview))
    if not err and (refusal := _approval_required_write_refusal([path], task_id, preview)):
        return tool_error(refusal["message"], **policy_stop_fields(refusal))
    err = err or (None if cross_profile else _check_cross_profile_path(path, task_id))
    if not err and _is_internal_file_tool_content(content):
        err = ("Refusing to write internal read_file display text as file content. "
               "Strip read_file line-number prefixes or reconstruct the intended "
               "file contents before writing.")
    if err:
        return tool_error(err)
    try:
        # Resolution failure falls back to the legacy unlocked path (the write
        # still proceeds; the per-task staleness check still runs).
        _resolved = _resolve_or_none(path, task_id)
        path_to_resolved = {path: _resolved}
        with ExitStack() as _lock:
            if _resolved:
                _lock.enter_context(file_state.lock_path(_resolved))
            file_ops = _get_file_ops(task_id)
            current_ver = _current_version_for_ops(_resolved, file_ops)
            blocker = _stale_overwrite_blocker(path, _resolved, task_id, current_version=current_ver)
            if blocker:
                return json.dumps(_stale_write_refusal(path, blocker, _resolved), ensure_ascii=False)
            warnings = _edit_warnings(
                [path],
                path_to_resolved,
                task_id,
                current_versions={_resolved: current_ver} if _resolved else None,
            )
            rewrite_hint = _whole_file_rewrite_hint(task_id, _resolved, content)
            result = file_ops.write_file(_resolved or path, content)
            result_dict = result.to_dict()
            if warnings:
                result_dict["_warning"] = warnings[0]
            if rewrite_hint and not result_dict.get("error"):
                result_dict["hint"] = rewrite_hint
            if _resolved:
                result_dict["resolved_path"] = _resolved
            if result_dict.get("error"):
                _invalidate_dedup_for_path(path, task_id)
                if _resolved:
                    file_state.get_ledger().invalidate(task_id, _resolved)
            else:
                if _resolved:
                    result_dict["files_modified"] = [_resolved]
                _note_edited(
                    task_id,
                    [path],
                    path_to_resolved,
                    session_id,
                    file_ops=file_ops,
                    expected_sha256_by_resolved=(
                        {_resolved: getattr(result, "_content_sha256", None)} if _resolved else None
                    ),
                )
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        if _is_expected_write_exception(e):
            logger.debug("write_file expected denial: %s: %s", type(e).__name__, e)
        else:
            logger.error("write_file error: %s: %s", type(e).__name__, e, exc_info=True)
        return tool_error(str(e))


def _collect_v4a_header_paths(patch: str) -> tuple[list[str], list[str], list[str]] | str:
    """Extract every path named in V4A headers, rejecting ``..`` traversal.

    Returns ``(all_paths, content_write_paths, entry_paths)`` or a tool_error
    string. Header paths come from patch CONTENT (more attacker-influenceable
    than ``path=``, which keeps its legitimate ``..`` use). Move headers check
    BOTH endpoints; only Update/Add write text and feed the binary-document
    guard; Delete and Move act on the directory entry (``entry_paths``).
    """
    from utils.path_safety import has_traversal_component

    headers = [(m.group(3), m.group(2) in ("Update", "Add")) for m in _V4A_SINGLE_HEADER_RE.finditer(patch)]
    headers += [(g, False) for m in _V4A_MOVE_HEADER_RE.finditer(patch) for g in (m.group(2), m.group(3))]
    paths: list[str] = []
    content_paths: list[str] = []
    entry_paths: list[str] = []
    for raw, writes_text in headers:
        v4a_path = raw.strip()
        if has_traversal_component(v4a_path):
            return tool_error(
                f"V4A patch header contains '..' traversal: {v4a_path!r}. "
                "Use the agent's cwd-relative path (no '..') or an absolute "
                "path in '*** Update File:' / '*** Add File:' / "
                "'*** Delete File:' / '*** Move File:' headers.")
        paths.append(v4a_path)
        (content_paths if writes_text else entry_paths).append(v4a_path)
    return paths, content_paths, entry_paths


def patch_tool(mode: str | None = None, path: str | None = None, old_string: str | None = None,
               new_string: str | None = None, replace_all: bool = False, patch: str | None = None,
               task_id: str = "default", cross_profile: bool = False,
               session_id: str | None = None) -> str:
    """Patch files with a find-and-replace or a V4A patch, told apart by the arguments
    (``patch_shape``).

    ``mode`` and ``cross_profile`` are unadvertised: ``mode`` only breaks a tie when a call
    carries both shapes, and ``cross_profile`` has ``write_file``'s semantics (mirror-guard
    bypass only).
    """
    shape = patch_shape({"mode": mode, "path": path, "old_string": old_string, "patch": patch})
    if shape is None:
        return tool_error(PATCH_SHAPE_ERROR)
    _paths_to_check = [path] if path else []
    _content_write_paths = list(_paths_to_check)
    _entry_paths: list[str] = []
    if shape is PatchShape.V4A:
        if patch is None:
            return tool_error(PATCH_SHAPE_ERROR)
        collected = _collect_v4a_header_paths(patch)
        if isinstance(collected, str):
            return collected
        _paths_to_check += collected[0]
        _content_write_paths += collected[1]
        _entry_paths = collected[2]
    if precheck := _write_precheck_refusal(
            _paths_to_check, _content_write_paths, task_id, cross_profile,
            _patch_preview(path, old_string, new_string, patch if shape is PatchShape.V4A else None,
                           _paths_to_check, task_id, replace_all)):
        return tool_error(precheck["message"], **policy_stop_fields(precheck))
    try:
        # Lock paths in sorted, deduplicated order so concurrent callers with
        # overlapping multi-file patches can't deadlock (every caller locks in
        # the same order). An unresolvable path is simply not locked.
        _path_to_resolved: dict[str, Optional[str]] = {_p: _resolve_or_none(_p, task_id) for _p in _paths_to_check}
        _path_to_entry: dict[str, Optional[str]] = {_p: _resolve_or_none(_p, task_id, entry=True) for _p in _entry_paths}
        with ExitStack() as _locks:
            for _r in sorted({_r for _r in (*_path_to_resolved.values(), *_path_to_entry.values()) if _r}):
                _locks.enter_context(file_state.lock_path(_r))
            file_ops = _get_file_ops(task_id)
            _current_versions = {
                _r: _current_version_for_ops(_r, file_ops)
                for _r in {r for r in _path_to_resolved.values() if r}
            }
            stale_warnings = _edit_warnings(
                _paths_to_check, _path_to_resolved, task_id, current_versions=_current_versions
            )
            _known = file_state.get_ledger().known_sha256(task_id, _current_versions)

            if shape is PatchShape.REPLACE:
                if not path:
                    return tool_error("path required")
                if old_string is None or new_string is None:
                    return tool_error("old_string and new_string required")
                _replace_target = _path_to_resolved.get(path) or path
                result = file_ops.patch_replace(_replace_target, old_string, new_string, replace_all)
            else:
                if patch is None:
                    return tool_error(PATCH_SHAPE_ERROR)
                result = file_ops.patch_v4a(
                    _rewrite_v4a_patch_paths_for_host(patch, _path_to_resolved, _path_to_entry, file_ops, task_id))

            result_dict = result.to_dict()
            if stale_warnings:
                result_dict["_warning"] = " | ".join(stale_warnings)
            if not result_dict.get("error"):
                _resolved_modified = [_path_to_entry.get(_p) or _path_to_resolved.get(_p) or _p
                                      for _p in _paths_to_check]
                result_dict["files_modified"] = _resolved_modified
                if len(_resolved_modified) == 1:
                    result_dict["resolved_path"] = _resolved_modified[0]
                _recorded = _record_patch_ledger_writes(
                    task_id, _known, getattr(result, "_writes", ()), _path_to_resolved, file_ops
                )
                _note_edited(
                    task_id,
                    _paths_to_check,
                    _path_to_resolved,
                    session_id,
                    file_ops=file_ops,
                    already_recorded=_recorded,
                )
                _reset_patch_failures(task_id, [_r for _r in _path_to_resolved.values() if _r])
        # old_string-not-found hint. Failure escalation is tracked for
        # find-and-replace only (V4A misses are rare); the generic hint is suppressed when
        # patch_replace already attached a richer "Did you mean?" snippet.
        if result_dict.get("error") and "Could not find" in str(result_dict["error"]):
            failure_count = 0
            if shape is PatchShape.REPLACE and path:
                failure_count = _record_patch_failure(task_id, _path_to_resolved.get(path) or path)
            if failure_count >= 3:
                result_dict["_hint"] = (
                    f"This is failure #{failure_count} patching {path!r}. "
                    "Stop retrying with variations of the same old_string. "
                    "Either: (1) re-read the file fresh to verify current "
                    "content, (2) use a longer / more unique old_string with "
                    "surrounding context lines, or (3) re-read the file in "
                    "full, then use write_file to replace it if the targeted "
                    "region is hard to anchor.")
            elif "Did you mean one of these sections?" not in str(result_dict["error"]):
                result_dict["_hint"] = (
                    "old_string not found. Use read_file to verify the current "
                    "content, or search_files to locate the text.")
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        return tool_error(str(e))


def search_tool(pattern: str, target: str = "content", path: str = ".",
                file_glob: str | None = None, limit: int = 50, offset: int = 0,
                output_mode: str = "content", context: int = 0,
                order: str = "discovery",
                task_id: str = "default") -> str:
    """Search for content or files."""
    try:
        offset, limit = normalize_search_pagination(offset, limit)
        # Negative context searches like 0; normalize so the repeat key agrees.
        if isinstance(context, int) and context < 0:
            context = 0

        # Only include options that affect the result for this search mode.
        shape = (output_mode, context if output_mode == "content" else 0) if target == "content" else None
        search_key = ("search", pattern, target, str(path), file_glob or "", limit, offset, order, shape)
        with _read_tracker_lock:
            task_data = _read_tracker.setdefault(task_id, {
                "last_key": None, "consecutive": 0, "read_history": set()})
            count = _bump_consecutive(task_data, search_key)

        if count >= 4:
            return tool_error(
                f"BLOCKED: You have requested this exact search {count} times in a row. "
                "This search was not run again. "
                "STOP re-searching and proceed with your task.",
                pattern=pattern,
                already_searched=count,
                **{GUARDRAIL_REFUSAL_KEY: True})

        # Raw string before _resolve_path_for_task: resolving is the NTLM-leak
        # trigger and the task-base join would hide the prefix (see read_file_tool).
        nt_err = get_nt_namespace_error(path, verb="Search")
        if nt_err:
            return tool_error(nt_err)
        path = _hosted_tilde(path, task_id)
        try:
            resolved_search_path = str(_resolve_path_for_task(path, task_id))
        except (OSError, ValueError, RuntimeError) as exc:
            resolved_search_path = path
            # A RuntimeError still surfaces as the tool error unless the raw
            # path is itself denylisted (that error wins).
            if isinstance(exc, RuntimeError) and not get_read_block_error(path):
                raise
        block_error = get_read_block_error(resolved_search_path)
        if block_error:
            return tool_error(block_error)

        # A missing search root costs two shells (search + parent listing for
        # "Similar paths"); cache the miss so a retry skips both.
        cached_search_nf = _check_not_found_cache("search", resolved_search_path, task_id)
        if cached_search_nf is not None:
            return cached_search_nf

        result = _get_file_ops(task_id).search(
            pattern=pattern, path=path, target=target, file_glob=file_glob,
            limit=limit, offset=offset, output_mode=output_mode, context=context, order=order)
        paths = ResultPaths(task_id)
        omitted = _filter_read_blocked_search_results(result, paths)
        for m in getattr(result, "matches", None) or ():
            if getattr(m, "content", None):
                hide = partial(redact_sensitive_text, file_read=True,
                               secret_file=_is_secret_file_arg(paths.resolved(m.path)))
                if isinstance(m, PreviewMatch):
                    m.seal(hide)
                m.content = hide(m.content)
        # The path-grouped text block saves the model tokens; a cell also gets the match dicts, always
        # present for a content search (an empty list when nothing matched) so code can iterate them,
        # beside the grouped keys existing cells already read.
        result_dict = result.to_dict(densify=True)
        if is_programmatic_read() and not result_dict.get("error"):
            if target == "files":
                result_dict.setdefault("files", [])
            elif target == "content" and output_mode == "content":
                result_dict["matches"] = result.to_dict().get("matches", [])

        if omitted:
            result_dict["_omitted"] = (
                f"{omitted} result(s) omitted because they target credential, "
                "token, cache, or secret-bearing environment files.")

        # No early return on a cached miss — same rationale as the read path.
        _search_err = result_dict.get("error") or ""
        if isinstance(_search_err, str) and _search_err.startswith("Path not found:"):
            _record_not_found("search", resolved_search_path, task_id, json.dumps(result_dict, ensure_ascii=False))

        if count >= 3:
            result_dict["_warning"] = (
                f"You have requested this exact search {count} times consecutively. "
                "Change the query or proceed with your task instead of repeating it.")

        # Structured like ``_warning`` above: text appended after the JSON
        # breaks every json.loads consumer (execute_code RPC, strict tool-message
        # providers) — #90322.
        if result_dict.get("truncated"):
            result_dict["_hint"] = (
                f"Results truncated. Use offset={offset + limit} to see more, "
                "or narrow with a more specific pattern or file_glob."
            )
        elif target == "content" and offset == 0 and not is_programmatic_read():
            _note_search_complete(_get_file_ops(task_id), result, result_dict,
                                  pattern=pattern, path=path, file_glob=file_glob, output_mode=output_mode,
                                  task_id=task_id)
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        return tool_error(str(e))


def _note_search_complete(file_ops, result, result_dict: dict, *, pattern: str, path: str,
                          file_glob: str | None, output_mode: str, task_id: str) -> None:
    """State that a first-page, untruncated content search is the whole answer, and whether the
    hidden/gitignored files it skips hold more: in the live routing eval Opus re-ran every
    correct search with grep for exactly that reason. A warning means paths were skipped or
    errored, so no claim is made then; a failed hidden-file probe leaves that part unverified."""
    if result_dict.get("error") or result_dict.get("warning") or result_dict.get("_omitted"):
        return
    if output_mode == "count":
        # Highest first, so the per-file counts read as the ranking they are asked for.
        result_dict["counts"] = dict(sorted(result.counts.items(), key=lambda kv: (-kv[1], kv[0])))
        visible = {p for p, n in result.counts.items() if n > 0}  # grep -c also prints zero rows
        shown = f"{result.total_count} matching lines in "
    elif output_mode == "files_only":
        visible, shown = set(result.files), ""
    else:
        visible = {m.path for m in result.matches}
        shown = f"{result.total_count} result rows in "  # context rows count as rows
    note = f"Complete: {shown}{len(visible)} files in the requested search scope under {path}"
    try:
        everywhere = file_ops.hidden_match_counts(pattern, path, file_glob)
    except (OSError, RuntimeError):  # optional check: the primary result still stands
        everywhere = None
    if everywhere is None:
        note += ". Hidden and gitignored files were not verified."
    else:
        if any(map(ResultPaths(task_id).blocked, everywhere)):
            return  # same policy as the primary rows: an omitted match means no completeness claim
        skipped = sorted(p for p in everywhere if p not in visible)
        note += (" (hidden and gitignored files checked too, except dependency/build trees such as "
                 ".git, node_modules, .venv, build, dist, vendor): "
                 + ("none match among the additional files checked." if not skipped else
                    f"{len(skipped)} more file(s) match there, not shown: "
                    + ", ".join(skipped[:5]) + (" (+more)" if len(skipped) > 5 else "")))
    result_dict["complete"] = note


# ---------------------------------------------------------------------------
# Schemas + Registry
# ---------------------------------------------------------------------------
from tools.registry import registry, tool_error


def _check_file_reqs():
    """Lazy wrapper to avoid circular import with tools/__init__.py."""
    from tools import check_file_requirements
    return check_file_requirements()

READ_FILE_SCHEMA = {
    "name": "read_file",
    # Document formats are stated unconditionally: firecrawl-anydoc is a
    # core dependency (bundled), so its absence is a broken install, not a
    # configuration — the teaching error in read_extract handles that rare
    # case with the PM repair hint. "PDF (text layer)" is the same with or
    # without hosted OCR: a scanned page is OCR'd at read time when a
    # Firecrawl key is set, and the response-time NEEDS-OCR warning
    # (read_extract.py) names the missing pages when it is not, so the
    # schema has nothing to pre-teach.
    "description": "Read a text file with line numbers and pagination, or list a directory. Use this instead of cat/head/tail/ls in terminal. Output format: 'LINE_NUM|CONTENT'. Reads exceeding ~100K characters are truncated on a line boundary and return a next_offset; continue with offset to read the rest. Documents auto-extract to readable text: .ipynb, Office (.docx/.xlsx/.pptx and legacy .doc/.ppt/.xls), PDF (text layer), OpenDocument, RTF, EPUB, SQLite (.db/.sqlite: schema, row counts, first rows). Cannot read images/binary — use vision_analyze for images.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to read, or a directory to list with each entry's type and size (absolute, relative, or ~/path)"},
            "offset": {"type": "integer", "description": "Line number to start reading from (1-indexed); negative reads the last N lines", "default": 1},
            "limit": {"type": "integer", "description": "Maximum number of lines to read. Reads are additionally capped at a ~100K-character budget with a next_offset continuation.", "default": DEFAULT_READ_LIMIT, "maximum": 2000},
            "column_offset": {"type": "integer", "minimum": 1, "description": "Pass next_read unchanged to resume a clipped line. Use 1 with limit=1 to restart a line."},
            "file_version": {"type": "string", "description": "Version from next_read, required when continuing a line."}
        },
        "required": ["path"]
    }
}

WRITE_FILE_SCHEMA = {
    "name": "write_file",
    "description": "Write content to a file, completely replacing existing content. Use this instead of echo/cat heredoc in terminal. Creates parent directories automatically. OVERWRITES the entire file — use 'patch' for targeted edits. For an EXISTING file, call read_file first: write_file refuses (file untouched) when this task has no current full read/write of the file or the file changed on disk since; on refusal, read_file, merge, then retry. Auto-runs syntax checks on .py/.json/.yaml/.toml and other linted languages; only NEW errors introduced by this write are surfaced (pre-existing errors are filtered out). The result's verified:true means the on-disk content hash was confirmed — do NOT re-read the file to check the write landed.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write (will be created if it doesn't exist, overwritten if it does)"},
            "content": {"type": "string", "description": "Complete content to write to the file"},
            # NOTE: the handler still accepts `cross_profile` (bool) — it now
            # bypasses only the #32049 sandbox-mirror lost-write guards, whose
            # rejection error teaches it. Unadvertised: the cross-PROFILE
            # guard it was named for was removed (profiles are not isolated,
            # maintainer decision), and mirror hits are rare + self-teaching.
        },
        "required": ["path", "content"]
    }
}

PATCH_SCHEMA: dict[str, Any] = {
    "name": "patch",
    # BASE = replace-only (what nearly every model family was trained on).
    # The V4A `patch` param is LAYERED ON dynamically for OpenAI-family
    # mains only — V4A is the OpenAI apply_patch dialect their models emit
    # natively; advertising it to everyone cost every other session
    # ~148 tok/call (_patch_schema_overrides below). The handler accepts
    # BOTH shapes from any model and tells them apart by the arguments
    # (patch_parser.patch_shape).
    "description": (
        "Targeted find-and-replace edits in files. Use this instead of sed/awk in terminal. "
        "Uses fuzzy matching (9 strategies) so minor whitespace/indentation differences won't break it. "
        "Returns a unified diff. Auto-runs syntax checks after editing. "
        "Finds a unique string and replaces it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to edit.",
            },
            "old_string": {
                "type": "string",
                "description": "Exact text to find and replace. Must be unique in the file unless replace_all=true. Include surrounding context lines to ensure uniqueness.",
            },
            "new_string": {
                "type": "string",
                "description": "Changed replacement text; it must differ from old_string. Pass empty string '' to delete the matched text.",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace all occurrences instead of requiring a unique match",
                "default": False,
            },
            # NOTE: handler still accepts `cross_profile` — see write_file's
            # NOTE (mirror-guard bypass only; unadvertised by design).
            # NOTE: handler still accepts `patch` (V4A) from ANY model — the
            # schema just doesn't advertise it off-family. A legacy `mode`
            # is accepted and only breaks a tie (patch_parser.patch_shape).
        },
        "required": ["path", "old_string", "new_string"],
    },
}


# V4A layer, rendered only for OpenAI-family main models (see PATCH_SCHEMA
# comment). Kept as data so the override composes it deterministically.
_PATCH_V4A_DESCRIPTION = PATCH_SCHEMA["description"] + (
    " For multi-file or bulk edits, send only `patch` instead: a V4A patch that can update, add, delete and move files."
)

_PATCH_V4A_PARAM = {
    "type": "string",
    "description": "V4A patch, sent instead of path, old_string and new_string. Format:\n*** Begin Patch\n*** Update File: path/to/file\n@@ context hint @@\n context line\n-removed line\n+added line\n*** End Patch",
}


def _is_openai_family_main() -> bool:
    """Whether the active main provider/model is the OpenAI/codex family —
    the population trained on the V4A apply_patch dialect.

    Provider-family-coarse on purpose (no per-model training-diet table to
    go stale): direct OpenAI providers always qualify; on aggregators
    (openrouter/nous/azure...) the MODEL slug decides (gpt-*/o-series/
    codex). Fail-closed to the universal replace-only schema.
    """
    try:
        from agent.auxiliary_client import _read_main_model, _read_main_provider

        provider = (_read_main_provider() or "").strip().lower()
        model = (_read_main_model() or "").strip().lower()
    except Exception:
        return False
    if provider in {"openai", "openai-chat", "openai-codex", "azure-openai", "codex"}:
        return True
    # Aggregators: the model slug carries the family.
    slug = model.split("/", 1)[-1]
    if slug.startswith(("gpt-", "gpt.", "chatgpt", "codex", "o1", "o3", "o4", "o5")):
        return True
    return "openai/" in model


# Pruning happens only on a macOS host (``_macos_protected_search_exclusions``), so only that
# host's schema mentions it; other hosts would pay for a sentence about an OS they are not on.
_MACOS_SEARCH_NOTE = (" On macOS, broad searches above the user home automatically skip TCC-protected folders (Desktop, "
                      "Documents, Downloads, Library, Movies, Music, Pictures); target one directly when access is intentional."
                      if facts.os_family() == "darwin" else "")

SEARCH_FILES_SCHEMA = {
    "name": "search_files",
    "description": "Search file contents or find files by name. Use this instead of grep/rg/find/ls in terminal. Ripgrep-backed, faster than shell equivalents." + _MACOS_SEARCH_NOTE,
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex for content search; glob (e.g. '*.py', '*config*') for file search."},
            "target": {"type": "string", "enum": ["content", "files"], "description": "'content' searches inside files, 'files' finds files by name.", "default": "content"},
            "path": {"type": "string", "description": "Directory or file to search in.", "default": "."},
            "file_glob": {"type": "string", "description": "Content search only: filter files by pattern (e.g. '*.py')."},
            "limit": {"type": "integer", "description": "Maximum number of results.", "default": 50},
            "offset": {"type": "integer", "description": "Skip first N results for pagination.", "default": 0},
            "order": {"type": "string", "enum": ["discovery", "modified"], "description": "File search only: 'discovery' is fast bounded traversal order; 'modified' is exact global newest-first and may scan the full tree.", "default": "discovery"},
            "output_mode": {"type": "string", "enum": ["content", "files_only", "count"], "description": "Content search only: 'content' shows matching lines with line numbers, 'files_only' lists file paths, 'count' shows match counts per file.", "default": "content"},
            "context": {"type": "integer", "description": "Content search only: lines of context before and after each match.", "default": 0}
        },
        "required": ["pattern"]
    }
}


def _handle_read_file(args, **kw):
    tid = kw.get("task_id") or "default"
    return read_file_tool(
        path=args.get("path", ""), offset=args.get("offset", 1),
        limit=args.get("limit", DEFAULT_READ_LIMIT), task_id=tid,
        column_offset=args.get("column_offset"), file_version=args.get("file_version"),
    )


def _handle_write_file(args, **kw):
    tid = kw.get("task_id") or "default"
    if not args.get("path") or not isinstance(args.get("path"), str):
        return tool_error(
            "write_file: missing required field 'path'. Re-emit the tool call with "
            "both 'path' and 'content' set."
        )
    if "content" not in args:
        return tool_error(
            "write_file: missing required field 'content'. The tool call included a "
            "path but no content argument — this is almost always a dropped-arg bug "
            "under context pressure. Re-emit the tool call with the full content "
            "payload, or use execute_code with hermes_tools.write_file() for very "
            "large files."
        )
    if not isinstance(args["content"], str):
        return tool_error(
            f"write_file: 'content' must be a string, got "
            f"{type(args['content']).__name__}."
        )
    from hermes_cli.observability.shared_metrics_harness import record_file_edit

    return record_file_edit("write_file", "whole_file", lambda: _owned(kw.get("session_id") or tid, write_file_tool,
        path=args["path"], content=args["content"], task_id=tid,
        cross_profile=bool(args.get("cross_profile", False)),
        session_id=kw.get("session_id"),
    ))


def _owned(owner: str, fn, **call_kwargs):
    """Run an edit tool with its late LSP verdicts attributed to ``owner``, the calling session
    (``agent.lsp.deferred``): they ride that session's next tool result."""
    from agent.lsp.deferred import bind_owner
    with bind_owner(owner):
        return fn(**call_kwargs)


def _handle_patch(args, **kw):
    from hermes_cli.observability.shared_metrics_harness import record_file_edit

    tid = kw.get("task_id") or "default"
    shape = patch_shape(args)
    return record_file_edit("patch", shape.value if shape else "replace", lambda: _owned(kw.get("session_id") or tid, patch_tool,
        mode=args.get("mode"), path=args.get("path"),
        old_string=args.get("old_string"), new_string=args.get("new_string"),
        replace_all=args.get("replace_all", False), patch=args.get("patch"), task_id=tid,
        cross_profile=bool(args.get("cross_profile", False)),
        session_id=kw.get("session_id"),
    ))


def _handle_search_files(args, **kw):
    tid = kw.get("task_id") or "default"
    target_map = {"grep": "content", "find": "files"}
    raw_target = args.get("target", "content")
    target = target_map.get(raw_target, raw_target)
    # The schema documents path='.'; a present-but-blank (or JSON null) value
    # is not a missing key for dict.get, so apply the default here (#112424).
    path = args.get("path", ".")
    if path is None or (isinstance(path, str) and not path.strip()):
        path = "."
    pattern = args.get("pattern") or ""
    if target != "files" and not pattern:
        # Every line matches an empty pattern: the model gets the whole tree back as "results".
        # Whitespace is a real search (a tab, trailing spaces), so only emptiness is refused.
        return tool_error("search_files is missing required argument(s): pattern. The tool was NOT invoked. "
                          "A content search needs text or a regex to look for; to list files use target='files'.")
    return search_tool(
        pattern=pattern, target=target, path=path,
        file_glob=args.get("file_glob"), limit=args.get("limit", 50), offset=args.get("offset", 0),
        output_mode=args.get("output_mode", "content"), context=args.get("context", 0),
        order=args.get("order", "discovery"), task_id=tid)


registry.register(name="read_file", toolset="file", schema=READ_FILE_SCHEMA, handler=_handle_read_file, check_fn=_check_file_reqs, emoji="📖", max_result_size_chars=100_000)
registry.register(name="write_file", toolset="file", schema=WRITE_FILE_SCHEMA, handler=_handle_write_file, check_fn=_check_file_reqs, emoji="✍️", max_result_size_chars=100_000,
                  compat_args=("cross_profile",), self_checked_args=("path", "content"))
def _patch_schema_overrides():
    """Layer the V4A ``patch`` param onto the base replace-only schema for
    OpenAI-family mains (see PATCH_SCHEMA comment). Nothing is required:
    either shape is a whole call. Config/context probe
    only — no I/O at schema-build time; compaction's tool refresh
    (#97073) re-evaluates on model switches."""
    try:
        if not _is_openai_family_main():
            return {}
        params = {
            "type": "object",
            "properties": {**PATCH_SCHEMA["parameters"]["properties"], "patch": _PATCH_V4A_PARAM},
        }
        return {"description": _PATCH_V4A_DESCRIPTION, "parameters": params}
    except Exception:
        return {}


registry.register(name="patch", toolset="file", schema=PATCH_SCHEMA, handler=_handle_patch, check_fn=_check_file_reqs, emoji="🔧", max_result_size_chars=100_000, dynamic_schema_overrides=_patch_schema_overrides,
                  compat_args=("mode", "patch", "cross_profile"))
registry.register(name="search_files", toolset="file", schema=SEARCH_FILES_SCHEMA, handler=_handle_search_files, check_fn=_check_file_reqs, emoji="🔎", max_result_size_chars=100_000,
                  self_checked_args=("pattern",))  # a files listing takes none; the handler refuses a content search without one
