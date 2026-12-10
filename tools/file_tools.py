#!/usr/bin/env python3
"""File Tools Module - LLM agent file manipulation tools.

Companions: ``file_tools_paths`` (task-aware resolution), ``file_tools_write_guards``
(write-side guards), ``file_tools_read_tracking`` (per-task dedup / loop-detection /
staleness state).
"""

import base64
import binascii
import errno
import json
import logging
import os
import re
import stat
import threading
import time
from contextlib import ExitStack
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Optional

from agent.file_safety import get_nt_namespace_error, get_read_block_error, is_blocked_device_path
from tools.results import GUARDRAIL_REFUSAL_KEY
from tools.patch_parser import PATCH_SHAPE_ERROR, PatchShape, patch_shape
from tools.binary_extensions import has_binary_extension, is_sqlite_database
from tools.skill_provenance import is_background_review
from tools.file_operations import (
    ShellFileOperations, normalize_read_pagination, normalize_search_pagination)
from tools.file_operations_common import (
    DEFAULT_READ_LIMIT, cell_read_fields, count_conflict_blocks, directory_listing, settle_tail, tail_offset,
    tail_request, tail_start)
from tools import file_state
from hermes_platform.host import facts
from agent.redact import _is_secret_file_arg, redact_sensitive_text
from terminal_backends.backends import task_env_type
from terminal_backends.workspace_paths import (
    _expand_tilde, _hosted_tilde, _path_resolution_warning, _resolve_base_dir, _resolve_entry_for_task,
    _resolve_path_for_task)
from tools.file_tools_write_guards import (
    _READ_DEDUP_STATUS_MESSAGE, _check_approval_required_write, _check_binary_document_write,
    _check_cross_profile_path, _check_protected_instruction_write, _check_sensitive_path,
    _is_internal_file_tool_content, _stale_overwrite_blocker, _stale_write_refusal)
from tools.file_tools_read_tracking import (
    _bump_consecutive, _cap_read_tracker_data, _carry_full_write_baselines, _check_file_staleness,
    _check_not_found_cache, _dedup_lookup, _known_full_content_sha256,
    _file_metadata, _file_version, _on_host,
    _mark_full_write_baseline, _mark_verification_stale, _note_read_coverage, _note_read_served, _patch_failure_lock,
    _patch_failure_tracker, _read_tracker, _read_tracker_lock, _record_not_found,
    _record_patch_failure, _reset_patch_failures, _task_data, _update_read_timestamp, is_programmatic_read)
from tools.file_tools_slices import available_symbol_names, build_file_map, build_symbol_window, source_symbols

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
    result_dict["next_offset"] = next_offset
    result_dict["hint"] = (
        f"Output truncated at the {max_chars:,}-char read budget after "
        f"{lines_kept} line(s) (showing lines {offset}-{next_offset - 1} of "
        f"{total_lines}). Use offset={next_offset} to continue.")
    if len(trimmed.split("\n", 1)[0]) >= max_chars:
        result_dict["truncated_lines"] = True
        result_dict["hint"] += (
            " Note: the first line alone exceeded the budget and was "
            "clamped mid-line; its remainder is not retrievable via offset.")
    return trimmed


# Above this size, a wide read (limit > 200) gets a hint toward targeted reads.
_LARGE_FILE_HINT_BYTES = 512_000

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


def _resolved_match_path(path: str, task_id: str) -> str:
    """Best-effort task-cwd resolution of a search hit's path.

    Search backends may return cwd-relative paths while the process cwd differs, so both the
    read-block filter and the redaction classifier must resolve against the task cwd. An
    unresolvable path is used as-is (the raw path is still worth classifying).
    """
    try:
        return str(_resolve_path_for_task(path, task_id))
    except (OSError, ValueError, RuntimeError):
        return path


def _filter_read_blocked_search_results(result, task_id: str = "default") -> int:
    """Remove credential/cache/env paths from a SearchResult in-place; return the omitted count.

    Each path is resolved against the task cwd first (search backends may
    return cwd-relative paths; the process cwd can differ).
    """
    omitted = 0

    def _allowed(path: str) -> bool:
        nonlocal omitted
        if get_read_block_error(_resolved_match_path(path, task_id)):
            omitted += 1
            return False
        return True

    if getattr(result, "matches", None):
        result.matches = [m for m in result.matches if _allowed(m.path)]
    if getattr(result, "files", None):
        result.files = [f for f in result.files if _allowed(f)]
    if getattr(result, "counts", None):
        result.counts = {f: c for f, c in result.counts.items() if _allowed(f)}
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
        host_cwd=host_cwd,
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
    with _file_ops_lock:
        cached = _file_ops_cache.get(task_id)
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
    with _file_ops_lock:
        _file_ops_cache[task_id] = file_ops
    return file_ops


def clear_file_ops_cache(task_id: str | None = None):
    """Clear file-operation state for a finished task, or all tasks."""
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
        file_state.get_registry().forget_task(task_id)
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
    from tools.read_extract import (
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
    page_text = "\n".join(lines[offset - 1:end_line])
    max_line_length = get_max_line_length()
    truncated_lines = any(len(line) > max_line_length for line in page_text.split('\n'))
    result_dict = {
        "content": file_ops._add_line_numbers(page_text, offset) if page_text else "",
        "total_lines": total_lines,
        "file_size": binary.file_size,
        "truncated": total_lines > end_line,
        "extracted_document": True}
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
        result_dict["content"] = redact_sensitive_text(
            rendered, file_read=True,
            secret_file=_is_secret_file_arg(str(_resolved)))
        redacted = result_dict["content"] != rendered
    else:
        redacted = False
    result_dict.update(cell_read_fields(result_dict["content"], is_programmatic_read()))
    if (offset == 1 and not result_dict["truncated"] and not redacted
            and not truncated_lines and not result_dict.get("truncated_lines")):
        # The whole document was shown, so a text-authorable format (.ipynb)
        # may later be overwritten by write_file; the binary-container guard
        # keeps refusing .docx/.xlsx/.pdf regardless of this baseline. A SQLite
        # database gets none: hashing it closes a descriptor, which drops this
        # process's own locks on a database it has open (#162877).
        if not is_sqlite_database(str(_resolved)):
            _mark_full_write_baseline(str(_resolved), task_id)
        _update_read_timestamp(str(_resolved), task_id)
        file_state.record_read(task_id, str(_resolved))
    return json.dumps(result_dict, ensure_ascii=False)


def _dedup_stub_or_block(task_data: dict, dedup_key: tuple, path: str) -> str:
    """Return the "unchanged" stub for a repeated identical read, escalating to a
    hard BLOCK after 2 stubs so weak tool-followers don't loop forever."""
    with _read_tracker_lock:
        hits = task_data["dedup_hits"].get(dedup_key, 0) + 1
        task_data["dedup_hits"][dedup_key] = hits
        _cap_read_tracker_data(task_data)

    if hits >= 2:
        return tool_error(
            f"BLOCKED: You have called read_file on this "
            f"exact region {hits + 1} times and the file "
            "has NOT changed. STOP calling read_file for "
            "this path — the content from your earlier "
            "read_file result in this conversation is "
            "still current. Proceed with your task using "
            "the information you already have.",
            path=path,
            already_read=hits + 1,
            # A REFUSAL the harness chose, not a failure the tool hit: without the
            # marker the failure classifiers count the block and a repeated read
            # escalates to `repeated_exact_failure_steer` over calls that never failed.
            **{GUARDRAIL_REFUSAL_KEY: True})

    return json.dumps({
        "status": "unchanged",
        "message": _READ_DEDUP_STATUS_MESSAGE,
        "path": path,
        "dedup": True,
        "content_returned": False,
    }, ensure_ascii=False)


def _record_successful_read(task_data: dict, task_id: str, path: str, resolved_str: str,
                            offset: int, limit: int, dedup_key: tuple, *, partial: bool,
                            redacted: bool = False, end_line: int | None = None,
                            total_lines=None, version_before=None, snapshot=None) -> int:
    """Bookkeeping after a real (non-stub) read; returns the consecutive-read count.

    Per-task tracker under the lock (stub counter, history, consecutive count,
    mtime for dedup + staleness, page coverage, and the write_file baseline once
    the task has seen every line UNREDACTED — in one page or by paging
    contiguously through a file too big for one; a redacted page returned a
    non-round-trippable ``«redacted:…»`` sentinel, so it must not bless an
    overwrite that would persist the sentinel into a credential file). Then
    OUTSIDE our lock (no nested locking): the cross-agent registry, and the
    background-review read-mark (a FULL read of a skill file counts like
    skill_view so a follow-up skill_manage(patch) is accepted).
    """
    version = (snapshot or _file_version(resolved_str)) if version_before is not None else None
    stable = version is not None and version[:-1] == version_before == _file_metadata(resolved_str)
    complete = False
    with _read_tracker_lock:
        count, dedup = _note_read_served(task_data, dedup_key, path, offset, limit)
        task_data["read_history"].add((path, offset, limit))
        try:
            if _on_host(resolved_str):
                _mtime_now = os.path.getmtime(resolved_str)
                task_data.setdefault("read_timestamps", {})[resolved_str] = _mtime_now
        except OSError:
            pass
        baselines = task_data["full_write_baselines"]
        if stable and version is not None and count < 4:
            dedup[dedup_key] = version_before
            # A narrower view does not undo knowledge of these same bytes. Do
            # not revive a baseline after a partial read of a different version.
            complete = baselines.get(resolved_str) == version
            if not complete:
                complete = not partial
                if partial and end_line is not None:
                    complete, redacted = _note_read_coverage(
                        task_data, resolved_str, version, offset, end_line, total_lines, redacted)
                complete = complete and not redacted
            if complete:
                baselines[resolved_str] = version
                task_data.setdefault("blind_patches", {}).pop(resolved_str, None)
        if not complete:
            baselines.pop(resolved_str, None)
        if not stable or count >= 4:
            task_data["dedup"].pop(dedup_key, None)
            task_data["dedup_generation_reads"].discard(dedup_key)
        _cap_read_tracker_data(task_data)

    try:
        file_state.record_read(task_id, resolved_str, partial=not complete)
    except Exception:
        logger.debug("file_state.record_read failed", exc_info=True)

    if complete:
        try:
            # Background-review read-before-write guard integration (#61521): when the self-improvement
            # review fork reads a skill file with read_file (now whitelisted dispatch-side), register the
            # read the same way skill_view does, so a follow-up skill_manage(action='patch') on the loaded
            # file is accepted. A partial read doesn't count — the guard requires the CURRENT full content
            # to have been seen. No-op outside review forks (mark_background_review_skill_read gates on
            # is_background_review).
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


_READ_FILE_MODES = {"full", "map", "window"}


def _read_file_slice(file_ops, read_path: str, resolved_str: str, path: str, mode: str,
                     symbol: str | None, task_id: str) -> str:
    symbol = symbol.strip() if isinstance(symbol, str) else symbol
    dedup_key = (resolved_str, mode, symbol or "")
    task_data, cached_version, content_served_in_generation = _dedup_lookup(task_id, dedup_key)
    version_before = _file_metadata(resolved_str) if _file_ops_uses_host_paths(file_ops) else None
    if (cached_version is not None and not is_background_review()
            and version_before == cached_version and content_served_in_generation):
        return _dedup_stub_or_block(task_data, dedup_key, path)

    raw = file_ops.read_file_raw(read_path)
    result_dict = raw.to_dict()
    if raw.error or raw.is_binary:
        if isinstance(raw.error, str) and raw.error.startswith("File not found:"):
            _record_not_found("read", resolved_str, task_id, json.dumps(result_dict, ensure_ascii=False))
        return json.dumps(result_dict, ensure_ascii=False)

    content: str = str(raw.content or "")
    if mode == "map":
        rendered, total_lines, map_truncated = build_file_map(path, content)
        result_dict = {
            "content": rendered,
            "total_lines": total_lines,
            "file_size": raw.file_size,
            "truncated": map_truncated,
            "mode": "map",
        }
        start_line = 1
        shown_lines = 0
    else:
        try:
            match, rendered, total_lines, start_line, end_line = build_symbol_window(
                path, content, symbol or "")
        except SyntaxError as exc:
            return tool_error(f"Cannot build a symbol window for '{path}': Python syntax error at line {exc.lineno}.")
        if match is None:
            available = available_symbol_names(source_symbols(path, content))
            suffix = f" Available symbols: {', '.join(available)}." if available else " No symbols were found."
            return tool_error(f"Symbol '{symbol}' was not found in '{path}'.{suffix}")
        shown_lines = end_line - start_line + 1
        result_dict = {
            "content": rendered,
            "total_lines": total_lines,
            "file_size": raw.file_size,
            "truncated": start_line > 1 or end_line < total_lines,
            "mode": "window",
            "symbol": match.qualname,
            "symbol_start": match.start,
            "symbol_end": match.end,
            "start_line": start_line,
            "end_line": end_line,
        }

    unredacted = result_dict["content"]
    result_dict["content"] = redact_sensitive_text(
        unredacted, file_read=True, secret_file=_is_secret_file_arg(resolved_str))
    redacted = result_dict["content"] != unredacted
    result_dict.update(cell_read_fields(result_dict["content"], is_programmatic_read()))
    count = _record_successful_read(
        task_data, task_id, path, resolved_str, start_line, shown_lines,
        dedup_key, partial=True, redacted=redacted, version_before=version_before)
    if count >= 4:
        return tool_error(
            f"BLOCKED: You have read this exact file region {count} times in a row. "
            "The content has NOT changed. You already have this information. "
            "STOP re-reading and proceed with your task.",
            path=path, already_read=count, **{GUARDRAIL_REFUSAL_KEY: True})
    if count >= 3:
        result_dict["_warning"] = (
            f"You have read this exact file region {count} times consecutively. "
            "The content has not changed since your last read. Use the information you already have. "
            "If you are stuck in a loop, stop reading and proceed with writing or responding.")
    return json.dumps(result_dict, ensure_ascii=False)


def _read_mode_error(mode: str, symbol: str | None) -> str | None:
    """The validation error for read_file's mode/symbol pair, else ``None``."""
    if mode not in _READ_FILE_MODES:
        return f"Unknown read_file mode {mode!r}. Expected one of: full, map, window."
    if mode == "window" and (not isinstance(symbol, str) or not symbol.strip()):
        return "read_file mode='window' requires a non-empty 'symbol'."
    return None


def _read_content_guard_error(path: str, resolved: PurePosixPath | Path, offset: int, limit: int,
                              task_id: str, tail: int | None) -> str | None:
    """First response from the content-safety guards, else ``None`` when the read may proceed.

    Order is the contract: the Hermes internal denylist (prompt injection via catalog metadata,
    credential stores) runs BEFORE document extraction so a protected SQLite store (state.db)
    cannot be read through the extractor — it gets the RESOLVED path, because the denylist's own
    resolve() uses the process cwd and would miss a relative "auth.json". The extension is a
    claim, so the binary message names only the extension; the content-sniffing path names the
    actual magic-byte type. The negative-result cache runs last and keys on the resolved path.
    """
    refused_or_listed = _denied_or_directory_listing(resolved, task_id)
    if refused_or_listed is not None:
        return refused_or_listed
    extracted = _read_extracted_document(path, resolved, offset, limit, task_id, tail=tail)
    if extracted is not None:
        return extracted
    if has_binary_extension(str(resolved)):
        return tool_error(
            f"Cannot read binary file '{path}' ({resolved.suffix.lower()}). "
            "Use vision_analyze for images, or terminal to inspect binary files.")
    cached_not_found = _check_not_found_cache("read", str(resolved), task_id)
    if cached_not_found is not None:
        return cached_not_found
    return None


def read_file_tool(path: str, offset: int = 1, limit: int = DEFAULT_READ_LIMIT, task_id: str = "default",
                   mode: str = "full", symbol: str | None = None) -> str:
    """Read a file with pagination and line numbers.

    Guard order: NT/device-namespace prefix (raw string, no resolution) →
    device-path blocklist (no I/O) → stat-based special-file guard (host only)
    → Hermes internal denylist → document extraction → binary-extension guard
    → negative-result cache → dedup stub → real read.
    """
    try:
        mode_error = _read_mode_error(mode, symbol)
        if mode_error:
            return tool_error(mode_error)

        raw_offset = offset
        offset, limit = normalize_read_pagination(offset, limit)
        tail, limit = tail_request(raw_offset, limit)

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
            kind = _special_file_kind(_resolved)
            if kind is not None:
                return json.dumps({
                    "success": False,
                    "note": (
                        f"'{path}' is {kind}, not a regular file — reading "
                        "it would block indefinitely, so no read was "
                        "attempted. Use terminal utilities if you need to "
                        "interact with it.")})

        content_guard_error = _read_content_guard_error(path, _resolved, offset, limit, task_id, tail)
        if content_guard_error is not None:
            return content_guard_error
        resolved_str = str(_resolved)
        file_ops = _get_file_ops(task_id)
        read_path = resolved_str if _file_ops_uses_host_paths(file_ops) else path
        if mode != "full":
            return _read_file_slice(
                file_ops, read_path, resolved_str, path, mode, symbol, task_id)
        offset = tail_offset(file_ops, read_path, tail, offset)

        # Dedup: identical (path, offset, limit) on an unchanged file returns a
        # lightweight stub instead of re-sending the content.
        dedup_key = (resolved_str, offset, limit)
        task_data, cached_version, content_served_in_generation = _dedup_lookup(task_id, dedup_key)
        # Same rule as skill_view: the review fork shares the parent's task_id and its
        # read-before-write guard needs a real read, which the stub path never records (#95976).
        version_before = _file_metadata(resolved_str) if _file_ops_uses_host_paths(file_ops) else None
        if (cached_version is not None and not is_background_review()
                and version_before == cached_version and content_served_in_generation):
            return _dedup_stub_or_block(task_data, dedup_key, path)

        offset, result = settle_tail(file_ops, read_path, tail, offset, limit,
                                     file_ops.read_file(read_path, offset, limit))
        dedup_key = (resolved_str, offset, limit)
        result_dict = result.to_dict()

        # Failed reads cannot establish whole-file knowledge.
        _err = result_dict.get("error") or ""
        if isinstance(_err, str) and _err.startswith("File not found:"):
            from tools.results import expired_archive_fields
            result_dict.update(expired_archive_fields(path))
            _record_not_found("read", resolved_str, task_id, json.dumps(result_dict, ensure_ascii=False))
        if _err or result_dict.get("is_binary"):
            return json.dumps(result_dict, ensure_ascii=False)

        # Char budget on the FORMATTED content (what enters context), BEFORE
        # redaction (skip the regex pass on huge content); truncate gracefully
        # with a next_offset instead of rejecting.
        file_size = result_dict.get("file_size", 0)
        max_chars = _get_max_read_chars()
        # A cell's read is consumed by code (only what it prints enters context): no char budget.
        if len(result.content or "") > max_chars and not is_programmatic_read():
            result.content = _apply_char_budget(
                result_dict, result.content or "", offset,
                result_dict.get("total_lines", "unknown"), max_chars)
        redacted = False
        if result.content:
            unredacted = result.content
            result.content = redact_sensitive_text(
                unredacted, file_read=True, secret_file=_is_secret_file_arg(resolved_str))
            redacted = result.content != unredacted
            result_dict["content"] = result.content
        result_dict.update(cell_read_fields(result.content, is_programmatic_read()))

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

        total_lines = result_dict.get("total_lines")
        if result_dict.get("truncated_by") == "bytes":
            end_line = int(result_dict.get("next_offset", offset)) - 1
        else:
            end_line = offset + limit - 1
            if isinstance(total_lines, int) and total_lines > 0:
                end_line = min(end_line, total_lines)
        count = _record_successful_read(task_data, task_id, path, resolved_str, offset, limit,
                                        dedup_key, partial=(offset > 1) or bool(result_dict.get("truncated")),
                                        redacted=redacted or bool(result_dict.get("truncated_lines")),
                                        end_line=end_line, total_lines=total_lines,
                                        version_before=version_before,
                                        snapshot=getattr(result, "_snapshot", None))
        if count >= 4:
            return tool_error(
                f"BLOCKED: You have read this exact file region {count} times in a row. "
                "The content has NOT changed. You already have this information. "
                "STOP re-reading and proceed with your task.",
                path=path,
                already_read=count,
                **{GUARDRAIL_REFUSAL_KEY: True})
        if count >= 3:
            result_dict["_warning"] = (
                f"You have read this exact file region {count} times consecutively. "
                "The content has not changed since your last read. Use the information you already have. "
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


def _write_precheck_error(paths: list[str], content_paths: list[str], task_id: str,
                          cross_profile: bool) -> str | None:
    """Run the shared write/patch guards in order; return the first error string.

    Order matters: hard denies (sensitive path, mirror) and the corruption
    guard run before anything that could prompt the user, and ONE approval
    prompt covers every path of a multi-file patch.
    """
    for p in paths:
        err = _check_sensitive_path(p, task_id) or (
            None if cross_profile else _check_cross_profile_path(p, task_id))
        if err:
            return err
    for p in content_paths:
        err = _check_binary_document_write(p, task_id)
        if err:
            return err
    return (_check_protected_instruction_write(paths, task_id)
            or _check_approval_required_write(paths, task_id))


def _edit_warnings(paths: list[str], path_to_resolved: dict, task_id: str) -> list[str]:
    """One pre-edit warning per path, in priority order: cross-agent registry
    (names the sibling subagent) > per-task staleness > workspace divergence
    (relative path resolving outside the terminal's cwd — the worktree-cwd bug)."""
    warnings: list[str] = []
    for p in paths:
        r = path_to_resolved.get(p)
        w = (file_state.check_stale(task_id, r) if r else None) or _check_file_staleness(p, task_id)
        if not w and r:
            w = _path_resolution_warning(p, Path(r), task_id)
        if w:
            warnings.append(w)
    return warnings


def _note_edited(task_id: str, paths: list[str], path_to_resolved: dict, session_id: str | None) -> None:
    """Post-success bookkeeping: verification-stale marker, then per path refresh
    the read stamp (no false staleness on the next edit) and record the write."""
    _mark_verification_stale(task_id, [path_to_resolved.get(p) or p for p in paths], session_id=session_id)
    for p in paths:
        _update_read_timestamp(p, task_id)
        if path_to_resolved.get(p):
            file_state.note_write(task_id, path_to_resolved[p])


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
    err = (_check_sensitive_path(path, task_id)
           or _check_binary_document_write(path, task_id)
           or _check_protected_instruction_write([path], task_id)
           or _check_approval_required_write([path], task_id)
           or (None if cross_profile else _check_cross_profile_path(path, task_id)))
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
                # Per-path lock serializes read→modify→write across concurrent
                # subagents; different paths stay fully parallel.
                _lock.enter_context(file_state.lock_path(_resolved))
            # A whole-file overwrite of content this task never saw, or that
            # changed since, is refused HERE — before the write — instead of
            # warning after the clobber (#65604). Nothing below runs.
            blocker = _stale_overwrite_blocker(path, _resolved, task_id)
            if blocker:
                return json.dumps(_stale_write_refusal(path, blocker, _resolved), ensure_ascii=False)
            warnings = _edit_warnings([path], path_to_resolved, task_id)
            rewrite_hint = _whole_file_rewrite_hint(task_id, _resolved, content)
            result = _get_file_ops(task_id).write_file(_resolved or path, content)
            result_dict = result.to_dict()
            if warnings:
                result_dict["_warning"] = warnings[0]
            if rewrite_hint and not result_dict.get("error"):
                result_dict["hint"] = rewrite_hint
            if _resolved:
                # Always report the ABSOLUTE path written so a wrong-cwd mismatch
                # is visible in the response instead of silently landing elsewhere.
                result_dict["resolved_path"] = _resolved
            if result_dict.get("error"):
                _update_read_timestamp(path, task_id)
            else:
                if _resolved:
                    result_dict["files_modified"] = [_resolved]
                    # Own write = current whole-file content: consecutive
                    # same-task writes stay unblocked (patch_tool carries it).
                    _mark_full_write_baseline(_resolved, task_id, getattr(result, "_content_sha256", None))
                _note_edited(task_id, [path], path_to_resolved, session_id)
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
    precheck_err = _write_precheck_error(_paths_to_check, _content_write_paths, task_id, cross_profile)
    if precheck_err:
        return tool_error(precheck_err)
    try:
        # Lock paths in sorted, deduplicated order so concurrent callers with
        # overlapping multi-file patches can't deadlock (every caller locks in
        # the same order). An unresolvable path is simply not locked.
        _path_to_resolved: dict[str, Optional[str]] = {_p: _resolve_or_none(_p, task_id) for _p in _paths_to_check}
        _path_to_entry: dict[str, Optional[str]] = {_p: _resolve_or_none(_p, task_id, entry=True) for _p in _entry_paths}
        with ExitStack() as _locks:
            for _r in sorted({_r for _r in (*_path_to_resolved.values(), *_path_to_entry.values()) if _r}):
                _locks.enter_context(file_state.lock_path(_r))
            stale_warnings = _edit_warnings(_paths_to_check, _path_to_resolved, task_id)
            file_ops = _get_file_ops(task_id)
            # Whole-file knowledge held BEFORE the patch reads, under the same locks. Like
            # every baseline check it stats the host path, so a sandbox path carries nothing.
            _known = _known_full_content_sha256(_path_to_resolved.values(), task_id)

            # Hand the shell layer the RESOLVED targets so both layers agree on
            # which file is edited even when the shell's cwd differs.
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
                # Report the ABSOLUTE path(s) actually patched so a wrong-cwd
                # mismatch is visible instead of silently landing elsewhere.
                _resolved_modified = [_path_to_entry.get(_p) or _path_to_resolved.get(_p) or _p
                                      for _p in _paths_to_check]
                result_dict["files_modified"] = _resolved_modified
                if len(_resolved_modified) == 1:
                    result_dict["resolved_path"] = _resolved_modified[0]
                _note_edited(task_id, _paths_to_check, _path_to_resolved, session_id)
                _carry_full_write_baselines(task_id, _known, getattr(result, "_writes", ()), _path_to_resolved)
                # Clear failure counters so a future miss starts a fresh count.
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

        # Pagination args (and order) are part of the key so paging through truncated
        # results doesn't trip the repeated-search guard.
        search_key = ("search", pattern, target, str(path), file_glob or "", limit, offset, order)
        with _read_tracker_lock:
            task_data = _read_tracker.setdefault(task_id, {
                "last_key": None, "consecutive": 0, "read_history": set()})
            count = _bump_consecutive(task_data, search_key)

        if count >= 4:
            return tool_error(
                f"BLOCKED: You have run this exact search {count} times in a row. "
                "The results have NOT changed. You already have this information. "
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
        omitted = _filter_read_blocked_search_results(result, task_id)
        for m in getattr(result, "matches", None) or ():
            if getattr(m, "content", None):
                m.content = redact_sensitive_text(
                    m.content, file_read=True,
                    secret_file=_is_secret_file_arg(_resolved_match_path(m.path, task_id)))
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
                f"You have run this exact search {count} times consecutively. "
                "The results have not changed. Use the information you already have.")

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
        if any(get_read_block_error(_resolved_match_path(p, task_id)) for p in everywhere):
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
    "description": "Read a text file with line numbers and pagination, return a compact file map, show a symbol window, or list a directory. Use this instead of cat/head/tail/ls in terminal. mode='full' is the default paginated read; mode='map' lists Python def/class signatures or Markdown headings (and previews other files); mode='window' requires symbol and returns the complete symbol body with up to 120 surrounding lines. Output format: 'LINE_NUM|CONTENT'. Reads exceeding ~100K characters are truncated on a line boundary and return a next_offset; continue with offset to read the rest. Documents auto-extract to readable text: .ipynb, Office (.docx/.xlsx/.pptx and legacy .doc/.ppt/.xls), PDF (text layer), OpenDocument, RTF, EPUB, SQLite (.db/.sqlite: schema, row counts, first rows). Cannot read images/binary — use vision_analyze for images.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to read, or a directory to list with each entry's type and size (absolute, relative, or ~/path)"},
            "offset": {"type": "integer", "description": "Line number to start reading from (1-indexed); negative reads the last N lines", "default": 1},
            "limit": {"type": "integer", "description": "Maximum number of lines to read. Reads are additionally capped at a ~100K-character budget with a next_offset continuation.", "default": DEFAULT_READ_LIMIT, "maximum": 2000},
            "mode": {"type": "string", "enum": ["full", "map", "window"], "description": "full: existing paginated read; map: compact file structure (max 4000 chars); window: complete symbol body with up to 120 surrounding lines.", "default": "full"},
            "symbol": {"type": "string", "description": "Function, class, qualified Python name, or Markdown heading required by mode='window'."}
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
        mode=args.get("mode", "full"), symbol=args.get("symbol"))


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
