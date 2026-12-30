#!/usr/bin/env python3
"""File operations (read, write, patch, search) over any terminal backend.

Every operation is a shell command run through the backend's ``execute()``, so one
implementation serves every environment (local, docker, ssh, modal, ...). Companions:
``models`` (result dataclasses, text helpers), ``lint`` (Linter), ``search`` (Searcher).
"""

import base64
import binascii
import os
import re
import sys
import difflib
import hashlib
import json
import logging
from dataclasses import dataclass, field
import secrets
import time
from abc import ABC, abstractmethod
from typing import Optional, Dict
from pathlib import Path

from pm import paths as pm_paths, user_facing
from terminal_backends.config import _is_container_backend, translate_mounted_host_path
from terminal_backends.environment import FileFetchError, env_uses_host_filesystem
from terminal_backends.local import _IS_WINDOWS, _bash_safe_path, _cwd_usable, msys_drive_to_windows
from tools import results as _results
from tools.user_device.routes import current_machine_shell
from tools.builtin.files.binary import has_binary_extension, is_columnar_data
from agent.file_safety import get_write_denied_error
from agent.redaction.cut import CONTEXT_CHARS, CUT_LINE_MARK
from tools.builtin.files.models import (
    ExecuteResult, PatchResult, ReadResult, SearchResult, WriteResult, past_eof_note,
    _UTF8_BOM, _decode_utf16_bom, _detect_line_ending, _has_bom, _normalize_line_endings,
    _strip_bom, _strip_terminal_fence_leaks, _utf16_bom_encoding, filename_match_key, normalize_read_pagination,
    page_chunks, settle_tail, similar_names, skip_dense_prefix, tail_offset, tail_start)
from tools.builtin.files.lint import LINTERS_INPROC, Linter, _FAIL_CLOSED_INPROC_EXTS
from tools.builtin.files.search import Searcher, _bundled_rg
from tools.builtin.files.utf16 import read_page_snippet
from tools.builtin.files.v4a import OperationType, apply_v4a_operations, parse_v4a_patch
from tools.builtin.files import native as _native_io

logger = logging.getLogger(__name__)

# --- Binary-content identification -------------------------------------------

_MAGIC_SIGNATURES: tuple = (
    # (prefix bytes, human name) — ordered, first match wins. Longest
    # prefixes for a shared first byte come first.
    (b"\x89PNG\r\n\x1a\n", "PNG image data"),
    (b"\xff\xd8\xff", "JPEG image data"),
    (b"GIF87a", "GIF image data"),
    (b"GIF89a", "GIF image data"),
    (b"RIFF", "RIFF container (WAV/AVI/WebP family)"),
    (b"%PDF-", "PDF document"),
    (b"PK\x03\x04", "ZIP archive (also docx/xlsx/jar/apk)"),
    (b"PK\x05\x06", "ZIP archive (empty)"),
    (b"\x1f\x8b", "gzip compressed data"),
    (b"BZh", "bzip2 compressed data"),
    (b"\xfd7zXZ\x00", "xz compressed data"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows PE executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable (64-bit)"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary / Java class"),
    (b"SQLite format 3\x00", "SQLite database"),
    (b"OggS", "Ogg container"),
    (b"fLaC", "FLAC audio"),
    (b"ID3", "MP3 audio (ID3 tag)"),
    (b"\x00\x00\x00", "ISO media container (MP4/MOV family)"),  # ftyp at +4
    (b"BM", "BMP image data"),
    (b"PAR1", "Parquet data"),
    (b"FEA1", "Feather data"),
    (b"ARROW1", "Arrow data"),
    (b"ORC", "ORC data"),
    (b"II*\x00", "TIFF image data (little-endian)"),
    (b"MM\x00*", "TIFF image data (big-endian)"),
)


def identify_binary_bytes(sample: bytes) -> str:
    """Best-effort human name for binary content from its magic bytes; never raises.
    The ISO-media entry additionally requires ``ftyp`` at offset 4 (three leading
    NULs alone are too weak a signature)."""
    for prefix, name in _MAGIC_SIGNATURES:
        if sample.startswith(prefix):
            if name.startswith("ISO media") and sample[4:8] != b"ftyp":
                continue
            return name
    return "unknown binary"


def describe_binary_file(sample: Optional[bytes], file_size: Optional[int]) -> str:
    """One-line binary-file refusal naming the TYPE ("PNG image data, 4.1 KB"), so the
    model gets what-is-this in one read instead of hunting for tools it may lack."""
    kind = identify_binary_bytes(sample or b"")
    if file_size is None:
        size = "size unknown"
    elif file_size >= 1024 * 1024:
        size = f"{file_size / (1024 * 1024):.1f} MB"
    elif file_size >= 1024:
        size = f"{file_size / 1024:.1f} KB"
    else:
        size = f"{file_size} bytes"
    return f"Binary file ({kind}, {size}) — cannot display as text."


@dataclass
class PageResult(ReadResult):
    """A page some of whose lines were cut: line number -> what followed the shown part."""
    _cut_lines: dict[int, str] = field(default_factory=dict)


class FileOperations(ABC):
    """Abstract interface for file operations across terminal backends."""

    @abstractmethod
    def read_file(self, path: str, offset: int = 1, limit: int = 2000) -> ReadResult:
        """Read a file with pagination support."""

    @abstractmethod
    def read_file_raw(self, path: str) -> ReadResult:
        """Whole file as a plain string: no pagination, line numbers or clamping."""

    @abstractmethod
    def write_file(self, path: str, content: str, pre_content: Optional[str] = None) -> WriteResult:
        """Write content to a file, creating directories as needed."""

    @abstractmethod
    def patch_replace(self, path: str, old_string: str, new_string: str,
                      replace_all: bool = False) -> PatchResult:
        """Replace text in a file using fuzzy matching."""

    @abstractmethod
    def patch_v4a(self, patch_content: str) -> PatchResult:
        """Apply a V4A format patch."""

    @abstractmethod
    def entry_write_denied(self, path: str, verb: str) -> Optional[str]:
        """Why deleting or moving the directory entry ``path`` is refused, or None."""

    @abstractmethod
    def delete_file(self, path: str) -> WriteResult:
        """Delete a file. Returns WriteResult with .error set on failure."""

    @abstractmethod
    def move_file(self, src: str, dst: str) -> WriteResult:
        """Move/rename a file. Returns WriteResult with .error set on failure."""

    @abstractmethod
    def search(self, pattern: str, path: str = ".", target: str = "content",
               file_glob: Optional[str] = None, limit: int = 50, offset: int = 0,
               output_mode: str = "content", context: int = 0,
               order: str = "discovery") -> SearchResult:
        """Search for content or files."""


# --- Shell-based implementation ----------------------------------------------

# Image extensions (subset of binary that we can return as base64)
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.ico'}

# Echoed by the size probe when the path exists but is not a regular file.
# `wc -c` prints only digits, so this can never collide with a real size.
NOT_REGULAR_SENTINEL = "__hermes_not_regular__"

# Echoed by the compound read/write probes when the path does not exist. A
# compound command only reports its *last* exit status, so the missing-file
# signal that ``_probe_regular_file`` carries in ``exit 1`` travels in-band.
MISSING_SENTINEL = "__hermes_missing__"

_READ_SENTINEL_PREFIX = "__HERMES_RF_"
_WRITE_SENTINEL_PREFIX = "__HERMES_WF_"
_BYTES_SENTINEL_PREFIX = "__HERMES_RB_"
_MISSING_DIR_SENTINEL_PREFIX = "__HERMES_MD_"

# _probe_write_target's encoding slot when a UTF-16 mark was seen but the exact read failed.
_UTF16_UNREADABLE = "unreadable"

# read_file_raw loads the whole file into memory (no paging). Cap it so a huge
# target - reached via the write path's per-path lock, among others - can't
# exhaust memory; callers that need a slice should use the paginated read.
_RAW_READ_MAX_BYTES = 50 * 1024 * 1024


class _TooLarge(ExecuteResult):
    """A byte-exact read refused for exceeding its cap (a read failure, never "not found")."""


def _new_sentinel(prefix: str) -> str:
    """Per-call separator line for a compound shell probe. 128 random bits make a
    collision with file content negligible; the underscores keep the token outside
    the base64 alphabet, so a sentinel leaking into a sample segment fails base64
    validation instead of decoding into bytes."""
    return f"{prefix}{secrets.token_hex(16)}__"


def _split_segments(output: str, sentinel: str) -> list[str]:
    """Split compound-probe stdout on its sentinel lines. Every producer (``wc``,
    ``base64``, ``cut``) newline-terminates or prints nothing, so the separator is
    always ``sentinel + "\n"`` on its own line; the text after the final sentinel
    is the status segment."""
    return output.split(sentinel + "\n")


def _json_nonstandard_constant(text: str) -> Optional[str]:
    """First NaN/Infinity/-Infinity in ``text`` when it is otherwise valid JSON,
    else None. ``json.loads`` accepts these JavaScript extensions by default."""
    if "NaN" not in text and "Infinity" not in text:
        return None
    found: list[str] = []

    def note_constant(value: str) -> float:
        found.append(value)
        return float("nan")

    try:
        json.loads(_strip_bom(text)[0], parse_constant=note_constant)
    except (ValueError, RecursionError):  # unparseable text has no constant to report
        return None
    return found[0] if found else None


def _refuse_introduced_json_constant(path: str, content: str,
                                     pre_content: Optional[str]) -> Optional[WriteResult]:
    """Refuse a JSON write that INTRODUCES a nonstandard constant (strict JSON
    consumers reject them). A file that already holds one keeps accepting
    unrelated edits, which is why the lenient syntax gate can't do this check."""
    constant = _json_nonstandard_constant(content)
    if constant is None:
        return None
    if pre_content is not None and _json_nonstandard_constant(pre_content) is not None:
        return None
    return WriteResult(error=(
        f"Refusing to write '{path}': candidate content uses {constant}, which is "
        "not valid JSON. The file was NOT created or modified. Use null or a "
        "string instead and retry."))


class Shell:
    """Backend command transport and path/environment primitives shared by FileOps, Linter, and Searcher.

    Linter and Searcher reach the backend through it; Searcher still hands ``shell.env``
    to the native rg spawn env, the macOS ``is_local`` check and the filename-search root keys.
    """

    def __init__(self, terminal_env, cwd: str | None = None):
        self.env = terminal_env
        # Never os.getcwd(): that is the HOST path, absent inside container backends.
        self.init_cwd = (
            cwd
            or getattr(terminal_env, "cwd", None)
            or getattr(getattr(terminal_env, "config", None), "cwd", None)
            or "/"
        )
        # Ordinary executables: bool cache (hits AND misses). rg is special — it has
        # an off-PATH resolver and may be installed mid-session — so only successful
        # rg resolutions are cached (see ``resolve_command``).
        self._command_cache: dict[str, bool] = {}
        self._rg_resolution_cache: dict[str, str] = {}

    @property
    def cwd(self) -> str:
        """Live backend working directory (never cached across commands).

        Outside named SSH machines, ``run`` prefers the LIVE ``env.cwd`` so a terminal ``cd`` is
        picked up immediately; ``init_cwd`` is only a fallback for envs that don't track cwd
        (using it for every call once made patches "succeed" with a plausible diff while
        landing in the wrong directory)."""
        # A shared SSH environment's live cwd may belong to a sibling command.
        if (shell := current_machine_shell.get()) and getattr(self.env, "env_type", None) == "ssh":
            return shell.cwd
        return getattr(self.env, "cwd", None) or self.init_cwd

    @property
    def host_fs(self) -> bool:
        """True iff the backend operates directly on the host filesystem."""

        return env_uses_host_filesystem(self.env)

    def host_mount(self) -> tuple[str, str]:
        """``(host_cwd, container_mount)`` pair for translating mounted host paths."""
        return (
            getattr(self.env, "host_cwd", None) or "",
            getattr(self.env, "host_cwd_mount", None) or "/workspace",
        )

    def native_read_enabled(self) -> bool:
        """Whether ``read_file`` and ``search_files`` may bypass the shell: only POSIX + a backend whose
        files are the host's (``uses_host_filesystem``: the file is on this host, path already native;
        Windows keeps the shell path since the file tools hold Git-Bash-style paths there).
        ``HERMES_NATIVE_FILE_READ=0`` turns the fast path off."""
        flag = os.environ.get("HERMES_NATIVE_FILE_READ", "1").strip().lower()
        if flag in ("0", "false", "no", "off"):
            return False
        return sys.platform != "win32" and self.host_fs

    def native_path(self, path: str) -> str:
        """``path`` resolved the way the shell resolves it: against the live backend cwd."""
        return path if os.path.isabs(path) else os.path.join(self.cwd, path)

    def session_cwd_usable(self) -> tuple[str, bool]:
        """The session's working directory, and whether a child can be started in it: it exists
        and is enterable. A removed worktree or an ``rm -rf`` of the cwd leaves it remembered."""
        cwd = self.cwd
        return cwd, _cwd_usable(cwd)

    def lookup_cwd(self) -> Optional[str]:
        """Where a command whose answer does not depend on the session directory runs (``echo
        $HOME``, ``command -v``, ``rg --version``, ``find``/``stat`` over absolute paths): None,
        the session directory, while it can be entered, so nothing changes for a live session;
        ``/`` once it is gone on a host backend, where the search itself needs no shell and the
        wrapper's failed ``cd`` read as "ripgrep missing" or "path not found". Other backends
        run the search through the wrapper, which reports the missing directory itself."""
        if not self.native_read_enabled():
            return None
        _cwd, usable = self.session_cwd_usable()
        return None if usable else "/"

    def run(
        self,
        command: str,
        cwd: str | None = None,
        timeout: int | None = None,
        stdin_data: str | None = None,
    ) -> ExecuteResult:
        """Run ``command`` on the backend (explicit cwd -> live ``env.cwd`` -> ``init_cwd``).
        ``stdin_data`` is piped (bypasses ARG_MAX).

        A command whose answer does not depend on the session directory passes
        ``cwd=self.lookup_cwd()``; an explicit cwd other than the session's never moves it."""
        kwargs: dict = {}
        if timeout:
            kwargs["timeout"] = timeout
        if stdin_data is not None:
            kwargs["stdin_data"] = stdin_data
        effective_cwd = cwd or self.cwd
        result = self.env.execute(command, cwd=effective_cwd, **kwargs)
        exit_code = result.get("returncode", 0)
        output = result.get("output", "")
        # The command wrapper's own ``builtin cd -- <cwd> || exit 126`` failed: the
        # working directory does not exist on this backend (typically ``terminal.cwd``
        # is a host path and the backend is a container). Name that, or the raw
        # ``cd:`` line reads like a sandbox/mount fault at the requested path.
        cwd_error = ""
        if exit_code == 126 and "cd: " in output:
            env_type = getattr(self.env, "env_type", None)
            hint = (
                "; for container backends use a path inside the container, e.g. /workspace"
                if env_type and _is_container_backend(env_type)
                else ""
            )
            cwd_error = output = (
                f"working directory {effective_cwd!r} does not exist on the active terminal "
                f"backend (check terminal.cwd or the session cwd{hint}). {output.strip()}"
            )
        # A stdin write failure with a clean child exit is still a failure: the
        # child never received the input.
        if result.get("stdin_error") and exit_code == 0:
            exit_code = 1
        return ExecuteResult(stdout=output, exit_code=exit_code, cwd_error=cwd_error)

    def has_command(self, cmd: str, cwd: str | None = None) -> bool:
        """Check if a command exists in the environment (cached); rg goes through
        the resolver so a mid-session install becomes visible. ``cwd``: see ``run``."""
        if cmd == "rg":
            return self.resolve_command(cmd) is not None
        if cmd not in self._command_cache:
            result = self.run(f"command -v {cmd} >/dev/null 2>&1 && echo 'yes'", cwd=cwd)
            if result.cwd_error:  # the probe never ran: no verdict to cache
                return False
            self._command_cache[cmd] = result.stdout.strip() == "yes"
        return self._command_cache[cmd]

    def resolve_command(self, cmd: str) -> Optional[str]:
        """Resolve an executable in the command host's namespace. Ordinary commands
        keep the bool hit/miss cache; rg alone caches successful resolved paths and
        re-probes misses so a mid-session install becomes visible (with off-PATH
        Windows candidates: cargo, scoop, winget)."""
        if cmd != "rg":
            return cmd if self.has_command(cmd) else None
        cached = self._rg_resolution_cache.get(cmd)
        if cached:
            return cached

        # A host search is Hermes's own work, so it runs the pinned ripgrep, never the
        # first rg on the terminal PATH, where the user's tools come first.
        on_host = self.host_fs
        bundled = _bundled_rg() if on_host else None
        packaged = on_host and user_facing.applies() and user_facing.in_package()
        if bundled:
            # Revalidate the writable MSIX copy even in a long-lived shell.
            if not packaged:
                self._rg_resolution_cache[cmd] = bundled
            return bundled
        lookup_cwd = self.lookup_cwd()
        result = self.run("command -v rg 2>/dev/null", cwd=lookup_cwd)
        if result.exit_code == 0 and result.stdout.strip():
            resolved = result.stdout.strip().splitlines()[0]
            if resolved == "yes":  # compatibility with old boolean-probe fakes
                resolved = "rg"
            if packaged:
                # A persistent shell may retain a rejected PM entry on PATH.
                # Allow independent installs, but retry the pinned copy next time.
                candidate = Path(msys_drive_to_windows(resolved))
                if not candidate.is_absolute():
                    return None
                roots = (pm_paths.store_root(), pm_paths.writable_store_root())
                candidate = candidate.resolve()
                if any(candidate.is_relative_to(root.resolve()) for root in roots):
                    return None
                return resolved
            # Only cache a path (not a bare shell function/builtin name like "rg", which an
            # execution host may inject per invocation and remove mid-session). Looked up from
            # "/" because the session directory is gone, a relative PATH entry is also wrong
            # once the session has a directory again. Do not remember it.
            if ("/" in resolved or "\\" in resolved) and (not lookup_cwd or os.path.isabs(resolved)):
                self._rg_resolution_cache[cmd] = resolved
            return resolved
        if _IS_WINDOWS and on_host:
            user_profile = os.environ.get("USERPROFILE") or str(Path.home())
            local_app_data = os.environ.get("LOCALAPPDATA")
            scoop = os.environ.get("SCOOP") or os.path.join(user_profile, "scoop")
            candidates = [
                os.path.join(user_profile, ".cargo", "bin", "rg.exe"),
                os.path.join(scoop, "shims", "rg.exe"),
            ]
            if local_app_data:
                candidates.append(os.path.join(local_app_data, "Microsoft", "WinGet", "Links", "rg.exe"))
            for candidate in candidates:
                if os.path.isfile(candidate):
                    resolved = candidate.replace("\\", "/")
                    if not packaged:
                        self._rg_resolution_cache[cmd] = resolved
                    return resolved
        return None

    def quote(self, arg: str, translate_path: bool = True) -> str:
        """Escape a string for safe use in shell commands.

        On Windows native drive paths (``C:\\Users\\x`` / ``C:/Users/x``)
        and mixed MSYS leftovers (``/c/Users\\x``) are rewritten to the
        Git Bash ``/c/Users/x`` form via ``_bash_safe_path``: bash eats
        backslashes and MSYS otherwise mangles drive paths into the
        ``Directory \\drivers\\etc does not exist`` failure class. Reuses
        the env-layer translator so shell file ops and the terminal ``cd``
        agree on the path form. No-op off Windows and for plain POSIX paths.

        ``translate_path=False`` skips that translation for non-path values
        such as regex patterns. Backslash compensation applies only to the
        local Windows argv transport. Serialized shell text stays literal.
        """

        if translate_path:
            arg = _bash_safe_path(arg)
        elif _IS_WINDOWS and getattr(self.env, "is_local", False):
            arg = arg.replace("\\", "\\\\")
        return "'" + arg.replace("'", "'\"'\"'") + "'"

    def quote_native(self, arg: str) -> str:

        """Quote a path for a NATIVE Windows binary (rg, node, git ...): those don't
        understand the MSYS ``/c/...`` form and Hermes disables MSYS argument
        conversion, so nothing translates it back (→ ``os error 3``). ``C:/Users/x``
        is accepted by every layer. The device running the binary can differ from the gateway."""
        if getattr(self.env, "uses_windows_native_paths", _IS_WINDOWS) and arg:
            arg = msys_drive_to_windows(arg).replace("\\", "/")
        return "'" + arg.replace("'", "'\"'\"'") + "'"

    def expand_path(self, path: str) -> str:
        """Expand ``~`` / ``~user`` via the backend's shell (its HOME, not the
        host's). A host path under the configured workspace mount is rewritten
        to that container path first, so a Windows drive path is readable
        inside Docker. Must run BEFORE shell escaping — ~ doesn't expand in quotes."""
        host_root, container_root = self.host_mount()
        translated = translate_mounted_host_path(path, host_root, container_root)
        if translated:
            return translated
        if not path or not path.startswith("~"):
            return path
        result = self.run("echo $HOME", cwd=self.lookup_cwd())
        if result.exit_code == 0 and result.stdout.strip():
            home = result.stdout.strip()
            if path == "~":
                return home
            if path.startswith("~/"):
                return home + path[1:]
            # ~username: validate and expand ONLY that token, so neither "~; rm -rf /"
            # nor "~user/$(malicious)" reaches the shell.
            rest = path[1:]
            slash_idx = rest.find("/")
            username = rest[:slash_idx] if slash_idx >= 0 else rest
            if username and re.fullmatch(r"[a-zA-Z0-9._-]+", username):
                expand_result = self.run(f"echo ~{username}", cwd=self.lookup_cwd())
                if expand_result.exit_code == 0 and expand_result.stdout.strip():
                    return expand_result.stdout.strip() + path[1 + len(username):]
        return path

    def fenced_read(self, body: str, *more: str) -> tuple[Optional[list[str]], Optional[int], ExecuteResult]:
        """Run BODY, then each of MORE, each in its own sentinel-delimited segment; return (those
        segments, BODY's exit status, reply).

        The transport merges the backend's own stdout with the command's, and every caller here
        decodes a segment into file bytes, so the payload has to be delimited rather than taken to
        be the whole reply: a remote shell announcing ``TERM`` is four base64 characters that would
        otherwise join the payload and decode to ``b"LDL"`` at the head of it. The fence drops noise
        OUTSIDE it only; output emitted while BODY runs (a ``BASH_ENV`` DEBUG hook) lands inside the
        payload, so a caller that writes the bytes back must verify them independently (MORE). The
        status rides in its own trailing segment so a failed BODY is still told apart from an empty
        file. ``(None, None, reply)`` when no fenced reply came back — the command never ran as
        written.
        """
        sentinel = _new_sentinel(_BYTES_SENTINEL_PREFIX)
        mark = f"echo {sentinel}"
        rest = "".join(f"{mark}; {cmd}; " for cmd in more)
        # xtrace off first: a traced ``+ echo <sentinel>`` line is an extra separator, and the
        # traces of the transport commands would land inside the payload segments.
        result = self.run(f"{{ set +x; }} 2>/dev/null; {mark}; {body}; __hb=$?; {rest}{mark}; echo $__hb")
        segments = _split_segments(result.stdout or "", sentinel)
        if len(segments) != len(more) + 3:
            return None, None, result
        try:
            return segments[1:-1], int(_strip_terminal_fence_leaks(segments[-1]).split()[0]), result
        except (IndexError, ValueError):
            return segments[1:-1], None, result


class ShellFileOperations(FileOperations):
    """File operations over any terminal backend exposing ``execute(command, cwd)``
    returning ``{"output": str, "returncode": int}``.

    Composes ``Shell`` (command transport), ``Linter`` (syntax + LSP), and
    ``Searcher`` (rg/grep/find) with zero mixin inheritance.
    """

    def __init__(self, terminal_env, cwd: str | None = None):
        self.env = terminal_env
        self.shell = Shell(terminal_env, cwd)
        self.cwd = self.shell.init_cwd
        self.linter = Linter(self.shell)
        self.searcher = Searcher(self.shell)

    @property
    def _keeps_utf16(self) -> bool:
        """UTF-16 bytes ride stdin as surrogateescape text. A backend whose stdin would damage them
        keeps the old behaviour: ``write_file`` converts the file to UTF-8 and patches do not match."""
        return getattr(self.env, "stdin_carries_bytes", True)

    def _decode_utf16(self, data: bytes) -> Optional[tuple[str, str]]:
        return _decode_utf16_bom(data) if self._keeps_utf16 else None

    @property
    def _command_cache(self) -> dict[str, bool]:
        return self.shell._command_cache

    def _exec(self, command: str, cwd: str | None = None, timeout: int | None = None,
              stdin_data: str | None = None) -> ExecuteResult:
        return self.shell.run(command, cwd=cwd, timeout=timeout, stdin_data=stdin_data)

    def _has_command(self, cmd: str, cwd: str | None = None) -> bool:
        return self.shell.has_command(cmd, cwd=cwd)

    def _cat(self, path: str) -> ExecuteResult:
        """``cat`` the file with stderr silenced (missing file → non-zero exit)."""
        return self.shell.run(f"cat {self.shell.quote(path)} 2>/dev/null")

    def _head(self, path: str, nbytes: int) -> ExecuteResult:
        return self.shell.run(f"head -c {nbytes} {self.shell.quote(path)} 2>/dev/null")

    def _fenced_read(self, body: str, *more: str) -> tuple[Optional[list[str]], Optional[int], ExecuteResult]:
        return self.shell.fenced_read(body, *more)

    @staticmethod
    def _matches_size(data: bytes, size_segment: str) -> bool:
        """Whether DATA is exactly as long as the file's own ``wc -c``. Noise inside the payload
        only ever ADDS text, and any addition that still decodes adds bytes, so equal length is
        the check; noise in the size segment breaks its single-integer shape instead."""
        tokens = _strip_terminal_fence_leaks(size_segment).split()
        return len(tokens) == 1 and tokens[0].isdigit() and int(tokens[0]) == len(data)

    def _sample_file_bytes(self, path: str, length: int = 1000):
        """First ``length`` raw bytes, base64-wrapped so they survive the terminal
        transport (which decodes stdout with ``errors="replace"`` and manufactures
        U+FFFD for every undecodable byte, including a multibyte char cut in half
        by ``head -c``). None when no clean base64 came back (no ``base64`` binary);
        callers then fall back to the text heuristic.

        Wrapping the sample in base64 lets the original bytes survive the transport, so binary detection can
        happen at the byte layer where it is well-defined (#80308 and friends). Fenced like the
        byte-exact read below: this sample is the binary-admission gate in FRONT of that read, so
        backend noise decoded into it decides whether a file is editable at all.
        """
        segments, read_rc, _ = self._fenced_read(
            f"head -c {length} {self._escape_shell_arg(path)} 2>/dev/null | base64")
        if segments is None or read_rc != 0:
            return None
        return self._decode_base64_sample(segments[0])

    def _read_exact_bytes(self, path: str, max_bytes: Optional[int] = None,
                          ) -> tuple[Optional[bytes], Optional[ExecuteResult]]:
        """The file's bytes exactly, for the edit paths that write back every line they did not touch.

        The text transport cannot carry them: it decodes with errors="replace", so a byte UTF-8 cannot
        decode comes back as U+FFFD and the edit then persists it. A native read on the local POSIX host,
        else base64 over the transport; ``(None, result)`` hands back the failed shell read for the
        caller's message. Only a regular file gets a native open (a FIFO would block this thread); the
        rest take the shell path and its timeout, as before. Past *max_bytes* the read is refused, and
        the native read stops one byte after it, so a file that grew past its size probe never lands
        in memory whole."""
        too_large = None if max_bytes is None else _TooLarge(
            stdout=f"{path}: file is too large (over {max_bytes:,} bytes); read a range with offset/limit",
            exit_code=1)
        if self._native_read_enabled():
            import stat as _stat
            full = path if os.path.isabs(path) else os.path.join(
                self.shell.cwd, path)
            try:
                # One lookup, not two: a stat-then-open pair can have the path swapped for a FIFO in
                # between, and that open blocks this thread forever (no backend timeout covers it).
                # O_NONBLOCK returns a descriptor for a FIFO instead of waiting, and fstat judges THAT
                # descriptor, so a non-regular file is rejected rather than read.
                fd = os.open(full, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
                try:
                    if _stat.S_ISREG(os.fstat(fd).st_mode):
                        with open(fd, "rb", closefd=False) as fh:
                            data = fh.read() if max_bytes is None else fh.read(max_bytes + 1)
                        return (None, too_large) if max_bytes is not None and len(data) > max_bytes else (data, None)
                finally:
                    os.close(fd)
            except OSError:
                pass  # missing/unreadable/would-block: the shell read below reports it the usual way
        return self._read_exact_shell(path, max_bytes, too_large)

    def _read_exact_shell(self, path: str, max_bytes: int | None, too_large: _TooLarge | None,
                          ) -> tuple[bytes | None, ExecuteResult | None]:
        # Fenced like the compound read probe, and for the same reason: a backend whose merged
        # stdout carries login-shell noise (a remote shell announcing TERM, a banner) would
        # otherwise have it whitespace-joined onto the payload and decoded INTO the file's bytes,
        # which the edit paths then write back. The file's own byte count travels beside it: output
        # INSIDE the fence decodes too, so only a read that matches it is ever handed to a writer.
        arg = self._escape_shell_arg(path)
        # ``head -c`` bounds the transfer itself, so a stale size probe cannot pull the whole file.
        # A capped backend continues from the first full chunk. _bounded reads one past its limit.
        chunk = getattr(type(self.env), "exact_read_chunk_bytes", None)
        first_limit = chunk - 1 if chunk and (max_bytes is None or chunk <= max_bytes) else max_bytes
        segments, read_rc, result = self._fenced_read(
            self._regular_only(arg, self._bounded("base64", arg, first_limit)), f"[ -f {arg} ] && wc -c < {arg}")
        garbled = ExecuteResult(stdout=f"{path}: the backend returned a garbled byte-exact read", exit_code=1)
        if segments is None:
            # No fenced reply: the command never ran as written (a wrapper ``cd`` failed, the backend
            # refused it). Hand the backend's own text back so the caller reports what it said.
            return None, result if result.exit_code != 0 else garbled
        if read_rc is None:
            return None, garbled
        if read_rc == 127:  # no base64 on this backend (busybox, distroless): try the hex transport
            data, failed = self._read_exact_bytes_hex(path, max_bytes)
            return (None, too_large) if isinstance(failed, _TooLarge) else (data, failed)
        payload, size = segments
        if read_rc != 0:
            # stderr is merged into the fenced segment, so that segment holds base64's own diagnostic
            # ("No such file or directory", "Permission denied"): keep it for the caller's message.
            return None, self._failed_read(path, payload, read_rc)
        data = self._decode_base64_sample(payload)
        if data is not None and max_bytes is not None and len(data) > max_bytes:
            return None, too_large  # before the size match: a capped read is shorter than wc -c
        if data is not None and len(data) == chunk and size.strip().isdecimal():
            total = int(size.strip())
            if max_bytes is not None and total > max_bytes:
                return None, too_large
            if total > len(data):
                try:
                    return self.env.fetch_file_chunks(path, total, data), None
                except FileFetchError as exc:
                    return None, ExecuteResult(stdout=str(exc), exit_code=1)
        if data is None or not self._matches_size(data, size):  # stray output: refuse, never echo it back
            return None, garbled
        return data, None

    @staticmethod
    def _bounded(encoder: str, arg: str, max_bytes: Optional[int]) -> str:
        """*encoder* over the file at *arg*, behind ``head -c`` one byte past *max_bytes* when there is a cap.
        The redirect wraps the whole pipeline so a failed open still sets the read's exit status."""
        return f"{encoder} < {arg}" if max_bytes is None else f"{{ head -c {max_bytes + 1} | {encoder}; }} < {arg}"

    @staticmethod
    def _regular_only(arg: str, read_cmd: str) -> str:
        """READ_CMD unless ARG exists as a non-regular file: ``< fifo`` blocks until the exec timeout
        (a writer-less FIFO held patch for the full 180 s), so that case echoes the not-regular
        sentinel and fails at once. A stat, so it costs no extra round trip on any backend."""
        return f"if [ -e {arg} ] && [ ! -f {arg} ]; then echo {NOT_REGULAR_SENTINEL}; false; else {read_cmd}; fi"

    @classmethod
    def _failed_read(cls, path: str, payload: str, read_rc: int) -> ExecuteResult:
        """The backend's own diagnostic for a read that ran and failed, else a bare exit status."""
        text = _strip_terminal_fence_leaks(payload).strip()
        if text == NOT_REGULAR_SENTINEL:
            text = cls._not_regular_error(path).error
        return ExecuteResult(stdout=text or f"{path}: exit {read_rc}", exit_code=read_rc)

    def _read_exact_bytes_hex(self, path: str, max_bytes: Optional[int] = None,
                              ) -> tuple[Optional[bytes], Optional[ExecuteResult]]:
        """``od`` fallback for a backend without ``base64``, fenced the same way.

        ``read_file_raw`` is the edit paths' source read AND, through ``_apply_add``, their
        existence check, so a transport that simply is not installed must not read as "no such
        file" — that clobbers the file the Add was refusing to overwrite. ``od`` is POSIX and
        present in busybox; when it is missing too the caller gets a transport error, never a
        not-found."""
        arg = self._escape_shell_arg(path)
        segments, read_rc, result = self._fenced_read(
            self._regular_only(arg, self._bounded("od -An -v -tx1", arg, max_bytes)), f"[ -f {arg} ] && wc -c < {arg}")
        unavailable = ExecuteResult(
            stdout=f"{path}: this backend has neither base64 nor od, so a byte-exact read is unavailable",
            exit_code=1)
        if segments is None:
            return None, result if result.exit_code != 0 else unavailable
        if read_rc is None or read_rc == 127:
            return None, unavailable
        payload, size = segments
        if read_rc != 0:
            return None, self._failed_read(path, payload, read_rc)
        try:
            data = bytes.fromhex("".join(_strip_terminal_fence_leaks(payload).split()))
        except ValueError:
            data = None
        if data is not None and max_bytes is not None and len(data) > max_bytes:
            return None, _TooLarge(exit_code=1)
        if data is None or not self._matches_size(data, size):
            return None, ExecuteResult(stdout=f"{path}: the backend returned a garbled byte-exact read",
                                       exit_code=1)
        return data, None

    @staticmethod
    def _decode_base64_sample(text: str) -> Optional[bytes]:
        """Decode one ``base64`` transport reply (a ``head -c N`` sample or a whole file). Whitespace-joins
        the whole text first (``base64`` wraps at 76 columns), so callers hand over exactly one
        segment; anything else fails validation → None."""
        encoded = "".join(_strip_terminal_fence_leaks(text).split())
        if not encoded:
            return b""
        if not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", encoded):
            return None
        try:
            return base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            return None

    @staticmethod
    def _is_likely_binary_bytes(sample: bytes) -> bool:
        """Byte-layer binary detection: text iff valid UTF-8, allowing one incomplete
        multibyte sequence at the very end (artifact of the byte-boundary cut).
        NUL bytes or mid-stream invalid UTF-8 stay read-only so a read→edit→write
        round-trip never rewrites undecodable bytes as U+FFFD; a file that
        legitimately CONTAINS U+FFFD is valid UTF-8 and reads as text.

        See #80308.
        """
        if not sample:
            return False
        if b"\x00" in sample:
            return True
        # 0xFF/0xFE never occur in UTF-8, so a UTF-16 BOM is never a boundary cut
        # (a BOM-only file would otherwise read as one line of U+FFFD).
        if sample[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return True
        try:
            sample.decode("utf-8")
            return False
        except UnicodeDecodeError as exc:
            # UTF-8 sequences are at most 4 bytes: an error starting in the
            # last 3 bytes with a clean prefix is a boundary cut, not binary.
            if exc.start >= len(sample) - 3:
                try:
                    sample[: exc.start].decode("utf-8")
                    return False
                except UnicodeDecodeError:
                    pass
            return True

    @classmethod
    def _is_binary_sample(cls, path: str, sample: bytes) -> bool:
        return has_binary_extension(path) or is_columnar_data(path, sample) or cls._is_likely_binary_bytes(sample)

    def _is_likely_binary(self, path: str, content_sample: str | None = None) -> bool:
        """Legacy text-layer binary check: extension, else >30% non-printable chars."""
        if has_binary_extension(path):
            return True
        if content_sample:
            # Undecodable bytes arrive as U+FFFD ("printable", so the ratio misses
            # them); treat as binary so a round-trip can't write back mojibake.
            if "\ufffd" in content_sample[:1000]:
                return True
            non_printable = sum(1 for c in content_sample[:1000] if ord(c) < 32 and c not in '\n\r\t')
            return non_printable / min(len(content_sample), 1000) > 0.30
        return False

    def _is_image(self, path: str) -> bool:
        return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS

    def _add_line_numbers(self, content: str, start_line: int = 1) -> str:
        return ShellFileOperations._numbered_page(content, start_line)[0]

    @staticmethod
    def _numbered_page(content: str, start_line: int, cut_lines: Optional[dict[int, str]] = None) -> tuple[str, bool]:
        """Prefix each line with a compact ``<n>|`` gutter, clamping long lines. Not
        fixed-width: padding cost ~16% more tokens per line for no accuracy gain in
        A/B, while dropping numbers regressed line-referencing."""
        # A trailing newline terminates the final line — it does not start a new,
        # empty one. Splitting without dropping it rendered a phantom "<N+1>|"
        # gutter line on every newline-terminated file (`cat -n` semantics).
        # Exactly ONE terminator is dropped, so a genuinely selected trailing
        # blank line in a page keeps its own number.
        lines = content.removesuffix('\n').split('\n')
        return ShellFileOperations._number_lines(lines, start_line, cut_lines)

    @staticmethod
    def _number_lines(lines: list[str], start_line: int,
                      cut_lines: Optional[dict[int, str]] = None) -> tuple[str, bool]:
        """Number a private page list in place, retaining even the last selected blank row. *cut_lines*
        collects what followed each clamped line, so the caller can find a secret the clamp split."""
        max_line_length = _results.get_max_line_length()
        truncated = False
        for index, line in enumerate(lines):
            if len(line) > max_line_length:
                if cut_lines is not None:
                    cut_lines[index + start_line] = line[max_line_length:max_line_length + CONTEXT_CHARS]
                line = line[:max_line_length] + CUT_LINE_MARK
                truncated = True
            lines[index] = f"{index + start_line}|{line}"
        return '\n'.join(lines), truncated

    def _expand_path(self, path: str) -> str:
        return self.shell.expand_path(path)

    def _escape_shell_arg(self, arg: str, translate_path: bool = True) -> str:
        return self.shell.quote(arg, translate_path=translate_path)

    def _escape_native_tool_arg(self, arg: str) -> str:
        return self.shell.quote_native(arg)

    def _atomic_write(self, path: str, content: str) -> ExecuteResult:
        """Write ``content`` atomically: stdin → temp file in the SAME directory →
        ``mv -f`` (same-FS rename; cross-device ``mv`` is copy+unlink, NOT atomic).
        ``mkdir -p`` folded in. Exit 0 = swap happened; non-zero = original intact.

        Symlink targets are resolved first (replacing the link would orphan the
        target) and the temp dir recomputed from the RESOLVED target. Existing
        target: mode copied via ``stat`` (GNU ``-c%a`` / BSD ``-f%Lp``) + ``chmod``
        (``chmod --reference`` is GNU-only). New target: ``chmod "=rw"`` AFTER cat
        gives umask-default perms instead of mktemp's 0600 — not ``$(umask)``
        arithmetic (zsh parses leading-zero constants as decimal), quoted so zsh
        doesn't =word-expand. ``trap ... EXIT`` removes the temp on every failure.
        The local POSIX backend does the same in-process (``tools.builtin.files.native``).
        """
        if self._native_read_enabled():
            error = _native_io.atomic_write(self._native_path(path), content.encode("utf-8", "surrogateescape"))
            return ExecuteResult(stdout=error or "", exit_code=1 if error else 0)
        size = len(content.encode("utf-8", "surrogateescape"))
        q_path = self._escape_shell_arg(path)
        q_parent = self._escape_shell_arg(os.path.dirname(path) or ".")
        tmpl = self._escape_shell_arg(".hermes-tmp.XXXXXX")
        script = (
            "set -e; "
            # One shell script, fully quoted. Notes: - `mkdir -p "$d"` is folded in here so the parent
            # directory is created in the same subprocess that writes the temp file — saves one entire
            # subprocess spawn vs. a separate mkdir call. - `mktemp` lands the temp in the target's own dir
            # (-p) so `mv` is same-FS atomic; we fall back to a PID-stamped name if the backend lacks mktemp
            # (rare; busybox/macOS/Linux all ship it). - `chmod --reference` is GNU-only, so we read the
            # octal mode with `stat` (GNU `-c%a` or BSD `-f%Lp`) and `chmod` it explicitly; silent
            # best-effort — a perms-copy failure must not abort the write (the file then lands at mktemp's
            # 0600, same as pre-fix). - brand-new targets get `chmod "=rw"` — the POSIX who-less symbolic
            # form, which sets rw minus the process umask (e.g. 0644 under umask 022) instead of mktemp's
            # hardcoded 0600 (#70856). Deliberately NOT shell arithmetic on `$(umask)`: zsh (reachable via
            # _find_bash's $SHELL fallback) parses leading-zero constants as decimal and silently computes a
            # garbage mode, while `chmod "=rw"` is spec-identical in bash/dash/ash/zsh and degrades to 0600
            # (pre-fix behavior) if an exotic chmod rejects it. - `trap ... EXIT` guarantees the temp is
            # removed on every error path (cat failure, mv failure, signal) but NOT after a successful mv
            # (the temp no longer exists by then). - we `cat >` the temp, then `mv -f` it over the target.
            f"d={q_parent}; t={q_path}; "
            'if [ -L "$t" ]; then '
            'rt="$(readlink -f "$t" 2>/dev/null || realpath "$t" 2>/dev/null || true)"; '
            '[ -n "$rt" ] && { t="$rt"; d="$(dirname "$t")"; }; '
            "fi; "
            # `mv tmp dir` would move the temp INTO the directory and exit 0: a success-shaped no-write.
            f'[ -d "$t" ] && {{ printf "%s" "$t {_native_io.DIRECTORY_TARGET_ERROR}"; exit 1; }}; '
            'mkdir -p "$d"; '
            'tmp="$(mktemp -p "$d" ' + tmpl + ' 2>/dev/null '
            '|| mktemp "$d/.hermes-tmp.$$.XXXXXX" 2>/dev/null '
            '|| { tmp="$d/.hermes-tmp.$$"; : > "$tmp" && echo "$tmp"; })"; '
            '[ -n "$tmp" ] || { echo "atomic write: could not create temp file" >&2; exit 1; }; '
            "trap 'rm -f \"$tmp\"' EXIT; "
            'if [ -e "$t" ]; then '
            'm="$(stat -c%a "$t" 2>/dev/null || stat -f%Lp "$t" 2>/dev/null || true)"; '
            '[ -n "$m" ] && chmod "$m" "$tmp" 2>/dev/null || true; '
            "fi; "
            'cat > "$tmp"; '
            # A dropped connection looks like the end of the content to `cat`: swap only the whole of it.
            f'[ "$(wc -c < "$tmp")" -eq {size} ] '
            '|| { echo "only part of the content arrived; the file was not changed" >&2; exit 1; }; '
            # new file: umask-default perms instead of mktemp's 0600 (#70856). Runs AFTER cat so a
            # write-masking umask can't EACCES the stream; quoted "=rw" so zsh doesn't =word-expand it.
            'if [ ! -e "$t" ]; then chmod "=rw" "$tmp" 2>/dev/null || true; fi; '
            'mv -f "$tmp" "$t"; '
            "trap - EXIT")
        return self._exec(script, stdin_data=content)

    def _file_has_bom(self, path: str, pre_content: Optional[str] = None) -> bool:
        """Whether the on-disk file starts with a UTF-8 BOM. ALWAYS probes disk:
        ``pre_content`` usually comes from ``read_file_raw``, which strips BOMs, so
        trusting it would silently drop the marker on rewrite. Missing → False."""
        head_result = self._head(path, 3)
        return head_result.exit_code == 0 and _has_bom(head_result.stdout)

    def _unified_diff(self, old_content: str, new_content: str, filename: str) -> str:
        return ''.join(difflib.unified_diff(
            old_content.splitlines(keepends=True), new_content.splitlines(keepends=True),
            fromfile=f"a/{filename}", tofile=f"b/{filename}"))

    # --- READ ---------------------------------------------------------------

    @staticmethod
    def _not_regular_error(path: str) -> ReadResult:
        """Error for a path that exists but would block if read."""
        return ReadResult(_not_regular=True, error=(
            f"Cannot read '{path}': not a regular file (directory, dangling symlink, "
            "FIFO, socket, or device). Reading it could block indefinitely."))

    def _probe_regular_file(self, path: str) -> tuple[int, str]:
        """Byte size of a REGULAR file: ``(file_size, status)`` with status ``"ok"``,
        ``"missing"``, ``"not_regular"``, ``"bad_size"`` (unparseable ``wc``),
        ``"env_unavailable"``, or the named working-directory error when the exec
        wrapper itself failed (``_env_unavailable_error`` surfaces it verbatim).
        ``wc -c <`` on a writer-less FIFO/socket//dev/zero blocks forever and a
        name-based blocklist can't cover a FIFO (a file TYPE at any path); ``[ -f ]``
        is a stat (symlinks followed) so it answers without touching content. A dangling
        symlink is ``not_regular``, never ``missing``: the entry exists, and a writer
        told the path is free would follow the link and create its target."""
        arg = self._escape_shell_arg(path)
        # A missing path ECHOES its sentinel: a non-zero exit with no sentinel means the shell itself did
        # not run (container still starting, removed out-of-band, transport down) — not a missing file.
        # Reporting that as "File not found" made the model trust a false negative for the whole session.
        stat_result = self._exec(
            f"if [ -f {arg} ]; then wc -c < {arg} 2>/dev/null; "
            f"elif [ -e {arg} ] || [ -L {arg} ]; then echo {NOT_REGULAR_SENTINEL}; "
            f"else echo {MISSING_SENTINEL}; fi")
        stat_output = _strip_terminal_fence_leaks(stat_result.stdout).strip()
        if stat_output == MISSING_SENTINEL:
            return 0, "missing"
        if stat_output == NOT_REGULAR_SENTINEL:
            return 0, "not_regular"
        if stat_result.exit_code != 0:
            return 0, stat_result.cwd_error or "env_unavailable"
        try:
            return int(stat_output), "ok"
        except ValueError:
            return 0, "bad_size"

    def _env_unavailable_error(self, path: str, status: str = "env_unavailable") -> ReadResult:
        if status != "env_unavailable":
            return ReadResult(error=status)
        return ReadResult(error=(f"Terminal environment unavailable: could not stat {path} "
                                 "(the sandbox may still be starting or was removed). Retry shortly."))

    def _detect_binary(self, path: str) -> tuple[bool, Optional[bytes]]:
        """``(is_binary, sample_bytes)`` — byte-layer detection when the transport
        allows (base64 sample), else the legacy text heuristic (sample is None)."""
        sample_bytes = self._sample_file_bytes(path)
        if sample_bytes is not None:
            return self._is_binary_sample(path, sample_bytes), sample_bytes
        sample_output = _strip_terminal_fence_leaks(self._head(path, 1000).stdout)
        return self._is_likely_binary(path, sample_output), None

    # UTF-16 rescue: trust a BOM first, then zero-byte PARITY (not density, so
    # mixed Latin/CJK still detects): zeros at odd indices → UTF-16 LE, at even
    # → BE; both parities or a single zero → real binary. Legacy 8-bit
    # encodings (GBK, Big5) are never guessed — a wrong silent guess is worse
    # than a clear refusal.
    # UTF-16 rescue constants (ported from MoonshotAI/kimi-code#2647, detection derived from VS Code's
    # encoding sniffer): sample the leading bytes; trust a BOM first, then a zero-byte parity heuristic —
    # zeros clustering at odd indices mean UTF-16 LE (`0xAA 0x00`), at even indices UTF-16 BE (`0x00 0xAA`).
    _UTF16_MAX_BYTES = 10 * 1024 * 1024
    _UTF16_SAMPLE_BYTES = 512

    def _python_interpreter_cmd(self) -> str:
        """Return a shell-safe Python interpreter for the terminal backend.

        On the local backend ``sys.executable`` is always a working
        interpreter — and on Windows it dodges the Microsoft Store
        ``python``/``python3`` alias stub (exit 49, "Python was not
        found") that otherwise breaks inline ``-c`` snippets. Remote
        backends (docker/ssh/...) don't have the agent's interpreter, so
        they fall back to ``python3`` on their own PATH (the ``python``
        fallback is handled at the call site).
        """
        if self.shell.host_fs:
            return self.shell.quote(sys.executable)
        return "python3"

    def _exec_python_snippet(self, snippet: str, py: str | None = None) -> ExecuteResult:
        """Run a Python ``snippet`` in the terminal backend's interpreter.

        Base64-encodes the snippet so it survives every shell/quoting layer
        as pure ASCII: Windows ``subprocess`` list-arg quoting and ``bash``
        double-quote processing both eat backslashes, which otherwise
        corrupts Windows paths (``C:\\Users\\x``) and byte literals
        (``b'\\xfe\\xff'``) embedded in a ``-c`` program. ``exec`` decodes
        and runs it unchanged.
        """
        encoded = base64.b64encode(snippet.encode("utf-8")).decode("ascii")
        if py is None:
            py = self._python_interpreter_cmd()
        return self._exec(
            f"{py} -c \"import base64; exec(base64.b64decode('{encoded}').decode())\""
        )

    def _try_read_utf16(self, path: str, offset: int, limit: int,
                        file_size: Optional[int]) -> Optional[ReadResult]:
        """Read ``path`` as UTF-16 transcoded to UTF-8, or None (caller falls back
        to the binary-file error). Skips known-binary extensions and files over
        10 MiB. ``path`` must already be expanded."""
        if has_binary_extension(path) or (file_size is not None and file_size > self._UTF16_MAX_BYTES):
            return None
        snippet = read_page_snippet(
            path, offset, limit, max_bytes=self._UTF16_MAX_BYTES, sample_bytes=self._UTF16_SAMPLE_BYTES)
        result = self._exec_python_snippet(snippet)
        if result.exit_code != 0 and "python3" in (result.stdout or ""):
            result = self._exec_python_snippet(snippet, py="python")

        stdout = _strip_terminal_fence_leaks(result.stdout or "")
        marker = stdout.find("HERMES_UTF16:OK")
        if result.exit_code != 0 or marker < 0:
            return None
        payload = stdout[marker + len("HERMES_UTF16:OK"):].strip()
        try:
            data = json.loads(payload.split("\n", 1)[0] if "\n" in payload else payload)
            page_lines = [str(line) for line in data["lines"]]
            total_lines = int(data["total_lines"])
            encoding = str(data.get("encoding", "utf-16"))
            has_bom = bool(data.get("bom"))
        except (ValueError, KeyError, TypeError):
            return None
        if total_lines == 0:  # only a BOM: report it like the UTF-8 empty file
            return ReadResult(content="", total_lines=0, file_size=file_size,
                              hint=f"File is empty (only a {encoding.upper()} byte-order mark).")
        end_line = offset + limit - 1
        truncated = total_lines > end_line
        if not self._keeps_utf16:
            edits = "On this backend patch cannot edit it and write_file would re-encode it as UTF-8."
        elif has_bom:
            edits = "Text edits via patch/write_file keep the file UTF-16 with its byte-order mark."
        else:
            edits = "No byte-order mark, so text edits via patch/write_file would re-encode as UTF-8."
        hint_parts = [f"Transcoded from {encoding.upper()} to UTF-8 for display. {edits}"]
        if offset > total_lines:
            hint_parts.insert(0, past_eof_note(offset, total_lines))
        if truncated:
            hint_parts.append(
                f"Use offset={end_line + 1} to continue reading "
                f"(showing {offset}-{end_line} of {total_lines} lines)")
        cut_lines: dict[int, str] = {}
        numbered, truncated_lines = self._number_lines(page_lines, offset, cut_lines)
        return PageResult(
            _cut_lines=cut_lines,
            content=numbered, total_lines=total_lines,
            file_size=file_size, truncated=truncated, hint=" ".join(hint_parts),
            truncated_lines=True if truncated_lines else None)

    def read_file(self, path: str, offset: int = 1, limit: int = 2000) -> ReadResult:
        """Read a file with pagination, binary detection, and line numbers.

        ``offset`` is 1-indexed; ``limit`` is clamped by ``normalize_read_pagination``.
        One shell round-trip answers every question the read needs (existence, size,
        binary sample, page, line count, trailing newline; see ``_read_probe_cmd``).
        An unparseable reply falls back to ``_read_file_sequential`` (one probe per
        question), so an exotic shell can never do worse than before. On a local
        POSIX environment the read never touches the shell (``_read_file_native``).
        """
        path = self._expand_path(path)  # before shell escaping: ~ doesn't expand in quotes
        offset, limit = normalize_read_pagination(offset, limit)

        if self._native_read_enabled():
            return self._read_file_native(path, offset, limit)

        # Images / known-binary extensions never inline content; the sequential
        # path stops at the probes for them, so don't stream their bytes.
        if self._is_image(path) or has_binary_extension(path):
            return self._read_file_sequential(path, offset, limit)

        from tools.results import get_max_line_length
        line_clamp_bytes = 4 * get_max_line_length() + 1 + CONTEXT_CHARS
        end_line = offset + limit - 1
        sentinel = _new_sentinel(_READ_SENTINEL_PREFIX)
        probe = self._exec(self._read_probe_cmd(path, offset, end_line, line_clamp_bytes, sentinel))
        output = probe.stdout or ""

        if sentinel not in output:
            # Single-line replies: the path is missing or not a regular file.
            marker = _strip_terminal_fence_leaks(output).strip()
            if marker == MISSING_SENTINEL:
                return self._read_file_missing(path, offset, limit)
            if marker == NOT_REGULAR_SENTINEL:
                return self._not_regular_error(path)
            logger.debug(
                "read_file: compound probe reply for %s has no sentinel "
                "(exit %s, %d chars); falling back to sequential probes",
                path, probe.exit_code, len(output))
            return self._read_file_sequential(path, offset, limit)

        segments = _split_segments(output, sentinel)
        if probe.exit_code != 0 or len(segments) != 6:
            logger.debug(
                "read_file: compound probe for %s returned exit %s with %d "
                "segments (want 6); falling back to sequential probes",
                path, probe.exit_code, len(segments))
            return self._read_file_sequential(path, offset, limit)
        size_seg, sample_seg, page_seg, wc_seg, tail_seg, status_seg = segments

        status = _strip_terminal_fence_leaks(status_seg).split()
        try:
            sample_rc, read_rc = int(status[0]), int(status[1])
            cut_adds_newline = self._newline_flag(status[2]) if len(status) > 2 else True
        except (IndexError, ValueError):
            logger.debug(
                "read_file: compound probe for %s has unparseable status %r; "
                "falling back to sequential probes", path, status_seg[-40:])
            return self._read_file_sequential(path, offset, limit)

        try:
            file_size = int(_strip_terminal_fence_leaks(size_seg).strip())
            total_lines = int(_strip_terminal_fence_leaks(wc_seg).strip())
        except ValueError:
            # A lost answer is not an answer of 0: a busy remote host can drop one probe of the reply.
            logger.debug(
                "read_file: compound probe for %s has unparseable size %r or line count %r; "
                "falling back to sequential probes", path, size_seg[-40:], wc_seg[-40:])
            return self._read_file_sequential(path, offset, limit)

        # Byte-layer binary detection when base64 was available, else the legacy
        # text heuristic over a plain sample (one extra round-trip, shells without base64).
        sample_bytes = self._decode_base64_sample(sample_seg) if sample_rc == 0 else None
        if sample_bytes is not None:
            is_binary = self._is_binary_sample(path, sample_bytes)
        else:
            logger.debug(
                "read_file: no usable base64 sample for %s (base64 exit %s); "
                "paying one extra round-trip for the text heuristic", path, sample_rc)
            sample_output = _strip_terminal_fence_leaks(self._head(path, 1000).stdout)
            is_binary = self._is_likely_binary(path, sample_output)
        if is_binary:
            return self._read_binary_file(path, offset, limit, file_size, sample_bytes)

        if read_rc != 0:
            return ReadResult(error=f"Failed to read file: {_strip_terminal_fence_leaks(page_seg)}")
        file_ends_with_newline = self._newline_flag(tail_seg)
        lost_tail = file_ends_with_newline is None and total_lines <= end_line and (
            file_size or total_lines or page_seg)
        if lost_tail or self._page_is_short(
                page_seg, offset, end_line, self._line_count(total_lines, file_size, file_ends_with_newline),
                file_ends_with_newline, cut_adds_newline):
            logger.debug("read_file: compound probe for %s returned %d of its page's lines; "
                         "falling back to sequential probes", path, page_seg.count("\n"))
            return self._read_file_sequential(path, offset, limit)
        return self._assemble_read_result(
            page_seg, offset=offset, end_line=end_line, total_lines=total_lines,
            file_size=file_size, file_ends_with_newline=file_ends_with_newline)

    def _native_read_enabled(self) -> bool:
        return self.shell.native_read_enabled()

    def _native_path(self, path: str) -> str:
        return self.shell.native_path(path)

    @staticmethod
    def _page_stat(fh, path_stat, tail):
        # Ordinary reads stream to EOF. Only tails need a boundary tied to the open handle.
        return path_stat if tail is None else os.fstat(fh.fileno())

    def _native_binary_page(self, path, sample, offset, limit, file_size, tail):
        if not self._is_binary_sample(path, sample):
            return None
        if tail is not None:  # Non-text tails use the ordinary counted path.
            return ReadResult(is_binary=True)
        return self._read_binary_file(path, offset, limit, file_size, sample)

    def read_tail(self, path: str, lines: int, limit: int) -> tuple[int, ReadResult]:
        """Read a bounded native tail when possible, otherwise count and settle as on remote shells."""
        if self._native_read_enabled():
            result = self._read_file_native(self._expand_path(path), 1, limit, tail=lines)
            if result._tail_offset is not None:
                return result._tail_offset, result
        offset = tail_offset(self, path, lines, 1)
        return settle_tail(self, path, lines, offset, limit, self.read_file(path, offset, limit))

    def _read_file_native(self, path: str, offset: int, limit: int, tail: Optional[int] = None) -> ReadResult:
        """``read_file`` without a shell — same contract as the shell path, byte for
        byte. ``os.stat`` is the ``[ -f ]`` guard (a stat, never an open, so FIFOs and
        devices are refused before anything touches them); the first 1000 bytes drive
        the byte-layer binary check; the page is produced exactly as
        ``sed -n 'a,bp' | cut -b1-N`` prints it (each line clamped to N bytes and
        newline-terminated) then decoded with errors="replace" like the transport.
        One chunked pass counts lines and collects the page, so neither the file nor
        a pathological line is ever held whole. ``path`` is already expanded; any
        unexpected OSError hands over to the shell path. ``tail`` replaces ``offset`` with
        the last N lines of the bytes present at open; a result without ``_tail_offset``
        means that tail could not be read here."""
        import stat as _stat

        full = path if os.path.isabs(path) else os.path.join(
            self.shell.cwd, path)
        try:
            st = os.stat(full)
        except (FileNotFoundError, NotADirectoryError):
            if os.path.islink(full):  # dangling: an entry, not an absent path (``_probe_regular_file``)
                return self._not_regular_error(path)
            return self._read_file_missing(path, offset, limit)
        except OSError:
            return self._read_file_sequential(path, offset, limit)
        if not _stat.S_ISREG(st.st_mode):
            return self._not_regular_error(path)
        file_size = st.st_size
        if self._is_image(path):
            return self._image_redirect_result(file_size)

        from tools.results import get_max_line_length
        clamp = 4 * get_max_line_length() + 1 + CONTEXT_CHARS
        end_line = offset + limit - 1

        page: list[bytes] = []
        total_lines = 0
        lineno = 1              # the line currently being scanned
        kept = bytearray()      # first ``clamp`` bytes of that line
        have_partial = False    # that line has bytes but no newline yet
        last_byte = b""
        digest = hashlib.sha256()
        try:
            with open(full, "rb") as fh:
                sample = fh.read(1000)
                st = self._page_stat(fh, st, tail)
                file_size = st.st_size
                binary = self._native_binary_page(path, sample, offset, limit, file_size, tail)
                if binary is not None:
                    return binary
                for prefix, chunk in page_chunks(fh, file_size, tail, sample):
                    digest.update(chunk)
                    last_byte = chunk[-1:]
                    if prefix:
                        total_lines += chunk.count(b"\n")
                        lineno = total_lines + 1
                        offset, end_line = lineno, lineno + limit - 1
                        continue
                    pos, n = 0, len(chunk)
                    if cnt := skip_dense_prefix(chunk, offset - lineno):
                        total_lines += cnt
                        lineno += cnt
                        have_partial = not chunk.endswith(b"\n")
                        continue
                    while pos < n:
                        if lineno > end_line:
                            # Count the unread suffix in bulk, including the chunk
                            # where the page ends. The digest still covers every byte.
                            total_lines += chunk.count(b"\n", pos)
                            break
                        nl = chunk.find(b"\n", pos)
                        in_page = offset <= lineno
                        if nl < 0:
                            if in_page and len(kept) < clamp:
                                kept += chunk[pos:pos + (clamp - len(kept))]
                            have_partial = True
                            break
                        if in_page:
                            if len(kept) < clamp:
                                kept += chunk[pos:min(nl, pos + (clamp - len(kept)))]
                            page.append(bytes(kept) + b"\n")
                        kept = bytearray()
                        have_partial = False
                        total_lines += 1
                        lineno += 1
                        pos = nl + 1
        except OSError:
            return self._read_file_sequential(path, offset, limit)
        except EOFError:  # truncated under the read; fall back to the counted path
            return ReadResult()
        if have_partial and offset <= lineno <= end_line:
            # ``sed`` prints a final line that lacks a newline; ``cut`` adds one.
            page.append(bytes(kept) + b"\n")

        read_output = b"".join(page).decode("utf-8", errors="replace")
        result = self._assemble_read_result(
            read_output, offset=offset, end_line=end_line, total_lines=total_lines,
            file_size=file_size,
            file_ends_with_newline=(last_byte == b"\n") if file_size else None)
        if tail is not None and tail_start(result.total_lines, tail, 1) != offset:
            return ReadResult()  # Line count changed after locating the suffix; retry via the counted path.
        result._tail_offset = offset if tail is not None else None
        result._snapshot = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, digest.digest())
        return result

    @staticmethod
    def _image_redirect_result(file_size: Optional[int]) -> ReadResult:
        return ReadResult(
            is_image=True, is_binary=True, file_size=file_size,
            hint=(
                "Image file detected. Automatically redirected to vision_analyze tool. "
                "Use vision_analyze with this file path to inspect the image contents."))

    def _read_probe_cmd(self, path: str, offset: int, end_line: int,
                        line_clamp_bytes: int, sentinel: str) -> str:
        """One shell command answering every question ``read_file`` asks: six
        segments each closed by a ``sentinel`` line — byte size, base64 of the first
        1000 bytes, the ``sed | cut`` page, ``wc -l``, whether the last byte is a
        newline, then the base64 and page pipeline statuses. Probes run only inside
        ``[ -f ]`` (stat-not-open, like ``_probe_regular_file``) so a FIFO/device never
        reaches ``head``/``sed``. A missing path echoes ``MISSING_SENTINEL`` (a compound
        command only reports its last status). Every stage silences stderr: the local
        backend merges stderr into stdout and a stray diagnostic would land inside a
        segment. The byte clamp is ``4 * max_line_length + 1`` plus the text the redaction check reads; see ``_read_file_sequential``."""
        arg = self._escape_shell_arg(path)
        mark = f"echo {sentinel}"
        return (
            f"if [ -f {arg} ]; then "
            f"wc -c < {arg} 2>/dev/null; {mark}; "
            f"head -c 1000 {arg} 2>/dev/null | base64 2>/dev/null; __hs=$?; {mark}; "
            f"sed -n '{offset},{end_line}p' {arg} 2>/dev/null"
            f" | cut -b1-{line_clamp_bytes} 2>/dev/null; __hr=$?; {mark}; "
            f"wc -l < {arg} 2>/dev/null; {mark}; "
            f"tail -c 1 {arg} 2>/dev/null | wc -l; {mark}; "
            f'echo "$__hs $__hr $(printf x | cut -b1-1 2>/dev/null | wc -l)"; '
            f"elif [ -e {arg} ] || [ -L {arg} ]; then echo {NOT_REGULAR_SENTINEL}; "
            f"else echo {MISSING_SENTINEL}; fi")

    def _read_file_missing(self, path: str, offset: int, limit: int) -> ReadResult:
        """Not-found recovery shared by every read path. Unicode-equivalent spellings
        (NFC/NFD, confusable spaces/quotes) render identically, so the model can never
        discover the byte mismatch by retyping — retrying is the tool's job. No
        equivalent spelling → suggest similar files."""
        variant = self._unicode_variant_match(path)
        if variant is not None:
            result = self.read_file(variant, offset=offset, limit=limit)
            note = (
                f"Note: '{path}' not found byte-for-byte; resolved to "
                f"the unicode-equivalent file '{variant}' (invisible "
                "encoding difference: NFC/NFD or special space/quote "
                "characters).")
            result.hint = f"{note} {result.hint}" if result.hint else note
            return result
        return self._suggest_similar_files(path)

    def _read_binary_file(self, path: str, offset: int, limit: int,
                          file_size: Optional[int], sample_bytes: Optional[bytes]) -> ReadResult:
        """Binary branch shared by every read path: UTF-16 text (Notepad, PowerShell
        ``>``) trips the binary guard; transcode it, else refuse with the type name.

        UTF-16 rescue (ported from MoonshotAI/kimi-code#2647): the terminal env decodes stdout as UTF-8 with
        errors="replace", so a UTF-16 text file (Windows Notepad .txt, PowerShell `>` redirects) arrives
        mangled with U+FFFD and trips the binary guard. Probe the raw bytes via the backend's Python and
        transcode to UTF-8 when a BOM or the zero-byte parity heuristic identifies UTF-16.
        """
        columnar = is_columnar_data(path, sample_bytes)  # a few NULs in its header would pass for UTF-16
        if not columnar and (utf16_result := self._try_read_utf16(path, offset, limit, file_size)) is not None:
            return utf16_result
        return ReadResult(
            is_binary=True, file_size=file_size,
            error=describe_binary_file(sample_bytes, file_size))

    def _read_file_sequential(self, path: str, offset: int, limit: int) -> ReadResult:
        """One-probe-per-call read: the pre-compound form, kept as fallback for
        image / known-binary extensions and unparseable compound replies. ``path`` is
        already expanded and ``offset``/``limit`` normalized."""
        probed_size, status = self._probe_regular_file(path)
        if status == "missing":
            return self._read_file_missing(path, offset, limit)
        if status == "not_regular":
            return self._not_regular_error(path)
        if status not in ("ok", "bad_size"):
            return self._env_unavailable_error(path, status)
        file_size = None if status == "bad_size" else probed_size
        if self._is_image(path):  # never inlined — redirect to the vision tool
            return self._image_redirect_result(file_size)
        is_binary, sample_bytes = self._detect_binary(path)
        if is_binary:
            return self._read_binary_file(path, offset, limit, file_size, sample_bytes)

        # 4*max+1 bytes: ``cut -b`` can split a multibyte codepoint; the char clamp still fires.
        from tools.results import get_max_line_length
        line_clamp_bytes = 4 * get_max_line_length() + 1 + CONTEXT_CHARS
        end_line = offset + limit - 1
        page_cmd = f"sed -n '{offset},{end_line}p' {self._escape_shell_arg(path)} | cut -b1-{line_clamp_bytes}"
        read_output, failed = self._read_fenced_page(page_cmd)
        if failed is not None:
            return failed

        wc_result = self._exec(f"wc -l < {self._escape_shell_arg(path)}")
        try:
            total_lines = int(_strip_terminal_fence_leaks(wc_result.stdout).strip())
        except ValueError:
            return self._incomplete_read_error("the line count was lost")

        # Last-byte probe only when the page can include the file's unterminated last line.
        file_ends_with_newline: Optional[bool] = None
        if total_lines <= end_line and (file_size or total_lines or read_output):
            tail_result = self._exec(f"tail -c 1 {self._escape_shell_arg(path)} | wc -l")
            file_ends_with_newline = self._newline_flag(tail_result.stdout)
            if tail_result.exit_code != 0 or file_ends_with_newline is None:
                return self._incomplete_read_error("the end of the file was lost")
        known_lines = self._line_count(total_lines, file_size, file_ends_with_newline)
        cut_adds_newline = self._cut_adds_newline(read_output)
        if self._page_is_short(read_output, offset, end_line, known_lines,
                               file_ends_with_newline, cut_adds_newline):
            # Lost lines, or a file that grew after the page was read: a second page is newer than the count.
            read_output, failed = self._read_fenced_page(page_cmd)
            if failed is not None:
                return failed
            if self._page_is_short(read_output, offset, end_line, known_lines,
                                   file_ends_with_newline, self._cut_adds_newline(read_output)):
                return self._incomplete_read_error("some of the requested lines were lost")
        return self._assemble_read_result(
            read_output, offset=offset, end_line=end_line, total_lines=total_lines,
            file_size=file_size, file_ends_with_newline=file_ends_with_newline)

    def _read_fenced_page(self, page_cmd: str) -> tuple[str, Optional[ReadResult]]:
        segments, read_rc, result = self._fenced_read(page_cmd)
        if segments is None:  # backend that does not echo the fence: keep the raw page
            return (result.stdout, None) if result.exit_code == 0 else (
                "", ReadResult(error=f"Failed to read file: {result.stdout}"))
        if read_rc != 0:
            return "", ReadResult(error=f"Failed to read file: {segments[0] or result.stdout}")
        return segments[0], None

    def _cut_adds_newline(self, page: str) -> Optional[bool]:
        if not page or page.endswith("\n"):
            return True
        return self._newline_flag(self._exec("printf x | cut -b1-1 | wc -l").stdout)

    @staticmethod
    def _newline_flag(reply: str) -> Optional[bool]:
        """``tail -c 1 | wc -l``: whether the last byte is a newline, None when the reply is unusable."""
        return {"0": False, "1": True}.get(_strip_terminal_fence_leaks(reply).strip())

    @staticmethod
    def _line_count(newlines: int, file_size: Optional[int], ends_with_newline: Optional[bool],
                    page: str = "") -> int:
        """``wc -l`` plus one when a nonempty file does not end with a newline (#3907)."""
        has_content = bool(newlines or file_size or page)
        return newlines + (1 if has_content and ends_with_newline is False else 0)

    @staticmethod
    def _page_is_short(page: str, offset: int, end_line: int, known_lines: int,
                       file_ends_with_newline: Optional[bool] = None,
                       cut_adds_newline: Optional[bool] = True) -> bool:
        """Whether a ``sed | cut`` page is missing lines. BSD ``cut`` may omit the last newline."""
        expected = min(known_lines, end_line) - offset + 1
        newlines = page.count("\n")
        tail = _strip_terminal_fence_leaks(page[page.rfind("\n") + 1:])
        if (tail and cut_adds_newline is False and file_ends_with_newline is False
                and known_lines <= end_line and newlines == expected - 1):
            return False
        return bool(tail) or newlines < expected

    @staticmethod
    def _incomplete_read_error(what: str) -> ReadResult:
        """The backend answered only part of the read. Never reported as an empty or shorter file."""
        return ReadResult(error=(f"Failed to read file: {what} in the backend's reply. "
                                 "This does not mean the file is empty. Retry the read."))

    def _assemble_read_result(self, read_output: str, *, offset: int, end_line: int,
                              total_lines: int, file_size: Optional[int],
                              file_ends_with_newline: Optional[bool]) -> ReadResult:
        """Turn a raw ``sed | cut`` page into the final ``ReadResult``."""
        read_output = _strip_terminal_fence_leaks(read_output)
        total_lines = self._line_count(total_lines, file_size, file_ends_with_newline, read_output)
        # Empty page: empty file, past EOF, or a lost reply. Fence noise is stripped first.
        if not read_output and not offset > total_lines > 0:
            if file_size == 0 and total_lines == 0:
                return ReadResult(content="", total_lines=0, file_size=0, hint="File is empty (0 bytes).")
            return self._incomplete_read_error("the requested lines were lost")
        if offset == 1:  # only the first chunk can carry a BOM (byte 0)
            read_output, _ = _strip_bom(read_output)
        truncated = total_lines > end_line
        hint = None
        if truncated:
            hint = f"Use offset={end_line + 1} to continue reading (showing {offset}-{end_line} of {total_lines} lines)"

        # GNU ``cut`` adds a newline the file did not have; strip that artifact.
        if not truncated and read_output.endswith('\n') and file_ends_with_newline is False:
            read_output = read_output[:-1]

        if offset > total_lines > 0:
            return ReadResult(
                content="", total_lines=total_lines, file_size=file_size,
                hint=past_eof_note(offset, total_lines))
        cut_lines: dict[int, str] = {}
        numbered, truncated_lines = self._numbered_page(read_output, offset, cut_lines)
        return PageResult(
            _cut_lines=cut_lines,
            content=numbered, total_lines=total_lines,
            file_size=file_size, truncated=truncated, hint=hint,
            truncated_lines=True if truncated_lines else None)

    def _unicode_variant_match(self, path: str) -> Optional[str]:
        """On-disk spelling of a file whose name is unicode-equivalent to ``path``
        (``filename_match_key``). Returns the entry only when EXACTLY one
        matches — several candidates = homoglyph collision, guessing would read the
        wrong file."""
        dir_path = os.path.dirname(path) or "."
        filename = os.path.basename(path)
        if not filename:
            return None
        target = filename_match_key(filename)
        ls_result = self._exec(f"ls -1 -- {self._escape_shell_arg(dir_path)} 2>/dev/null")
        if ls_result.exit_code != 0 or not ls_result.stdout.strip():
            return None
        candidates = [
            entry for entry in _strip_terminal_fence_leaks(ls_result.stdout).splitlines()
            if entry and entry != filename and filename_match_key(entry) == target]
        if len(candidates) == 1:
            return os.path.join(dir_path, candidates[0]) if dir_path != "." or "/" in path else candidates[0]
        return None

    def _suggest_similar_files(self, path: str) -> ReadResult:
        """"File not found" result listing up to 5 similar names from the same directory. When
        the directory itself is gone (a removed worktree, a moved folder, a relative path resolved
        from the wrong place), name the first missing folder and its nearest existing ancestor
        instead, so the model fixes the folder rather than guessing file names. One shell call."""
        dir_path = os.path.dirname(path) or "."
        quoted, mark = self._escape_shell_arg(dir_path), _new_sentinel(_MISSING_DIR_SENTINEL_PREFIX)
        # An ancestor we may not search hides whether the next folder exists: no claim then (-x).
        ls_result = self._exec(
            f"ls -1 -- {quoted} 2>/dev/null | head -50; d={quoted}; if [ ! -d \"$d\" ]; then c=$d; "
            "while [ ! -d \"$d\" ]; do c=$d; p=$(dirname -- \"$d\"); [ \"$p\" = \"$d\" ] && break; d=$p; done; "
            "k=missing; [ -e \"$c\" ] && k=file; "
            f"[ -x \"$d\" ] && {{ printf '%s\\n%s\\n%s\\n%s\\n' {mark} \"$k\" \"$c\" \"$d\"; ls -1 -- \"$d\" 2>/dev/null | head -50; }}; fi")
        lines = ls_result.stdout.strip().split("\n") if ls_result.exit_code == 0 and ls_result.stdout.strip() else []
        if mark in lines and len(lines) >= lines.index(mark) + 4:
            at = lines.index(mark)
            kind, missing, nearest = lines[at + 1:at + 4]
            if _IS_WINDOWS and self.shell.host_fs:  # Git Bash answers /d/src
                missing, nearest = msys_drive_to_windows(missing), msys_drive_to_windows(nearest)
            why = (f"{missing} is a file, not a folder." if kind == "file" else
                   f"The folder {missing} does not exist. The nearest folder that does is {nearest}.")
            return ReadResult(error=f"File not found: {path}\n\n{why}", not_found=True,
                              similar_files=similar_names(lines[at + 4:], os.path.basename(missing), nearest))
        return ReadResult(error=f"File not found: {path}", not_found=True,
                          similar_files=similar_names(lines, os.path.basename(path), dir_path))

    def read_file_raw(self, path: str) -> ReadResult:
        """Whole file as a plain string (no pagination/line numbers/clamping)."""
        path = self._expand_path(path)
        file_size, status = self._probe_regular_file(path)
        if status == "missing":
            return self._suggest_similar_files(path)
        if status == "not_regular":
            return self._not_regular_error(path)
        if status not in ("ok", "bad_size"):
            return self._env_unavailable_error(path, status)
        if status == "bad_size":
            file_size = None
        if self._is_image(path):
            return ReadResult(is_image=True, is_binary=True, file_size=file_size)
        is_binary, sample_bytes = self._detect_binary(path)
        binary = ReadResult(is_binary=True, file_size=file_size, error=describe_binary_file(sample_bytes, file_size))
        if is_binary and not (self._keeps_utf16 and sample_bytes and _utf16_bom_encoding(sample_bytes)):
            return binary
        if file_size is not None and file_size > _RAW_READ_MAX_BYTES:
            return ReadResult(
                file_size=file_size, _too_large=True,
                error=(f"File is too large ({file_size:,} bytes, limit is "
                       f"{_RAW_READ_MAX_BYTES:,}). Read a range with offset/limit instead."))
        data, failed = self._read_exact_bytes(path, max_bytes=_RAW_READ_MAX_BYTES)
        if data is None:
            err_out = failed.stdout if failed is not None else "unknown error"
            return ReadResult(error=f"Failed to read file: {err_out}",
                              _too_large=isinstance(failed, _TooLarge))
        utf16 = self._decode_utf16(data)
        if is_binary and utf16 is None:
            return binary
        # V4A writes this back, so no display cleanup (nothing has emitted the __HERMES_FENCE_ wrapper it
        # targets since d684d7ee7e; it can only eat the file's own escape bytes), and surrogateescape
        # so write_file's encode restores any byte past the sample that UTF-8 cannot decode (#79178).
        # Strip a leading BOM (a phantom U+FEFF defeats an exact first-line match);
        # write_file re-probes disk and restores it.
        raw_content = utf16[0] if utf16 else _strip_bom(data.decode("utf-8", "surrogateescape"))[0]
        return ReadResult(content=raw_content, file_size=len(data),
                          _content_sha256=hashlib.sha256(data).hexdigest())

    def read_file_bytes(self, path: str, max_bytes: Optional[int] = None) -> ReadResult:
        """Read binary-safe bytes (as base64) from any shell-backed environment."""
        path = self._expand_path(path)
        # Document pagination otherwise starts two shells per page for stat and base64.
        if (max_bytes is not None and sys.platform == "linux" and self._native_read_enabled()
                and self.shell.session_cwd_usable()[1]):
            data = _native_io.read_capped(self._native_path(path), max_bytes)
            if data is not None:
                return ReadResult(base64_content=base64.b64encode(data).decode("ascii"),
                                  file_size=len(data), is_binary=True)
        file_size, status = self._probe_regular_file(path)
        if status == "missing":
            return ReadResult(error=f"File not found: {path}", not_found=True)
        if status == "not_regular":
            return self._not_regular_error(path)
        if status not in ("ok", "bad_size"):
            return self._env_unavailable_error(path, status)
        if status == "bad_size":
            return ReadResult(error=f"Could not determine file size: {path}")
        if max_bytes is not None and file_size > max_bytes:
            return ReadResult(
                file_size=file_size,
                error=f"File is too large ({file_size:,} bytes, limit is {max_bytes:,})")
        encoded = self._exec(f"base64 < {self._escape_shell_arg(path)}")
        if encoded.exit_code != 0:
            return ReadResult(error=f"Failed to read binary file: {encoded.stdout}")
        compact = "".join(_strip_terminal_fence_leaks(encoded.stdout).split())
        try:
            base64.b64decode(compact, validate=True)
        except (ValueError, binascii.Error):
            return ReadResult(error=f"Backend returned invalid binary data for: {path}")
        return ReadResult(base64_content=compact, file_size=file_size, is_binary=True)

    def entry_write_denied(self, path: str, verb: str) -> Optional[str]:
        """Why deleting or moving the directory entry ``path`` is refused, or None. An entry operation removes
        the entry itself (a symlink, not its target), so the guards vet the entry as well as the target it
        resolves to. V4A validation calls this too, so a refused entry fails the patch before anything applies."""
        return get_write_denied_error(self._expand_path(path), verb=verb, entry=True)

    def delete_file(self, path: str) -> WriteResult:
        """Delete a single file (directories rejected) via the backend's ``python -c``
        so one code path works on local/docker/ssh AND Windows shells (no ``rm``)."""
        denied = self.entry_write_denied(path, verb="Delete")
        if denied:
            return WriteResult(error=denied)
        path = self._expand_path(path)
        # Path baked in via repr() for shell-independent quoting; no
        # ``unlink(missing_ok=True)`` (a 3.7 remote interpreter lacks it).
        snippet = (
            "import shutil, pathlib, sys\n"
            f"p = pathlib.Path({json.dumps(path)})\n"
            "recursive = False\n"
            "try:\n"
            "    if p.is_dir() and not p.is_symlink():\n"
            "        if recursive:\n"
            "            shutil.rmtree(p)\n"
            "        else:\n"
            "            print('is a directory: ' + str(p), file=sys.stderr); sys.exit(2)\n"
            "    else:\n"
            "        p.unlink()\n"
            "except FileNotFoundError:\n"
            "    pass\n"
            "except Exception as exc:\n"
            "    print(str(exc), file=sys.stderr); sys.exit(1)\n"
        )

        result = self._exec_python_snippet(snippet)

        # Fall back to ``python`` (remote backends / older systems where there's no
        # ``python3`` symlink but a ``python`` binary is on PATH).
        if result.exit_code != 0 and "python3" in (result.stdout or ""):
            result = self._exec_python_snippet(snippet, py="python")

        if result.exit_code != 0:
            return WriteResult(error=f"Failed to delete {path}: {(result.stdout or '').strip() or 'unknown error'}")
        return WriteResult()

    def move_file(self, src: str, dst: str) -> WriteResult:
        for p in (src, dst):
            denied = self.entry_write_denied(p, verb="Move")
            if denied:
                return WriteResult(error=denied)
        src = self._expand_path(src)
        dst = self._expand_path(dst)
        result = self._exec(f"mv {self._escape_shell_arg(src)} {self._escape_shell_arg(dst)}")
        if result.exit_code != 0:
            return WriteResult(error=f"Failed to move {src} -> {dst}: {result.stdout}")
        return WriteResult()

    # --- WRITE --------------------------------------------------------------

    # Lone surrogates OUTSIDE the surrogateescape range (U+DC80-U+DCFF round-trips
    # through the pipe; anything else can't be encoded at all).
    _LONE_SURROGATE_RE = re.compile(r"[\ud800-\udc7f\udd00-\udfff]")

    def _reject_unencodable(self, path: str, content: str) -> Optional[WriteResult]:
        """Refuse content with a lone surrogate BEFORE any subprocess: letting it
        reach the pipe spawns a child that hangs or truncates the target via
        empty-stdin ``cat``. A regex scan needs no encode."""
        m = self._LONE_SURROGATE_RE.search(content)
        if m:
            return WriteResult(error=(
                f"Refusing to write '{path}': content contains a lone "
                f"surrogate character ({m.group(0)!r}) that cannot be "
                "encoded as UTF-8. The file was NOT created or modified."))
        return None

    @staticmethod
    def _fail_closed_syntax_error(path: str, ext: str, content: str) -> Optional[WriteResult]:
        """Fail-closed pre-write gate for ``_FAIL_CLOSED_INPROC_EXTS`` (JSON/YAML/TOML):
        a structured-format write that doesn't parse is a corrupt write, so refuse
        before any bytes touch disk. Checked against the RAW content, before the
        BOM/CRLF shims (post-shim linting would false-positive on a BOM-marked file)."""
        linter = LINTERS_INPROC.get(ext) if ext in _FAIL_CLOSED_INPROC_EXTS else None
        if linter is None:
            return None
        ok, err = linter(content)
        if ok or err == "__SKIP__":
            return None
        return WriteResult(error=(
            f"Refusing to write '{path}': candidate content fails "
            f"{ext} syntax validation ({err}). The file was "
            "NOT created or modified. Fix the content and retry."))

    def _write_probe_cmd(self, path: str, sentinel: str, body: Optional[str]) -> str:
        """One shell command for the on-disk questions ``write_file`` asks. Two
        segments closed by a ``sentinel`` line: base64 of the first four bytes (four, so
        a UTF-32LE mark is not taken for UTF-16LE; BOM detection at the byte layer, same
        on-disk truth as ``_file_has_bom``), then
        ``body``: ``"cat"`` for the full text when pre-content is wanted, ``"sample"``
        for the 4 KB line-ending sample, or None for nothing. Gated on ``[ -f ]`` so a
        FIFO/device never reaches ``head``/``cat``; a missing path echoes ``MISSING_SENTINEL``."""
        arg = self._escape_shell_arg(path)
        if body == "cat":
            body_cmd = f"cat {arg} 2>/dev/null"
        elif body == "sample":
            body_cmd = f"head -c 4096 {arg} 2>/dev/null"
        else:
            body_cmd = ":"
        return (
            f"if [ -f {arg} ]; then "
            f"head -c 4 {arg} 2>/dev/null | base64 2>/dev/null; echo {sentinel}; "
            f"{body_cmd}; "
            f"else echo {MISSING_SENTINEL}; fi")

    def _probe_utf16_target(self, path: str, pre_content: Optional[str], want_text: bool,
                            ) -> Optional[tuple[bool, Optional[str], Optional[str], Optional[str]]]:
        """``_probe_write_target``'s answer for a file whose head carries a UTF-16 mark. The text
        transport mangles UTF-16, so the exact bytes are read once and decoded. None for a file that
        does not decode cleanly: it stays on the byte-preserving UTF-8 path, as in the patch modes."""
        data, _failed = self._read_exact_bytes(path)
        if data is None:  # unknown bytes: a UTF-8 write would convert a real UTF-16 file
            return False, pre_content, None, _UTF16_UNREADABLE
        decoded = _decode_utf16_bom(data)
        if decoded is None:
            return None
        text, encoding = decoded
        return False, text if want_text else pre_content, _detect_line_ending(pre_content or text), encoding

    def _probe_write_target(self, path: str, pre_content: Optional[str], want_pre: bool,
                            ) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
        """``(has_bom, pre_content, original_line_ending, utf16_encoding)`` for ``path`` in ONE
        round-trip (replaces ``cat`` when pre-content is wanted, a ``head -c 4096``
        line-ending sample and a ``head -c 3`` BOM check). Semantics unchanged:
        pre-content is read only when wanted and not supplied; the line ending comes
        from pre-content when there is any, else from the sample; the BOM always comes
        from disk, and so does ``utf16_encoding``: ``utf-16-le``/``-be`` when the file starts
        with that mark and decodes, ``_UTF16_UNREADABLE`` when the exact read failed, else None.
        An unparseable reply falls back to the separate probes."""
        if want_pre and pre_content is None:
            body_mode: Optional[str] = "cat"
        elif not pre_content:
            body_mode = "sample"
        else:
            body_mode = None

        native = _native_io.probe(self._native_path(path), body_mode == "cat") if self._native_read_enabled() else None
        if native is not None:
            has_bom, raw = native
            if raw and _utf16_bom_encoding(raw):
                utf16 = self._probe_utf16_target(path, pre_content, body_mode == "cat")
                if utf16 is not None:
                    return utf16
            # Decoded as the shell transport decodes (errors="replace"): same pre_content either way.
            body = raw.decode("utf-8", "replace") if raw else ""
            if body_mode == "cat" and body:
                pre_content = body
            sample = pre_content or (body if body_mode == "sample" else "")
            return has_bom, pre_content, _detect_line_ending(sample) if sample else None, None

        sentinel = _new_sentinel(_WRITE_SENTINEL_PREFIX)
        probe = self._exec(self._write_probe_cmd(path, sentinel, body_mode))
        output = probe.stdout or ""
        if sentinel not in output:
            if _strip_terminal_fence_leaks(output).strip() == MISSING_SENTINEL:
                ending = _detect_line_ending(pre_content) if pre_content else None
                return False, pre_content, ending, None
            logger.debug(
                "write_file: pre-write probe reply for %s has no sentinel "
                "(exit %s, %d chars); falling back to sequential probes",
                path, probe.exit_code, len(output))
            return self._probe_write_target_sequential(path, pre_content, want_pre)

        segments = _split_segments(output, sentinel)
        if probe.exit_code != 0 or len(segments) != 2:
            logger.debug(
                "write_file: pre-write probe for %s returned exit %s with %d "
                "segments (want 2); falling back to sequential probes",
                path, probe.exit_code, len(segments))
            return self._probe_write_target_sequential(path, pre_content, want_pre)
        head_seg, body = segments

        head_bytes = self._decode_base64_sample(head_seg)
        if head_bytes is None:
            # No clean base64 on this shell; ask the way we used to.
            logger.debug(
                "write_file: no usable base64 head for %s; paying one extra "
                "round-trip for the BOM probe", path)
            has_bom = self._file_has_bom(path, pre_content)
        else:
            has_bom = head_bytes.startswith(_UTF8_BOM.encode("utf-8"))
            if self._keeps_utf16 and _utf16_bom_encoding(head_bytes):
                utf16 = self._probe_utf16_target(path, pre_content, body_mode == "cat")
                if utf16 is not None:
                    return utf16

        if body_mode == "cat" and body:
            pre_content = body
        if pre_content:
            ending = _detect_line_ending(pre_content)
        elif body_mode == "sample" and body:
            ending = _detect_line_ending(body)
        else:
            ending = None
        return has_bom, pre_content, ending, None

    def _probe_write_target_sequential(self, path: str, pre_content: Optional[str], want_pre: bool,
                                       ) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
        """Pre-compound form of ``_probe_write_target``: one exec per question. A
        failed ``cat`` leaves pre_content None so the lint-delta and LSP consumers
        degrade gracefully. No byte-layer head here, so UTF-16 is not detected."""
        if want_pre and pre_content is None:
            read_result = self._cat(path)
            if read_result.exit_code == 0 and read_result.stdout:
                pre_content = read_result.stdout
        if pre_content:
            ending = _detect_line_ending(pre_content)
        else:
            head = self._head(path, 4096)
            ending = _detect_line_ending(head.stdout) if head.exit_code == 0 and head.stdout else None
        return self._file_has_bom(path, pre_content), pre_content, ending, None

    def _verify_written_hash(self, path: str, content_bytes: bytes) -> tuple[Optional[bool], Optional[WriteResult]]:
        """Compare the on-disk sha256 to the intended bytes: ``(verified, error)``.
        The explicit flag saves the model a confirming re-read; a mismatch is a hard
        error. ``verified`` is None when the hash could not be taken."""
        try:
            disk_sha = _native_io.sha256_of(self._native_path(path)) if self._native_read_enabled() else None
            hash_result = None if disk_sha else self._exec(f"sha256sum {self._escape_shell_arg(path)} 2>/dev/null")
            if hash_result is not None and hash_result.exit_code == 0 and hash_result.stdout.strip():
                disk_sha = hash_result.stdout.strip().split()[0]
            if disk_sha:
                if disk_sha != hashlib.sha256(content_bytes).hexdigest():
                    return False, WriteResult(error=(
                        f"Post-write verification failed for {path}: on-disk "
                        "content hash differs from the intended write. The "
                        "write did not persist correctly — re-read the file "
                        "and retry."))
                return True, None
        except Exception:
            pass
        return None, None

    def write_file(self, path: str, content: str, pre_content: Optional[str] = None) -> WriteResult:
        """Write content atomically, creating parent directories as needed.

        Order: deny list → lone-surrogate refusal → fail-closed syntax gate on the
        CANDIDATE content (JSON/YAML/TOML) → one compound on-disk probe
        (pre-content when wanted, CRLF, BOM; see ``_probe_write_target``) →
        JSON NaN/Infinity refusal when the write introduces one → CRLF/BOM
        preservation → atomic write (content rides stdin: no ARG_MAX limit) →
        sha256 verification → lint delta → LSP check when syntax is clean
        (non-blocking; the pre-edit content is its baseline, see ``_maybe_lsp_diagnostics``). ``pre_content``: pre-edit content the
        caller already has (skips the read; the caller has already given its edit the
        file's line endings, so ``content`` is written as is); BOM detection always probes disk.
        """
        started = time.monotonic()
        path = self._expand_path(path)
        denied = get_write_denied_error(path)
        if denied:
            return WriteResult(error=denied)
        refused = self._reject_unencodable(path, content)
        if refused is not None:
            return refused
        ext = os.path.splitext(path)[1].lower()
        refused = self._fail_closed_syntax_error(path, ext, content)
        if refused is not None:
            return refused

        # Pre-content is read only for extensions in the UNION of in-process lint and
        # LSP coverage (keeps the hot path fast for binaries).
        want_pre = ext in LINTERS_INPROC or self.linter.handles_extension(ext)
        edited_from = pre_content
        has_bom, pre_content, original_ending, utf16 = self._probe_write_target(path, pre_content, want_pre)
        if utf16 == _UTF16_UNREADABLE:
            return WriteResult(error=(
                f"Refusing to write '{path}': it starts with a UTF-16 byte-order mark but its "
                "bytes could not be read back to keep that encoding. Retry the write."))
        if ext == ".json":
            refused = _refuse_introduced_json_constant(path, content, pre_content)
            if refused is not None:
                return refused
        # read_file strips the BOM and models send bare-LF text, so a round-trip would
        # otherwise normalize CRLF files and drop the BOM (prepend only when absent).
        # The patch modes (which pass pre_content) splice each replacement with the
        # endings of the lines it replaces, so their text is written as is.
        if edited_from is None and original_ending == "\r\n":
            content = _normalize_line_endings(content, "\r\n")
        if has_bom and not _has_bom(content):
            content = _UTF8_BOM + content
        # ``dirs_created`` means "parent dirs ensured" (mkdir -p is folded into
        # _atomic_write; its failure surfaces as the atomic-write error below).
        dirs_created = bool(os.path.dirname(path))
        # The transport carries str and encodes it as UTF-8 with surrogateescape, so UTF-16 bytes
        # ride it decoded the inverse way. The mark is added here once: a leading U+FEFF is data.
        transport = (_UTF8_BOM + content).encode(utf16).decode("utf-8", "surrogateescape") if utf16 else content
        # surrogateescape is the exact inverse of the decode that may have produced
        # this content, so these are the bytes on disk; the early rejection above
        # guarantees this cannot raise.
        content_bytes = transport.encode("utf-8", "surrogateescape")
        write_result = self._atomic_write(path, transport)
        if write_result.exit_code != 0:
            return WriteResult(error=f"Failed to write file: {write_result.stdout}")
        content_verified, verify_error = self._verify_written_hash(path, content_bytes)
        if verify_error is not None:
            return verify_error
        self.linter.record_write(path, content)

        lsp_route = self.linter.lsp_route(path)
        lint_result = self.linter.delta(path, pre_content=pre_content, post_content=content, lsp=lsp_route)
        # LSP diagnostics are a separate channel, fired only when the syntax tier is
        # clean (no point asking an LSP about a file that won't parse).
        lsp_diagnostics: Optional[str] = None
        if lint_result.success or lint_result.skipped:
            lsp_diagnostics = self.linter.lsp_diagnostics(
                path, pre_content=pre_content, post_content=content, started=started, resolved=lsp_route) or None
        return WriteResult(
            bytes_written=len(content_bytes), dirs_created=dirs_created, verified=content_verified,
            _content_sha256=hashlib.sha256(content_bytes).hexdigest(),
            lint=lint_result.to_dict() if lint_result else None, lsp_diagnostics=lsp_diagnostics)

    # --- PATCH (replace mode) -----------------------------------------------

    def _no_match_result(self, path: str, content: str, old_string: str,
                         new_string: str, match_count: int, error: Optional[str]) -> PatchResult:
        """PatchResult for a failed fuzzy match. Already-applied detection first: the
        most common production failure is a re-send of an edit that already landed,
        and a success-shaped no-op stops the model burning turns on re-reads.
        Otherwise attach a best-effort "Did you mean?" snippet to the error."""
        from tools.builtin.files.fuzzy import format_no_match_hint, is_already_applied
        if is_already_applied(content, old_string, new_string, error):
            return PatchResult(
                success=True, no_change=True,
                note=(
                    f"File already contains the target text — the edit "
                    f"appears to be already applied to {path}. No write "
                    "performed; do not re-send this patch."))
        err_msg = error or f"Could not find match for old_string in {path}"
        try:
            err_msg += format_no_match_hint(err_msg, match_count, old_string, content)
        except Exception:
            pass
        return PatchResult(error=err_msg)

    def _verify_patch_persisted(self, path: str, new_content: str) -> Optional[PatchResult]:
        """Re-read ``path`` and confirm the intended bytes landed; error result or None.
        Catches silent persistence failures (FS oddities, races, truncated pipe).
        Line endings are normalized first (Windows text-mode ``open()`` writes LF as
        CRLF) and the re-read's BOM stripped (``new_content`` is the BOM-less
        string we matched against)."""
        data, _failed = self._read_exact_bytes(path)
        if data is None:
            return PatchResult(error=f"Post-write verification failed: could not re-read {path}")
        utf16 = self._decode_utf16(data)
        bomless = utf16[0] if utf16 else _strip_bom(data.decode("utf-8", "surrogateescape"))[0]
        on_disk = bomless.replace("\r\n", "\n").replace("\r", "\n")
        intended = new_content.replace("\r\n", "\n").replace("\r", "\n")
        if on_disk != intended:
            return PatchResult(error=(
                f"Post-write verification failed for {path}: on-disk content "
                f"differs from intended write "
                f"(wrote {len(intended)} chars, read back "
                f"{len(on_disk)} chars after normalizing line endings). "
                "The patch did not persist. Re-read the file and try again."))
        return None

    def patch_replace(self, path: str, old_string: str, new_string: str,
                      replace_all: bool = False) -> PatchResult:
        """Replace text in a file using fuzzy matching (``old_string`` must be
        unique unless ``replace_all``). Returns a PatchResult with diff + lint."""
        path = self._expand_path(path)
        denied = get_write_denied_error(path)
        if denied:
            return PatchResult(error=denied)
        data, failed = self._read_exact_bytes(path)
        if data is None:
            # Any other failed read may carry the file's encoded bytes in stdout, so only this reason is shown.
            shown = failed.stdout if failed is not None and failed.stdout == self._not_regular_error(path).error else path
            return PatchResult(error=(failed.cwd_error if failed is not None else None) or f"Failed to read file: {shown}")
        # Every line the replacement does not touch is written back, so read the exact bytes;
        # surrogateescape lets write_file restore any byte UTF-8 cannot decode (#79178).
        # Match and diff on BOM-stripped content (a phantom U+FEFF defeats an exact
        # first-line match); the raw read becomes write_file's pre_content.
        utf16 = self._decode_utf16(data)  # mark already removed: a leading U+FEFF left is data
        raw_content = utf16[0] if utf16 else data.decode("utf-8", "surrogateescape")
        content = raw_content if utf16 else _strip_bom(raw_content)[0]

        from tools.builtin.files.fuzzy import boundary_note, fuzzy_find_and_replace
        correction_notes = []
        new_content, match_count, strategy, error = fuzzy_find_and_replace(
            content, old_string, new_string, replace_all, correction_notes=correction_notes,
            keep_line_endings=True)
        if error or match_count == 0:
            return self._no_match_result(path, content, old_string, new_string, match_count, error)
        # Models send bare-LF old/new strings; the splice gave each replacement the
        # endings of the lines it replaced and left every other byte as it was.
        write_result = self.write_file(path, new_content, pre_content=raw_content)
        if write_result.error:
            return PatchResult(error=f"Failed to write changes: {write_result.error}")
        verify_error = self._verify_patch_persisted(path, new_content)
        if verify_error is not None:
            return verify_error
        # write_file already ran the lint delta on these bytes (pre = the raw read).
        return PatchResult(
            success=True, diff=self._unified_diff(content, new_content, path), files_modified=[path],
            lint=write_result.lint,
            note="\n".join(n for n in (*correction_notes, boundary_note([strategy])) if n) or None,
            # From the internal write_file call, whose baseline was the pre-patch content.
            lsp_diagnostics=write_result.lsp_diagnostics,
            _writes=[(path, hashlib.sha256(data).hexdigest(), write_result._content_sha256)])

    def patch_v4a(self, patch_content: str) -> PatchResult:
        """Apply a V4A format patch (``*** Begin Patch`` / ``*** Update File:`` /
        ``@@ hint @@`` hunks / ``*** End Patch``)."""
        operations, parse_error = parse_v4a_patch(patch_content)
        if parse_error:
            return PatchResult(error=f"Failed to parse patch: {parse_error}")
        # Refuse a denied Add/Update target before anything is applied, on the backend's spelling:
        # the apply loop writes in order, so a later refusal would leave earlier edits on disk.
        for op in operations:
            if op.operation in (OperationType.ADD, OperationType.UPDATE):
                if denied := get_write_denied_error(self._expand_path(op.file_path)):
                    return PatchResult(error=denied)
        return apply_v4a_operations(operations, self)

    # --- SEARCH -------------------------------------------------------------

    def search(self, pattern: str, path: str = ".", target: str = "content",
               file_glob: Optional[str] = None, limit: int = 50, offset: int = 0,
               output_mode: str = "content", context: int = 0,
               order: str = "discovery") -> SearchResult:
        """Search for content (regex, ``target="content"``) or files (glob,
        ``target="files"``)."""
        return self.searcher.search(
            pattern, path=path, target=target, file_glob=file_glob, limit=limit,
            offset=offset, output_mode=output_mode, context=context, order=order)

    def hidden_match_counts(self, pattern: str, path: str, file_glob: Optional[str] = None):
        return self.searcher.hidden_match_counts(pattern, path, file_glob=file_glob)
