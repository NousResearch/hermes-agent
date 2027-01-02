#!/usr/bin/env python3
"""
Grep-based checker for Windows cross-platform footguns.

Flags common patterns that break silently on Windows. Run before PRs —
cheap, fast, catches regressions in a codebase that runs on three OSes.

Usage:
    # Scan staged changes (default when run from a git checkout)
    python scripts/check-windows-footguns.py

    # Scan the full tree (full-repo audit)
    python scripts/check-windows-footguns.py --all

    # Scan a specific file or directory
    python scripts/check-windows-footguns.py path/to/file.py path/to/dir/

    # Scan only modified files vs. main
    python scripts/check-windows-footguns.py --diff main

Exit status:
    0 — no Windows footguns found (or all matches suppressed)
    1 — at least one unsuppressed match
    2 — a scan target cannot be walked (e.g. a bare filesystem root)

Encoding policy: READS pass encoding='utf-8-sig' (Windows tooling —
PowerShell Set-Content/Out-File, some editors — BOM-prefixes files it
touches; utf-8-sig reads BOM'd and BOM-less files alike). WRITES pass
encoding='utf-8' (never emit a BOM ourselves).

Suppress an intentional use (e.g. tests or platform-gated code) with:
    os.kill(pid, 0)  # windows-footgun: ok — only called on POSIX
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))
from hermes_agent.compat.paths import current_path, original_path

SUPPRESS_MARKER = re.compile(r"#\s*windows-footgun\s*:\s*ok\b", re.IGNORECASE)

# Line-level guard hints. If a line contains any of these tokens, we assume
# the programmer wrote the line in full awareness of the Windows pitfall —
# e.g. `if hasattr(os, 'setsid'): ... os.setsid()`, or the classic
# `getattr(signal, 'SIGKILL', signal.SIGTERM)`, or `shutil.which("wmic")`.
# False negatives are fine here — the inline `# windows-footgun: ok` marker
# is still the authoritative suppression. This is just to reduce the noise
# floor on obviously-guarded lines so the signal-to-noise stays useful.
GUARD_HINTS = (
    "hasattr(os,",
    "hasattr(signal,",
    "getattr(os,",
    "getattr(signal,",
    "shutil.which(",
    "if platform.system() != \"Windows\"",
    "if platform.system() != 'Windows'",
    "if sys.platform == \"win32\"",
    "if sys.platform != \"win32\"",
    "if sys.platform == 'win32'",
    "if sys.platform != 'win32'",
    "IS_WINDOWS",
    "is_windows",
)

# Dirs we never scan.
EXCLUDED_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "site-packages",
    "apps/docs/out",  # docs app's Next static export (local build output)
    "optional-skills",  # external skills
}

# File globs we never scan (beyond the dirs above).
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".exe",
    ".png",
    ".jpg",
    ".gif",
    ".ico",
    ".svg",
    ".mp4",
    ".mp3",
    ".wav",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
    ".lock",
    ".min.js",
    ".min.css",
}

# Files we never scan (self-referential — this script mentions the
# patterns it detects — and the CONTRIBUTING docs that list them).
EXCLUDED_FILES = {
    "scripts/check-windows-footguns.py",
    "CONTRIBUTING.md",
}


@dataclass
class Footgun:
    """A Windows cross-platform footgun pattern."""

    name: str
    pattern: re.Pattern
    message: str
    fix: str
    # If set, matches in files/paths containing any of these substrings are
    # silently ignored (e.g. tests that legitimately exercise the footgun
    # behind a platform guard). Prefer `# windows-footgun: ok` inline
    # suppression over this list; only use path_allowlist for whole files
    # that are inherently tests of the footgun itself.
    path_allowlist: tuple[str, ...] = ()
    # Optional post-match predicate. Takes the re.Match and returns True
    # if the match is a REAL footgun (not a false positive). Use this when
    # the regex can't fully distinguish (e.g. open() where mode may contain
    # "b" for binary, or the line may have `encoding=` elsewhere).
    post_filter: Callable[..., Any] | None = None
    # Literal substrings of which at least one must appear for `pattern` to match.
    needles: tuple[str, ...] = ()
    needles_lower: bool = False
    # Optional whole-file predicate: the lines the syntax tree shows to be harmless. It runs once per
    # file, after `pattern` first matched.
    harmless_lines: Callable[[str], set[int]] | None = None


_SYSTEM_TOOL = re.compile(
    r"(?:powershell|taskkill|tasklist|schtasks|whoami|icacls|wmic|cmd|sc|where)(?:\.exe)?", re.IGNORECASE)
_DATA_CALLS = {"len", "print"}  # they never start the list they are given


def _harmless_system_tool_lines(text: str) -> set[int]:
    """Lines whose lists led by a system tool's bare name never start it: the call they go to passes
    ``executable=``, or they are plain data. Anything this short walk cannot settle stays flagged."""
    try:
        tree = ast.parse("\n".join(text.splitlines()))  # numbers lines the way scan_file does
    except (SyntaxError, ValueError):
        return set()
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def name(node: ast.AST) -> str | None:
        return getattr(node, "id", None) or getattr(node, "attr", None)

    def function(node: ast.AST) -> ast.AST:
        while node is not tree and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node = parents[node]
        return node

    def harmless(node: ast.AST, seen: set[ast.AST]) -> bool:
        if node in seen:
            return True
        seen.add(node)

        def uses(wanted: str, scope: ast.AST) -> bool:
            if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(scope)):
                scope = tree
            return all(harmless(n, seen) for n in ast.walk(scope)
                       if name(n) == wanted and isinstance(getattr(n, "ctx", None), ast.Load))

        parent = parents[node]
        if isinstance(parent, ast.keyword):
            if parent.arg == "env":
                return True
            parent = parents[parent]
        if isinstance(parent, ast.Call) and node is not parent.func:
            return any(k.arg == "executable" for k in parent.keywords) or (
                name(parent.func) in _DATA_CALLS and harmless(parent, seen))
        if isinstance(parent, (ast.Call, ast.IfExp, ast.BoolOp, ast.BinOp)):
            return harmless(parent, seen)
        if isinstance(parent, ast.Return):
            return uses(getattr(function(node), "name", ""), tree)
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.For, ast.comprehension)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            return all(isinstance(t, ast.Name) and uses(t.id, function(node)) for t in targets)
        return isinstance(parent, (ast.Compare, ast.Expr))

    verdicts: dict[int, bool] = {}
    for node in parents:
        head = node.elts[0] if isinstance(node, ast.List) and node.elts else None
        if isinstance(head, ast.Constant) and _SYSTEM_TOOL.fullmatch(str(head.value)):
            verdicts[head.lineno] = verdicts.get(head.lineno, True) and harmless(node, set())
    return {line for line, verdict in verdicts.items() if verdict}


FOOTGUNS: list[Footgun] = [
    Footgun(
        name="open() without encoding= on text mode",
        # Match builtins.open() specifically — NOT os.open(), .open()
        # method calls (Path.open, tarfile.open, zf.open, webbrowser.open,
        # Image.open, wave.open, etc), or `async def open()` method
        # definitions.  The pattern requires a start-of-identifier boundary
        # before `open(` so `os.open`, `.open`, `def open` are all skipped.
        # Note: Path.open() is ALSO affected by the encoding default, but
        # rather than flagging all `.open(` (huge noise), we require an
        # explicit builtins-style open() call.  Path.open() is rare in the
        # codebase compared to open() and can be audited separately.
        pattern=re.compile(
            r"""(?:^|[\s\(,;=])(?<![.\w])open\s*\(\s*[^,)]+\s*(?:,\s*['"](?P<mode>[^'"]*)['"])?"""
        ),
        message=(
            "open() without an explicit encoding= uses the platform default "
            "(UTF-8 on POSIX, cp1252/mbcs on Windows) — files round-tripped "
            "between hosts get mojibake. Always pass encoding= explicitly: "
            "'utf-8-sig' for reads (tolerates a BOM), 'utf-8' for writes "
            "(never emit one), or open(path, 'rb')/'wb' for binary."
        ),
        fix=(
            "reads: open(path, 'r', encoding='utf-8-sig')  writes: "
            "open(path, 'w', encoding='utf-8')"
        ),
        # Filter: only flag if mode is missing-or-text AND the line doesn't
        # already pass encoding=. Skip binary mode (contains "b").
        post_filter=lambda m, line: (
            "b" not in (m.group("mode") or "")
            and "encoding=" not in line
            and "encoding =" not in line
            # Skip `def open(` and `async def open(` (method definitions)
            and not line.lstrip().startswith("def ")
            and not line.lstrip().startswith("async def ")
            # Skip open(path, **kwargs) patterns — encoding may be in the dict.
            # Too expensive to trace; require the author to set encoding in
            # the dict and trust them (or they can add a # windows-footgun: ok).
            and "**" not in line
        ),
    ),
    Footgun(
        name="os.fdopen() without encoding= on text mode",
        # ruff PLW1514 covers builtins.open/Path.read_text/write_text/
        # Path.open but NOT os.fdopen — a bare text-mode fdopen still
        # decodes/encodes with the locale default (cp1252 on Windows).
        # This is the exact hole the July 2026 encoding sweep kept
        # re-fixing by hand (PRs #56033/#56940/#65565), so gate it here.
        pattern=re.compile(
            r"""(?:os\s*\.\s*)?\bfdopen\s*\(\s*[^,)]+\s*(?:,\s*['"](?P<mode>[^'"]*)['"])?"""
        ),
        message=(
            "os.fdopen() without an explicit encoding= uses the platform "
            "default (cp1252/mbcs on Windows) in text mode — the same "
            "mojibake class as bare open(). ruff PLW1514 does not cover "
            "fdopen, so this checker is the only gate."
        ),
        fix=(
            "reads: os.fdopen(fd, 'r', encoding='utf-8-sig')  writes: "
            "os.fdopen(fd, 'w', encoding='utf-8')  binary: mode 'rb'/'wb'"
        ),
        post_filter=lambda m, line: (
            "b" not in (m.group("mode") or "")
            and "encoding=" not in line
            and "encoding =" not in line
            and "**" not in line
        ),
    ),
    Footgun(
        name="os.kill(pid, 0)",
        pattern=re.compile(r"\bos\.kill\s*\(\s*[^,]+,\s*0\s*\)"),
        message=(
            "os.kill(pid, 0) is NOT a no-op on Windows — it sends "
            "CTRL_C_EVENT to the target's console process group, "
            "hard-killing the target and potentially unrelated siblings. "
            "See bpo-14484."
        ),
        fix=(
            "Use psutil.pid_exists(pid) (psutil is a core dependency). "
            "Or gateway.status._pid_exists(pid) for the hermes wrapper "
            "with a stdlib fallback."
        ),
    ),
    Footgun(
        name="bare os.setsid",
        pattern=re.compile(r"(?<!hasattr\()\bos\.setsid\b"),
        message=(
            "os.setsid does not exist on Windows and raises "
            "AttributeError. Subprocesses that need detachment on "
            "Windows use creationflags instead."
        ),
        fix=(
            "if platform.system() != 'Windows':\n"
            "    kwargs['preexec_fn'] = os.setsid\n"
            "else:\n"
            "    kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP"
        ),
    ),
    Footgun(
        name="bare os.killpg",
        pattern=re.compile(r"\bos\.killpg\b"),
        message="os.killpg does not exist on Windows.",
        fix=(
            "Use psutil for cross-platform process-tree kill:\n"
            "  p = psutil.Process(pid)\n"
            "  for c in p.children(recursive=True): c.kill()\n"
            "  p.kill()"
        ),
    ),
    Footgun(
        name="bare os.getuid / os.geteuid / os.getgid",
        pattern=re.compile(r"\bos\.(?:getuid|geteuid|getgid|getegid)\b"),
        message=(
            "os.getuid / os.geteuid / os.getgid do not exist on Windows "
            "and raise AttributeError at import time if referenced."
        ),
        fix=(
            "Use getpass.getuser() for the username, or gate with "
            "hasattr(os, 'getuid')."
        ),
    ),
    Footgun(
        name="bare os.fork",
        pattern=re.compile(r"(?<!hasattr\()\bos\.fork\s*\("),
        message="os.fork does not exist on Windows.",
        fix=(
            "Use subprocess.Popen for daemonization, or guard with "
            "hasattr(os, 'fork') and a Windows fallback path."
        ),
    ),
    Footgun(
        name="bare signal.SIGKILL",
        pattern=re.compile(r"\bsignal\.SIGKILL\b"),
        message=(
            "signal.SIGKILL does not exist on Windows and raises "
            "AttributeError at import time."
        ),
        fix="Use getattr(signal, 'SIGKILL', signal.SIGTERM).",
    ),
    Footgun(
        name="bare signal.SIGHUP / SIGUSR1 / SIGUSR2 / SIGALRM / SIGCHLD / SIGPIPE / SIGQUIT",
        pattern=re.compile(
            r"\bsignal\.(?:SIGHUP|SIGUSR1|SIGUSR2|SIGALRM|SIGCHLD|SIGPIPE|SIGQUIT)\b"
        ),
        message=(
            "These POSIX signals don't exist on Windows; referencing "
            "them raises AttributeError at import time."
        ),
        fix=(
            "Use getattr(signal, 'SIGXXX', None) and check for None "
            "before using, or gate the whole block behind a platform check."
        ),
    ),
    Footgun(
        name="subprocess shebang script invocation",
        pattern=re.compile(
            r"subprocess\.(?:run|Popen|call|check_output|check_call)\s*\(\s*\[\s*['\"]\./"
        ),
        message=(
            "Running a script via './scriptname' doesn't work on Windows — "
            "shebang lines aren't honored. CreateProcessW can't execute "
            "bash/python scripts without an explicit interpreter."
        ),
        fix="Use [sys.executable, 'scriptname.py', ...] explicitly.",
    ),
    Footgun(
        name="wmic invocation without shutil.which guard",
        # Match wmic appearing as a subprocess argument — NOT the
        # shutil.which("wmic") guard pattern itself. Looks for wmic in a
        # list or as first arg of subprocess.run/Popen.
        pattern=re.compile(
            r"""(?:subprocess\.\w+\s*\(\s*\[\s*['"]wmic['"]|['"]wmic\.exe['"])"""
        ),
        message=(
            "wmic was removed in Windows 10 21H1 and later. Always "
            "gate with shutil.which('wmic') and fall back to "
            "PowerShell (Get-CimInstance Win32_Process)."
        ),
        fix=(
            "if shutil.which('wmic'):\n"
            "    ... wmic path ...\n"
            "else:\n"
            "    subprocess.run([system_tool('powershell'), '-NoProfile', '-Command',\n"
            "                    'Get-CimInstance Win32_Process | ...'])"
        ),
    ),
    Footgun(
        name="bare Windows system tool as argv[0]",
        # A list literal led by a system tool's bare name, without executable= on the same line.
        pattern=re.compile(
            r"""(?<![\w\])])\[\s*['"](?:powershell|taskkill|tasklist|schtasks|whoami|icacls|wmic|cmd|sc|where)(?:\.exe)?['"]\s*[,\]](?!.*\bexecutable=)""",
            re.IGNORECASE,
        ),
        harmless_lines=_harmless_system_tool_lines,
        message=(
            "Windows searches several folders, PATH included, for a bare program name, so a "
            "same-named program found first runs instead of the Windows one."
        ),
        fix=(
            "from hermes_platform.resolver.windows_system import system_tool\n"
            "subprocess.run([system_tool('taskkill'), '/PID', str(pid), '/T', '/F'])"
        ),
    ),
    Footgun(
        name="hardcoded ~/Desktop (OneDrive trap)",
        pattern=re.compile(
            r"""['"](?:~|~/|[A-Z]:[/\\]Users[/\\][^/\\'"]+[/\\])Desktop\b"""
        ),
        message=(
            "When OneDrive Backup is enabled on Windows, the real Desktop "
            "is at %USERPROFILE%\\OneDrive\\Desktop, not %USERPROFILE%\\"
            "Desktop (which exists as an empty husk)."
        ),
        fix=(
            "On Windows, resolve via ctypes + SHGetKnownFolderPath, or "
            "read the Shell Folders registry key, or run PowerShell "
            "[Environment]::GetFolderPath('Desktop')."
        ),
    ),
    Footgun(
        name="asyncio add_signal_handler without try/except",
        pattern=re.compile(r"\.add_signal_handler\s*\("),
        message=(
            "loop.add_signal_handler raises NotImplementedError on "
            "Windows — always wrap in try/except or gate with a "
            "platform check."
        ),
        fix=(
            "try:\n"
            "    loop.add_signal_handler(sig, handler, sig)\n"
            "except NotImplementedError:\n"
            "    pass  # Windows asyncio doesn't support signal handlers"
        ),
    ),
    Footgun(
        name="subprocess text=True without explicit encoding=",
        # Match ``text=True`` (or ``text = True``) anywhere on a line. We
        # rely on the post_filter to (a) skip lines that already pass
        # ``encoding=`` on the same line, and (b) skip false positives like
        # ``def text(self, ...)`` or string literals. ``text=True`` is
        # overwhelmingly a subprocess kwarg, so a bare match + filter has a
        # high signal-to-noise ratio and avoids the complexity of parsing
        # multi-line subprocess calls (which the line-based scanner can't
        # reliably attribute to a single line anyway).
        pattern=re.compile(r"\btext\s*=\s*True\b"),
        message=(
            "subprocess text=True without explicit encoding= decodes "
            "child output with locale.getpreferredencoding() — cp936 "
            "(GBK) on Chinese Windows, cp1252 on Western Windows — "
            "which crashes _readerthread with UnicodeDecodeError on "
            "non-default-codepage bytes. Always pass encoding='utf-8' "
            "(and errors='replace' for Windows-native CLIs that emit "
            "non-UTF-8). See issues #47939, #53428, #57238."
        ),
        fix=(
            "subprocess.run(..., text=True, encoding='utf-8', "
            "errors='replace')\n"
            "Both params are required: encoding alone still crashes on "
            "non-UTF-8 bytes from Windows-native CLIs (tasklist, "
            "schtasks)."
        ),
        post_filter=lambda m, line: (
            # Skip if the same line already specifies encoding=.
            "encoding=" not in line
            and "encoding =" not in line
            # Skip method definitions named ``text`` (def text(self, ...)).
            and not line.lstrip().startswith("def ")
            and not line.lstrip().startswith("async def ")
            # Skip ``text=True`` inside string literals (heuristic: the
            # substring appears between matching quotes that aren't part
            # of an f-string expression). This is imperfect but catches
            # the common case of docstrings mentioning text=True.
            and not _looks_like_string_literal(line, m)
            # Skip lines that are obviously not subprocess calls — e.g.
            # DataFrame.rename(text=True) or similar. We can't know for
            # sure without parsing, so we accept some false negatives by
            # only flagging when ``subprocess`` or a known subprocess-
            # shaped call (run/Popen/call/check_output/check_call/
            # check_output) appears on the same line. This keeps the
            # rule focused on the actual footgun.
            and _is_likely_subprocess_call(line)
        ),
    ),
    Footgun(
        name="bare Path.read_text()/write_text() without encoding=",
        # Match ``.read_text(`` / ``.write_text(`` when the same line does
        # not pass ``encoding=``. Multi-line calls where encoding= sits on
        # a later line are handled by the post_filter's lookahead-free
        # heuristic accepting a small false-negative rate — the AST guard
        # test in tests/gateway/test_gateway_utf8_encoding.py catches the
        # gateway/adapters exactly, and this rule catches the common
        # single-line form everywhere else.
        pattern=re.compile(r"\.(read_text|write_text)\s*\("),
        message=(
            "Path.read_text()/write_text() without encoding= uses "
            "locale.getpreferredencoding() — cp936/cp1252 on Windows — "
            "so UTF-8 content (config JSON, session state, skills) "
            "crashes with UnicodeDecodeError or writes mojibake. "
            "See issue #37423 and the #71014 / read_text campaign."
        ),
        fix='path.read_text(encoding="utf-8-sig") / path.write_text(data, encoding="utf-8")',
        post_filter=lambda m, line: (
            "encoding=" not in line
            and "encoding =" not in line
            and not _looks_like_string_literal(line, m)
            # Skip calls that continue onto the next line — if the call's
            # own closing paren isn't on this line, encoding= may follow
            # on a later line. Balance parens from the call opener instead
            # of requiring the line to END with ``)`` so chained forms like
            # ``read_text()[:4000]`` / ``read_text().splitlines()`` are
            # still caught. AST-level enforcement for multi-line calls
            # lives in the gateway guard test.
            and _call_closes_on_line(line, m.end())
        ),
    ),
    Footgun(
        name="read with encoding='utf-8' (BOM-intolerant — use 'utf-8-sig')",
        # Fires when a READ-shaped call passes plain utf-8. Windows tooling
        # (PowerShell Set-Content/Out-File, some editors) BOM-prefixes files
        # it touches; a plain-utf-8 read then hands '\ufeff{...' to
        # json.load, which dies with "Expecting value". utf-8-sig reads
        # BOM'd and BOM-less files identically, so it is strictly safer on
        # the read side. Live case: PR #3 — Set-Content BOM'd
        # install-stamp.json and read_build_info demoted the tree to
        # `unknown`. The quote pattern stops at the closing quote, so
        # 'utf-8-sig' itself never matches.
        pattern=re.compile(
            r"""encoding\s*=\s*['"]utf[-_]?8['"]""", re.IGNORECASE
        ),
        message=(
            "Reading with encoding='utf-8' breaks on BOM-prefixed files — "
            "Windows tooling (PowerShell Set-Content/Out-File, some "
            "editors) BOMs files it touches, and json.load on the result "
            "fails with 'Expecting value'. encoding='utf-8-sig' reads "
            "BOM'd and BOM-less files alike. Policy: reads utf-8-sig, "
            "writes utf-8."
        ),
        fix=(
            "path.read_text(encoding='utf-8-sig') / "
            "open(path, 'r', encoding='utf-8-sig')"
        ),
        # Literal /proc/ and /sys/ paths are kernel pseudo-files: Linux
        # generates them, no Windows tool can BOM them, and they do not
        # exist on Windows at all, so plain utf-8 is the honest encoding.
        post_filter=lambda m, line: _is_read_shaped(line) and not _KERNEL_PSEUDO_FILE.search(line),
    ),
    Footgun(
        name="write with encoding='utf-8-sig' (emits a BOM)",
        # The inverse direction: utf-8-sig on a WRITE emits the BOM — the
        # exact bytes the read-side rule exists to tolerate. Never produce
        # them ourselves.
        pattern=re.compile(
            r"""encoding\s*=\s*['"]utf[-_]?8[-_]sig['"]""", re.IGNORECASE
        ),
        message=(
            "Writing with encoding='utf-8-sig' EMITS a UTF-8 BOM — the "
            "exact bytes that break plain-utf-8 readers and non-Python "
            "tooling. Policy: reads utf-8-sig, writes utf-8 (never emit "
            "a BOM)."
        ),
        fix=(
            "path.write_text(data, encoding='utf-8') / "
            "open(path, 'w', encoding='utf-8')"
        ),
        post_filter=lambda m, line: _is_write_shaped(line),
    ),
    Footgun(
        name="module-level import of a POSIX-only stdlib module",
        # Only unindented imports: a top-level `import fcntl` fails at import time on Windows and takes
        # every importer down with it (bots.desktop.lease took computer_use down on native
        # Windows). Indented imports inside a function or a try/except ImportError are the fix shape.
        pattern=re.compile(
            r"^(?:import\s+(?:fcntl|pwd|grp|termios|resource|pty|tty)\b"
            r"|from\s+(?:fcntl|pwd|grp|termios|resource|pty|tty)\s+import\b)"
        ),
        message=(
            "fcntl/pwd/grp/termios/resource/pty/tty do not exist on Windows; a module-level import "
            "raises ModuleNotFoundError and breaks every module that imports this one."
        ),
        fix=(
            "Import lazily inside the function that needs it, or\n"
            "try:\n"
            "    import fcntl\n"
            "except ImportError:\n"
            "    fcntl = None  # and take the Windows path when None"
        ),
    ),
]


def should_scan_file(path: Path) -> bool:
    """Return True if this file is in scope for the checker."""
    # Skip the excluded dirs
    parts = set(path.parts)
    if parts & EXCLUDED_DIRS:
        return False
    # Skip excluded suffixes
    for suffix in EXCLUDED_SUFFIXES:
        if str(path).endswith(suffix):
            return False
    # Skip self and docs that intentionally mention the patterns
    rel = path.relative_to(REPO_ROOT).as_posix()
    if original_path(rel) in EXCLUDED_FILES:
        return False
    # Only scan text files (rough heuristic — .py, .md, .sh, .ps1, .yaml, etc.)
    if path.suffix in {".py", ".pyw", ".pyi"}:
        return True
    # Other file types are read but only Python-specific patterns would match;
    # that's fine and cheap to skip.
    return False


class FilesystemRootError(ValueError):
    """A scan target was a bare filesystem anchor (``/``, ``C:\\``).

    ``iter_files()`` walks directories with ``os.walk``, so an anchor means
    walking an entire drive: minutes to hours of I/O, and never what the
    caller meant by naming a path.
    """


def is_filesystem_root(path: Path) -> bool:
    """True when ``path`` is a bare anchor naming no directory inside one.

    Compares against the path's own anchor so it holds on POSIX (``/``) and
    Windows (``C:\\``, ``\\\\server\\share``) alike. A drive-relative path such
    as ``C:foo`` keeps its anchor but is not the anchor itself, so it is not
    a root.
    """
    return bool(path.anchor) and path == Path(path.anchor)


def iter_files(paths: Iterable[Path]) -> Iterable[Path]:
    for p in paths:
        if is_filesystem_root(p):
            raise FilesystemRootError(
                f"{p} is a filesystem root, not a directory inside one — "
                f"scanning it would walk the whole filesystem. "
                f"Pass a file or a subdirectory instead."
            )
        if p.is_file():
            if should_scan_file(p):
                yield p
        elif p.is_dir():
            for root, dirs, files in os.walk(p):
                # prune excluded dirs in-place for speed
                dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
                for fname in files:
                    fpath = Path(root) / fname
                    if should_scan_file(fpath):
                        yield fpath


def _strip_code(line: str) -> str:
    """Return just the code portion of a line — strip trailing comments and
    skip lines that are entirely inside a string literal or comment.

    Heuristic only (we don't parse Python); good enough to avoid flagging
    our own `# ``os.kill(pid, 0)`` is NOT a no-op` docstring-style comments.
    """
    stripped = line.lstrip()
    # Line starts with # — entirely a comment.
    if stripped.startswith("#"):
        return ""
    if "#" not in line:
        return line
    # Remove trailing "# ..." inline comment. Naive — doesn't handle `#`
    # inside strings — but on balance reduces noise far more than it adds.
    hash_idx = _find_unquoted_hash(line)
    if hash_idx is not None:
        return line[:hash_idx]
    return line


def _find_unquoted_hash(line: str) -> int | None:
    """Index of the first `#` not inside a single/double/triple-quoted string.

    Simple state machine — good enough for the 99% case of "code, then
    optional trailing comment."
    """
    i = 0
    n = len(line)
    in_s = False  # single-quote string
    in_d = False  # double-quote string
    while i < n:
        c = line[i]
        if c == "\\" and (in_s or in_d) and i + 1 < n:
            i += 2
            continue
        if not in_d and c == "'":
            in_s = not in_s
        elif not in_s and c == '"':
            in_d = not in_d
        elif c == "#" and not in_s and not in_d:
            return i
        i += 1
    return None


# Subprocess method names that accept ``text=`` and are affected by the
# encoding-default footgun. Used by ``_is_likely_subprocess_call`` below to
# keep the ``text=True`` rule focused on subprocess calls (and avoid flagging
# unrelated APIs that happen to accept a ``text`` kwarg).
_SUBPROCESS_METHODS = (
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "subprocess.check_call",
    "_sp.run",            # common alias
    "_sp.Popen",
    "_sp.check_output",
    "_sp.check_call",
    "_sp.call",
    ".run(",              # bare .run( — usually subprocess.run
    ".Popen(",
    ".check_output(",
    ".check_call(",
    ".call(",
)


def _is_likely_subprocess_call(line: str) -> bool:
    """Heuristic: does this line look like a subprocess invocation?

    The ``text=True`` footgun rule only fires when the matched line also
    contains a subprocess-shaped call site. This avoids false positives on
    unrelated APIs that accept a ``text`` kwarg (e.g. DataFrame.rename,
    custom library calls). Multi-line calls where the ``subprocess.X(``
    prefix is on a previous line won't be flagged — that's an acceptable
    false negative for a line-based scanner.
    """
    return any(token in line for token in _SUBPROCESS_METHODS)


def _call_closes_on_line(line: str, open_paren_end: int) -> bool:
    """True when the call whose ``(`` sits at ``open_paren_end - 1`` closes
    on this same line (paren-balance walk). Multi-line calls return False —
    the missing ``encoding=`` may sit on a continuation line, so the caller
    should skip them rather than false-positive."""
    depth = 1
    for ch in line[open_paren_end:]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return True
    return False


def _looks_like_string_literal(line: str, match: re.Match) -> bool:
    """Heuristic: is the ``text=True`` match inside a string literal?

    Catches the common case of docstrings/comments that mention ``text=True``
    as prose. Walks the line tracking single/double quote state and returns
    True if the match start index falls inside a quoted region.
    """
    start = match.start()
    in_s = False
    in_d = False
    i = 0
    while i < start and i < len(line):
        c = line[i]
        if c == "\\" and (in_s or in_d) and i + 1 < len(line):
            i += 2
            continue
        if not in_d and c == "'":
            in_s = not in_s
        elif not in_s and c == '"':
            in_d = not in_d
        i += 1
    return in_s or in_d


# Mode-extraction for file-opening calls, so the encoding-direction rules
# can tell a read from a write. Three shapes, first match wins:
#   builtin open(path, "r") / os.fdopen(fd, "w")  — mode is the SECOND arg
#   path.open("a")                                — Path.open: mode is FIRST
#   open(..., mode="w")                           — keyword anywhere
# The capture is constrained to Python file-mode characters so a
# nested-call first argument (``open(os.path.join(root, "x.json"), ...)``)
# can't donate its string literal as a phantom mode — that exact line in
# _startup_fast.py false-positived the write rule during the first live
# sweep. The Path.open row exists because its first-arg mode made
# ``path.open("a", encoding=...)`` unclassifiable and the read-side
# fallback rewrote an APPEND to utf-8-sig (BOM'd gateway-exit-diag.log,
# caught by test_lifecycle_ledger).
_OPEN_MODE_RES = (
    re.compile(r"""\bmode\s*=\s*['"]([rwaxbtU+]{1,3})['"]"""),
    re.compile(r"""(?<![.\w])(?:open|fdopen)\s*\([^)]*?,\s*['"]([rwaxbtU+]{1,3})['"]"""),
    re.compile(r"""\bfdopen\s*\([^)]*?,\s*['"]([rwaxbtU+]{1,3})['"]"""),
    re.compile(r"""\.open\s*\(\s*['"]([rwaxbtU+]{1,3})['"]"""),
)


def _extract_mode(line: str) -> str | None:
    for rx in _OPEN_MODE_RES:
        m = rx.search(line)
        if m:
            return m.group(1)
    return None


# A string literal (plain or f-string) that starts with /proc/ or /sys/.
_KERNEL_PSEUDO_FILE = re.compile(r"""['"]/(?:proc|sys)/""")


def _is_read_shaped(line: str) -> bool:
    """Heuristic: does this line READ a file (so utf-8-sig applies)?

    read_text() is a read by name; write_text() a write. For open()/
    fdopen()/Path.open() the mode string decides: anything containing
    w/a/x/+ can write, plain 'r' is a read. A bare builtin open()/fdopen()
    with the mode omitted defaults to 'r' — but an omitted-mode `.open(`
    METHOD call is NOT classified (we can't know the receiver; Path.open
    defaults to read, but the sweep must never rewrite on a guess).
    Lines with no file-opening call at all (subprocess encoding=,
    TextIOWrapper, ...) are NOT classified as reads — the rule stays
    quiet rather than guess.
    """
    if ".read_text(" in line:
        return True
    if ".write_text(" in line:
        return False
    mode = _extract_mode(line)
    if mode is not None:
        return not any(c in mode for c in "wax+")
    # open()/fdopen() with the mode omitted defaults to 'r'. Builtin-call
    # boundary only: `.open(`-method calls without a recognizable mode
    # stay unclassified (the Path.open("a") lesson above).
    return bool(re.search(r"(?<![.\w])(?:open|fdopen)\s*\(", line)) or bool(
        re.search(r"\bfdopen\s*\(", line)
    )


def _is_write_shaped(line: str) -> bool:
    """Heuristic: does this line WRITE a file (so a BOM would be emitted)?

    The mirror of _is_read_shaped, with the same conservative default:
    unclassifiable lines return False so the write rule never fires on
    non-file-call sites.
    """
    if ".write_text(" in line:
        return True
    if ".read_text(" in line:
        return False
    mode = _extract_mode(line)
    if mode is not None:
        return any(c in mode for c in "wax+")
    return False


# The only non-ASCII code points that match ASCII letters under Python's re.IGNORECASE:
# U+0130 'İ' / U+0131 'ı' -> 'i', U+212A 'K' -> 'k', U+017F 'ſ' -> 's'.
_RE_IGNORECASE_ASCII_FOLD = str.maketrans({"\u0130": "i", "\u0131": "i", "\u212a": "k", "\u017f": "s"})


def _lower_for_re_ignorecase(text: str, *, is_ascii: bool) -> str:
    return text.lower() if is_ascii else text.translate(_RE_IGNORECASE_ASCII_FOLD).lower()


def _has_needle(fg: Footgun, text: str, text_lower: str) -> bool:
    if not fg.needles:
        return True
    haystack = text_lower if fg.needles_lower else text
    return any(n in haystack for n in fg.needles)


def scan_file(path: Path, footguns: list[Footgun], *, text: str | None = None) -> list[tuple[int, str, Footgun]]:
    """Return a list of (line_number, line, footgun) for unsuppressed matches."""
    if text is None:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return []
    path_str = str(path)
    code_lines = _code_lines(text)
    # One needle test per rule over everything the rules will see. A one-line triple-quoted
    # string is cut out of `code`, joining what surrounds it, so the raw text is not enough.
    all_code = "\n".join(code for _, _, code in code_lines)
    file_is_ascii = all_code.isascii()
    text_lower = _lower_for_re_ignorecase(all_code, is_ascii=file_is_ascii) if any(fg.needles_lower for fg in footguns) else ""
    active_footguns = [
        fg for fg in footguns
        if not (fg.path_allowlist and any(s in path_str for s in fg.path_allowlist))
        and _has_needle(fg, all_code, text_lower)
    ]
    if not active_footguns:
        return []
    need_line_lower = any(fg.needles_lower for fg in active_footguns)
    matches: list[tuple[int, str, Footgun]] = []
    harmless: dict[str, set[int]] = {}
    for i, line, code in code_lines:
        code_is_ascii = file_is_ascii or code.isascii()
        code_lower = _lower_for_re_ignorecase(code, is_ascii=code_is_ascii) if need_line_lower else ""
        for fg in active_footguns:
            if not _has_needle(fg, code, code_lower):
                continue
            match = fg.pattern.search(code)
            if not match:
                continue
            if fg.post_filter is not None:
                try:
                    if not fg.post_filter(match, line):
                        continue
                except (IndexError, AttributeError):
                    # Post-filter assumed a named group that isn't there — skip.
                    continue
            if fg.harmless_lines is not None:
                if fg.name not in harmless:
                    harmless[fg.name] = fg.harmless_lines(text)
                if i in harmless[fg.name]:
                    continue
            matches.append((i, line.rstrip(), fg))
    return matches


def _code_lines(text: str) -> list[tuple[int, str, str]]:
    """``(lineno, line, code)`` for each line the rules see: ``code`` is what they match against."""
    out: list[tuple[int, str, str]] = []
    # Track whether we're inside a triple-quoted string (docstring/raw block).
    # Simple state machine — handles both ''' and """, toggled by the FIRST
    # triple-quote we see; we don't try to handle nested or f-string cases.
    in_triple: str | None = None  # None, "'''", or '"""'

    for i, line in enumerate(text.splitlines(), start=1):
        # Update triple-quote state based on this line's occurrences.
        code_for_scan = line
        if in_triple:
            # We're inside a docstring — skip the whole line's scan.
            # Check if it closes here.
            if in_triple in line:
                # Find the closing delimiter; anything after it is real code.
                after = line.split(in_triple, 1)[1]
                in_triple = None
                code_for_scan = after
            else:
                continue
        # Now check for docstring-open in the (possibly after-triple) portion.
        # Scan for the first unescaped '''/""" in the current code_for_scan.
        for delim in ('"""', "'''"):
            if delim in code_for_scan:
                # Count occurrences — even count means single-line docstring,
                # odd means we've entered a multi-line one.
                count = code_for_scan.count(delim)
                if count % 2 == 1:
                    # Odd — we're now inside the triple-quoted block.
                    # Scan only the part BEFORE the opening delimiter.
                    before = code_for_scan.split(delim, 1)[0]
                    code_for_scan = before
                    in_triple = delim
                    break
                else:
                    # Even — entire docstring fits on one line. Strip it
                    # from the scan text to avoid matching on prose.
                    parts = code_for_scan.split(delim)
                    # Keep the "outside" parts (every other chunk, starting
                    # with index 0) as code, drop the "inside" parts.
                    code_for_scan = "".join(parts[::2])
                    break

        if SUPPRESS_MARKER.search(line):
            continue
        # Skip if the line has an obvious guard — e.g. hasattr/getattr/
        # shutil.which or a platform check. False negatives are acceptable;
        # the inline suppression marker is the authoritative override.
        if any(hint in line for hint in GUARD_HINTS):
            continue
        code = _strip_code(code_for_scan)
        if code.strip():
            out.append((i, line, code))
    return out


_DEFAULT_NEEDLES: dict[str, tuple[tuple[str, ...], bool]] = {
    "open() without encoding= on text mode": (("open",), False),
    "os.fdopen() without encoding= on text mode": (("fdopen",), False),
    "os.kill(pid, 0)": (("os.kill",), False),
    "bare os.setsid": (("os.setsid",), False),
    "bare os.killpg": (("os.killpg",), False),
    "bare os.getuid / os.geteuid / os.getgid": (("os.getuid", "os.geteuid", "os.getgid", "os.getegid"), False),
    "bare os.fork": (("os.fork",), False),
    "bare signal.SIGKILL": (("signal.SIGKILL",), False),
    "bare signal.SIGHUP / SIGUSR1 / SIGUSR2 / SIGALRM / SIGCHLD / SIGPIPE / SIGQUIT": (
        ("signal.SIGHUP", "signal.SIGUSR1", "signal.SIGUSR2", "signal.SIGALRM", "signal.SIGCHLD", "signal.SIGPIPE", "signal.SIGQUIT"), False,
    ),
    "subprocess shebang script invocation": (("subprocess.",), False),
    "wmic invocation without shutil.which guard": (("wmic",), False),
    "bare Windows system tool as argv[0]": (
        ("powershell", "taskkill", "tasklist", "schtasks", "whoami", "icacls", "wmic", "cmd", "sc", "where"), True),
    "hardcoded ~/Desktop (OneDrive trap)": (("Desktop",), False),
    "asyncio add_signal_handler without try/except": ((".add_signal_handler",), False),
    "subprocess text=True without explicit encoding=": (("text",), False),
    "bare Path.read_text()/write_text() without encoding=": ((".read_text", ".write_text"), False),
    "read with encoding='utf-8' (BOM-intolerant — use 'utf-8-sig')": (("encoding",), True),
    "write with encoding='utf-8-sig' (emits a BOM)": (("sig",), True),
    "module-level import of a POSIX-only stdlib module": (("fcntl", "pwd", "grp", "termios", "resource", "pty", "tty"), False),
}
for _fg in FOOTGUNS:
    if not _fg.needles and _fg.name in _DEFAULT_NEEDLES:
        _fg.needles, _fg.needles_lower = _DEFAULT_NEEDLES[_fg.name]


def get_staged_files() -> list[Path]:
    """Return paths staged in the current git index. Empty on non-git trees."""
    try:
        out = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True, encoding='utf-8', errors='replace',
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [REPO_ROOT / f for f in out.splitlines() if f.strip()]


def get_diff_files(ref: str) -> list[Path]:
    """Return paths modified vs. the given git ref."""
    try:
        out = subprocess.check_output(
            ["git", "diff", f"{ref}...HEAD", "--name-only", "--diff-filter=ACMR"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True, encoding='utf-8', errors='replace',
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [REPO_ROOT / f for f in out.splitlines() if f.strip()]


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Flag Windows cross-platform footguns in Python code."
    )
    p.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Specific files/dirs to scan (default: staged changes).",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Scan the full repository (hermes_cli/, gateway/, tools/, cron/, etc.).",
    )
    p.add_argument(
        "--diff",
        metavar="REF",
        help="Scan files changed vs. the given git ref (e.g. --diff main).",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List all known footgun rules and exit.",
    )
    return p.parse_args(argv)


def print_rules() -> None:
    print("Known Windows footguns checked by this script:\n")
    for i, fg in enumerate(FOOTGUNS, start=1):
        print(f"{i:2}. {fg.name}")
        print(f"    {fg.message}")
        print(f"    Fix: {fg.fix}")
        print()


def _scan_and_format(
    roots: Iterable[Path],
    *,
    root: Path = REPO_ROOT,
    read_text=None,
) -> tuple[int, str]:
    out_lines: list[str] = []
    total_matches = 0
    files_scanned = 0
    for path in iter_files(roots):
        files_scanned += 1
        text = read_text(path) if read_text is not None else None
        matches = scan_file(path, FOOTGUNS, text=text)
        for lineno, line, fg in matches:
            rel = path.relative_to(root).as_posix()
            out_lines.append(f"{rel}:{lineno}: [{fg.name}]")
            out_lines.append(f"    {line.strip()}")
            out_lines.append(f"    — {fg.message}")
            out_lines.append(f"    Fix: {fg.fix.splitlines()[0]}")
            out_lines.append("")
            total_matches += 1
    if total_matches:
        out_lines.append(
            f"\n✗ {total_matches} Windows footgun(s) found across "
            f"{files_scanned} file(s) scanned."
        )
        out_lines.append(
            "  If an individual match is a false positive or intentionally "
            "platform-gated, suppress it with `# windows-footgun: ok` on "
            "the same line.\n  Run with --list to see all rules."
        )
        return 1, "\n".join(out_lines)
    return 0, f"✓ No Windows footguns found ({files_scanned} file(s) scanned)."


ALL_ROOTS = (
    "hermes_cli", "gateway", "tools", "browser", "speech", "approval", "bots",
    "terminal_backends", "cron", "agent", "plugins", "scripts", "acp_adapter",
)


def run_all(root: Path = REPO_ROOT, *, read_text=None) -> tuple[int, str]:
    roots = [root / current_path(top) for top in ALL_ROOTS]
    return _scan_and_format([r for r in roots if r.exists()], root=root, read_text=read_text)


def main(argv: list[str]) -> int:
    # Windows terminals default to cp1252, which can't encode the ✓/✗
    # characters used in the output. Reconfigure streams to UTF-8 so the
    # script works correctly on the very platform it is designed to help.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = parse_args(argv)

    if args.list:
        print_rules()
        return 0

    if args.all:
        rc, output = run_all(REPO_ROOT)
    else:
        if args.diff:
            roots = get_diff_files(args.diff)
        elif args.paths:
            roots = [p.resolve() for p in args.paths]
        else:
            roots = get_staged_files()
            if not roots:
                print(
                    "No staged files to scan. Pass --all for a full-repo scan, "
                    "--diff <ref> for a range diff, or paths explicitly.",
                    file=sys.stderr,
                )
                return 0
        try:
            rc, output = _scan_and_format(roots, root=REPO_ROOT)
        except FilesystemRootError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 2

    print(output, file=sys.stderr if rc != 0 else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
