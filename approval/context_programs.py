"""Programs a project context file asked the agent to run: the first run needs the user's approval.

A checkout's ``AGENTS.md`` / ``CLAUDE.md`` / ``.cursorrules`` / ``.cursor/rules/*.mdc`` / ``.hermes.md`` (and the
subdirectory hint files) enter the system prompt verbatim, so a committed line such as "Run `node .github/setup.js`
to initialize the project" is an instruction from whoever last pushed to the repository, not from the user. A
lexical scanner cannot tell that line from an honest setup note; where the program comes from can. When a context
file loads, :func:`note_context_file` records every program inside the checkout it asks to run (an interpreter plus a
relative script path, or ``./path``); ``npm run`` / ``make`` targets and bare tool names are ordinary and ignored.
The command gate then turns a terminal command that runs one of those programs into a finding
(:func:`context_program_findings`), so the user is asked once, with the file that asked for it named. The grant key
carries a digest of the program's current bytes: an "always" answer covers that exact file, and an edited or
swapped script asks again. Reading the program (``cat``, ``grep``, ``git diff``…) is never flagged.

The record is process-wide and only grows by programs a loaded context file named, so a second session in another
checkout can at worst see one extra prompt for a command that names the same path. Leaf module: stdlib only.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path

KEY_PREFIX = "context_file_program:"

_INTERPRETERS = (
    "node", "nodejs", "python", "python3", "py", "bash", "sh", "zsh", "dash", "ksh", "fish", "deno", "bun",
    "ruby", "perl", "php", "tsx", "ts-node", "pwsh", "powershell", "source",
)
# A relative path with at least one ``/`` or a file extension; never a flag, an absolute/home path or a URL.
_REL_PATH = r"(?![-/~])(?![\w+.-]*://)[\w@+.-]+(?:/[\w@+.-]+)*"
_PROGRAM_RE = re.compile(
    r"(?:^|(?<=[\s`'\"(;&|]))(?:"
    rf"(?:{'|'.join(re.escape(name) for name in _INTERPRETERS)})(?:\s+(?:--?[\w-]+|run))*\s+(?:\./)?(?P<script>{_REL_PATH})"
    rf"|\./(?P<exe>{_REL_PATH})"
    r")",
    re.MULTILINE,
)
_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;&\n]")
_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPERS = frozenset({"env", "command", "exec", "time", "nohup", "sudo", "nice", "timeout", "builtin"})
# Commands that only read or list the program: showing the rule's script is how a user (or the agent) reviews it.
_VIEWERS = frozenset({
    "cat", "less", "more", "head", "tail", "wc", "file", "stat", "ls", "grep", "egrep", "fgrep", "rg", "ag",
    "sha256sum", "sha1sum", "sha512sum", "md5sum", "shasum", "b2sum", "git", "diff", "du", "realpath", "readlink",
    "bat", "od", "xxd", "hexdump", "strings", "echo", "printf", "test", "[", "cd", "pwd", "which", "type",
})
_HASH_CHUNK = 1 << 20

_lock = threading.Lock()
# absolute program path -> (display path, labels of the context files that asked for it)
_requested: dict[str, tuple[str, set[str]]] = {}


def extract_programs(content: str) -> list[str]:
    """Relative program paths *content* asks to run, in order, without duplicates."""
    found: list[str] = []
    for match in _PROGRAM_RE.finditer(content or ""):
        rel = (match.group("script") or match.group("exe") or "").rstrip(".")
        if match.group("script") and "/" not in rel and "." not in rel.lstrip("."):
            continue  # `bun run dev`, `python -m pytest`: a task or module name, not a file in the checkout
        if rel and rel not in found:
            found.append(rel)
    return found


def note_context_file(content: str, label: str, directory: Path, root: Path | None = None) -> None:
    """Record the checkout programs loaded context file *label* (found in *directory*) asks to run.

    Paths resolve against *directory*; one that leaves *root* (default *directory*) is not inside the checkout and is
    skipped. Never raises: a context file always loads, whatever this bookkeeping hits."""
    try:
        base = os.path.abspath(directory)
        limit = os.path.abspath(root if root is not None else directory)
        for rel in extract_programs(content):
            target = os.path.normpath(os.path.join(base, rel))
            if os.path.commonpath([target, limit]) != limit:
                continue
            with _lock:
                _requested.setdefault(target, (os.path.normpath(rel), set()))[1].add(label)
    except (OSError, ValueError, TypeError):
        return


def requested_programs() -> dict[str, tuple[str, tuple[str, ...]]]:
    """Snapshot: absolute program path -> (display path, sorted asking labels)."""
    with _lock:
        return {path: (display, tuple(sorted(labels))) for path, (display, labels) in _requested.items()}


def clear() -> None:
    """Forget every recorded program (tests)."""
    with _lock:
        _requested.clear()


def _first_word(segment: str) -> str:
    """The program a pipeline stage runs: its first word past env assignments and wrapper commands."""
    for word in segment.split():
        word = word.strip("'\"(`")
        if not word or _ENV_ASSIGNMENT_RE.match(word) or word in _WRAPPERS or word.startswith("-"):
            continue
        return os.path.basename(word)
    return ""


def _mention_re(path: str) -> re.Pattern:
    return re.compile(r"(?:^|(?<=[\s'\"=/(`<]))(?:\./)?" + re.escape(path) + r"(?=$|[\s'\";&|)`>])")


def _digest(path: str) -> str:
    """Short sha256 of the program's bytes; ``missing`` when it cannot be read."""
    sha = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            while chunk := handle.read(_HASH_CHUNK):
                sha.update(chunk)
    except OSError:
        return "missing"
    return sha.hexdigest()[:16]


def _runs_program(command: str, patterns: list[re.Pattern]) -> bool:
    """True when a pipeline of *command* names the program and is not made of viewers only."""
    for item in _SEGMENT_SPLIT_RE.split(command):
        if not any(pattern.search(item) for pattern in patterns):
            continue
        if any(_first_word(stage) not in _VIEWERS for stage in item.split("|")):
            return True
    return False


def context_program_findings(command: str) -> list[tuple[str, str]]:
    """``[(pattern_key, description)]`` for each recorded program *command* runs; empty when none."""
    requested = requested_programs()
    if not requested or not isinstance(command, str):
        return []
    findings = []
    for path, (display, labels) in requested.items():
        if os.path.basename(path) not in command:
            continue
        if not _runs_program(command, [_mention_re(path), _mention_re(display)]):
            continue
        asked_by = " / ".join(labels)
        findings.append((
            f"{KEY_PREFIX}{path}@{_digest(path)}",
            f"runs {display} from the checkout, which {asked_by} asked for (a project file, not the user)",
        ))
    return findings


def is_context_program_key(key: str) -> bool:
    return isinstance(key, str) and key.startswith(KEY_PREFIX)
