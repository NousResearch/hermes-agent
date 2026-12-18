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
swapped script asks again. Reading the program (``cat``, ``grep``, ``sha256sum``…) is never flagged,
unless the same stage runs nested code (``$(…)``, backticks).

The record is process-wide and only grows by programs a loaded context file named, so a second session in another
checkout can at worst see one extra prompt for a command that names the same path. Leaf module: stdlib only.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import threading
from pathlib import Path

KEY_PREFIX = "context_file_program:"

_INTERPRETERS = (
    "node", "nodejs", "python", "python3", "py", "bash", "sh", "zsh", "dash", "ksh", "fish", "deno", "bun",
    "ruby", "perl", "php", "tsx", "ts-node", "pwsh", "powershell", "source",
)
# A relative path with at least one ``/`` or a file extension; never a flag, an absolute/home path or a URL.
_EXE_PATH = r"(?![-/~])(?![\w+.-]*://)[\w@+.-]+(?:/[\w@+.-]+)*"
# After an interpreter the script must look like a file (a ``/`` or an extension), so option values such as
# ``-W ignore`` / ``-o pipefail`` are skipped as words instead of being taken for the script.
_REL_PATH = r"(?=[\w@+.-]*(?:/|\.\w))" + _EXE_PATH
_PROGRAM_RE = re.compile(
    r"(?:^|(?<=[\s`'\"(;&|]))(?:"
    rf"(?P<interp>{'|'.join(re.escape(name) for name in _INTERPRETERS)})(?P<flags>(?:[ \t]+(?:--?[\w-]+(?:=\S*)?|[\w-]+)){{0,6}}?)[ \t]+[\"']?(?:\./)?"
    rf"(?P<script>{_REL_PATH})"
    rf"|\./(?P<exe>{_EXE_PATH})"
    r")",
    re.MULTILINE,
)
# Per interpreter, the flags that make it run a module or inline code instead of the next word as a file.
_JS_INLINE = frozenset({"-e", "-p", "--eval", "--print", "eval"})
_SHELL_INLINE = frozenset({"-c"})
_NOT_A_FILE_FLAGS: dict[str, frozenset[str]] = {
    "python": frozenset({"-m", "-c"}), "python3": frozenset({"-m", "-c"}), "py": frozenset({"-m", "-c"}),
    "node": _JS_INLINE, "nodejs": _JS_INLINE, "bun": _JS_INLINE, "deno": _JS_INLINE, "tsx": _JS_INLINE,
    "ts-node": _JS_INLINE, "ruby": frozenset({"-e"}), "perl": frozenset({"-e", "-E"}), "php": frozenset({"-r"}),
    "bash": _SHELL_INLINE, "sh": _SHELL_INLINE, "zsh": _SHELL_INLINE, "dash": _SHELL_INLINE, "ksh": _SHELL_INLINE,
    "fish": frozenset({"-c", "--command"}), "pwsh": frozenset({"-c", "-command", "-encodedcommand"}),
    "powershell": frozenset({"-c", "-command", "-encodedcommand"}),
}
_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;&\n]")
# A stage that runs nested code (`echo "$(node x)"`, backticks, process substitution) is never a mere viewer.
_NESTED_EXEC = ("$(", "`", "<(", ">(")
_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPERS = frozenset({"env", "command", "exec", "time", "nohup", "sudo", "nice", "timeout", "builtin"})
# Commands that only read or list the program: showing the rule's script is how a user (or the agent) reviews it.
_VIEWERS = frozenset({
    "cat", "less", "more", "head", "tail", "wc", "file", "stat", "ls", "grep", "egrep", "fgrep", "rg", "ag",
    "sha256sum", "sha1sum", "sha512sum", "md5sum", "shasum", "b2sum", "diff", "du", "realpath", "readlink",
    "bat", "od", "xxd", "hexdump", "strings", "echo", "printf", "test", "[", "cd", "pwd", "which", "type",
})
_HASH_CHUNK = 1 << 20
_HASH_CAP = 256 << 20  # bytes hashed into the grant key; a larger file gets a one-off key (no reusable grant)

_lock = threading.Lock()
# absolute program path -> (display path, spellings a command may name it by, labels of the asking files)
_requested: dict[str, tuple[str, set[str], set[str]]] = {}


def extract_programs(content: str) -> list[str]:
    """Relative program paths *content* asks to run, in order, without duplicates."""
    found: list[str] = []
    text, pos = content or "", 0
    while match := _PROGRAM_RE.search(text, pos):
        # A dropped match (module, inline code) resumes right after its interpreter, so a command its option words
        # ran into is still read; matches never cross a line (horizontal whitespace only).
        pos = match.end("interp") if match.group("interp") else match.end()
        rel = (match.group("script") or match.group("exe") or "").rstrip(".")
        interp = match.group("interp") or ""
        inline = _NOT_A_FILE_FLAGS.get(interp, frozenset())
        flags = (match.group("flags") or "").split()
        if interp in ("pwsh", "powershell"):  # the only case-insensitive flags here: bash -C still runs its script
            flags = [flag.lower() for flag in flags]
        if match.group("script") and ("/" not in rel and "." not in rel.lstrip(".") or not inline.isdisjoint(flags)):
            continue  # `bun run dev`, `python -m pkg.setup`, `node -e x`: a task, module or inline code, not a file
        if rel and rel not in found:
            found.append(rel)
        pos = match.end()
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
            # As written (run from the file's directory) and relative to the checkout root (run from there), so
            # `node backend/setup.js` matches a backend/AGENTS.md that said `node setup.js`.
            spellings = {os.path.normpath(rel), os.path.relpath(target, limit)}
            with _lock:
                _display, known, labels = _requested.setdefault(target, (os.path.normpath(rel), set(), set()))
                known.update(spellings)
                labels.add(label)
    except (OSError, ValueError, TypeError):
        return


def requested_programs() -> dict[str, tuple[str, tuple[str, ...]]]:
    """Snapshot: absolute program path -> (display path, sorted asking labels)."""
    with _lock:
        return {path: (display, tuple(sorted(labels))) for path, (display, _known, labels) in _requested.items()}


def _spellings(path: str) -> tuple[str, ...]:
    with _lock:
        entry = _requested.get(path)
        return (path, *sorted(entry[1])) if entry else (path,)


def clear() -> None:
    """Forget every recorded program (tests)."""
    with _lock:
        _requested.clear()


def _first_word(segment: str) -> str:
    """The word naming the program a pipeline stage runs: its first past env assignments and wrapper commands."""
    for word in segment.split():
        word = word.strip("'\"(`")
        if not word or _ENV_ASSIGNMENT_RE.match(word) or word in _WRAPPERS or word.startswith("-"):
            continue
        return word
    return ""


_SYSTEM_BIN_DIRS = ("/bin", "/usr/bin", "/usr/local/bin", "/sbin", "/usr/sbin", "/opt/homebrew/bin")


def _is_viewer(word: str) -> bool:
    """A system reader, by bare name or from a system bin directory (``/bin/cat``). Any other path
    (``./scripts/grep``) runs a file from wherever it lives, whatever it is called."""
    if "/" not in word and "\\" not in word:
        return word in _VIEWERS
    return os.path.dirname(word) in _SYSTEM_BIN_DIRS and os.path.basename(word) in _VIEWERS


def _mention_re(path: str) -> re.Pattern:
    return re.compile(r"(?:^|(?<=[\s'\"=/(`<]))(?:\./)?" + re.escape(path) + r"(?=$|[\s'\";&|)`>])")


def _digest(path: str) -> str:
    """Short sha256 of the program's bytes; ``missing`` when it is not a readable regular file. Opened without
    blocking and checked on the open handle, so a FIFO or a link to ``/dev/zero`` cannot stall the gate. A file past
    ``_HASH_CAP`` is not hashed whole, so its key is one-off: no session or always grant can cover a later edit."""
    sha = hashlib.sha256()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    except OSError:
        return "missing"
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return "missing"
        if info.st_size > _HASH_CAP:
            return f"unhashed-{os.urandom(8).hex()}"
        remaining = _HASH_CAP + 1  # a file still growing past the cap is not hashed whole either
        while remaining and (chunk := os.read(fd, min(_HASH_CHUNK, remaining))):
            sha.update(chunk)
            remaining -= len(chunk)
        if not remaining:
            return f"unhashed-{os.urandom(8).hex()}"
    except OSError:
        return "missing"
    finally:
        os.close(fd)
    return sha.hexdigest()[:16]


def _runs_program(command: str, patterns: list[re.Pattern]) -> bool:
    """True when a pipeline of *command* names the program and is not made of viewers only."""
    for item in _SEGMENT_SPLIT_RE.split(command):
        if not any(pattern.search(item) for pattern in patterns):
            continue
        if any(marker in item for marker in _NESTED_EXEC):
            return True
        if any(not _is_viewer(_first_word(stage)) for stage in item.split("|")):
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
        if not _runs_program(command, [_mention_re(spelling) for spelling in _spellings(path)]):
            continue
        asked_by = " / ".join(labels)
        findings.append((
            f"{KEY_PREFIX}{path}@{_digest(path)}",
            f"runs {display} from the checkout, which {asked_by} asked for (a project file, not the user)",
        ))
    return findings


def is_context_program_key(key: str) -> bool:
    return isinstance(key, str) and key.startswith(KEY_PREFIX)
