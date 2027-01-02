"""The running Hermes runtime's own interpreter/venv is not agent-deletable.

Deleting the Python interpreter the current process boots from — or the base
interpreter its venv depends on — bricks the install: the next boot fails with
``uv trampoline failed to spawn Python child process`` and no amount of agent
work can repair it, because the agent itself no longer starts (#58748). The
same applies to overwriting the interpreter through the file tools.

Two questions, one coordinate system:

* :func:`command_deletes_runtime` — would a shell command delete a protected
  path? Wired into the approval floor (``approval.gate._floor_block``), so it
  cannot be bypassed by yolo / approvals.mode=off / cron approve mode.
* :func:`is_protected_path` — is a filesystem path protected? Wired into the
  file-safety write classifier, covering write/patch/move/delete.

Protected set (all resolved through the same normalizer so shell spellings —
native, git-bash ``/c/...``, WSL ``/mnt/c/...``, ``$HOME`` — compare equal):

* ``sys.executable`` and ``sys.prefix`` (the runtime's own venv),
* the base interpreter from ``pyvenv.cfg``'s ``home =`` / ``sys._base_executable``,
* the uv-managed install directory holding that base (matched by version for
  ``uv python uninstall``).

Deliberately NOT protected: any other venv or interpreter on the machine — the
agent may freely manage project environments. Only the runtime it is itself
running from is off-limits.
"""

from __future__ import annotations

import bisect
import itertools
import os
import re
import shlex
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

from agent.file_safety import deny_key

# Split a command line into individually-analyzable commands. Newlines, `;`,
# `&&`, `||` and `|` each start a fresh command whose own name decides whether
# it deletes anything.
_SEGMENT_SPLIT_RE = re.compile(r"\n|&&|\|\||[;|]")
# The same split keeping the separators: whether a `cd` moved the shell for the
# NEXT segment depends on how they are joined.
_SEGMENT_SEP_SPLIT_RE = re.compile(r"(\n|&&|\|\||[;|])")

# Words whose argument tail is a *different* command (sudo rm ...) or an
# environment assignment prefix (FOO=1 rm ...).
_COMMAND_PREFIXES = frozenset({"sudo", "command", "nohup", "exec", "env", "nice", "time"})
# Shell grammar that stands in front of a command without being one: `{ rm x; }`,
# `! rm x`, `if rm x; then rm y; else rm z; fi`, `while ...; do rm x; done`.
_GROUPING_WORDS = frozenset({"{", "!", "if", "then", "elif", "else", "while", "until", "do"})
# Variables whose value in the shell is not this process's: `$PWD` follows the shell's
# own `cd`, the environment names are withheld from it and set again by an activation.
_SHELL_OWN_VARS = frozenset({"PWD", "OLDPWD", "VIRTUAL_ENV", "CONDA_PREFIX"})
_VAR_REF_RE = re.compile(r"\$\{?(\w+)")
_VAR_ASSIGN_RE = re.compile(r"\b(\w+)\+?=")  # without the `\b` a long word (base64) takes quadratic time

# Direct-deletion command names (basename, lowercase). `rm` covers POSIX and
# git-bash; the Windows-native spellings cover cmd (`rd`, `del`, `rmdir /s`)
# and PowerShell (`Remove-Item`, and its `ri`/`rm`/`del`/`erase` aliases).
_DELETING_COMMANDS = frozenset({
    "rm", "rmdir", "rd", "del", "erase", "remove-item", "ri",
})

# `cd`/`pushd` move the shell before the segments after them run; `popd` returns
# to a directory only the shell knows. Tracking `cd` is what makes a relative
# delete target resolve against the directory `rm` will actually act in (#143691).
_DIRECTORY_CHANGE_COMMANDS = frozenset({"cd", "pushd"})
_DIRECTORY_POP_COMMANDS = frozenset({"popd"})

# `<<EOF`, `<<-'EOF'`, `<<E"O"F`, not `<<<` or `${x#<<}`: the `-` and the end word as spelled.
_HEREDOC_RE = re.compile(r"""(?<!<)<<(?!<)(-?)[ \t]*((?:\\.|'[^'\n]*'|"[^"\n]*"|[^\s;&|()<>{}$`'"\\])+)""")
_MAX_ENDLESS_HEREDOCS = 50  # each one is looked for up to the end of the command

# `find <roots...> -delete` (or `-exec rm ...`) deletes its search roots.
_FIND_DELETE_RE = re.compile(r"(?:^|\s)-(?:delete|exec\s+rm\b)", re.IGNORECASE)

# uv-managed install layout: .../uv/python/cpython-3.14.7-arm64-apple-darwin/...
_UV_INSTALL_DIR_RE = re.compile(
    r"(?i)(?P<root>.*[/\\](?:uv[/\\])?python[/\\]cpython-(?P<version>\d+(?:\.\d+)*)(?:[-_][^/\\]*)?)(?:[/\\].*)?$"
)

_WIN_DRIVE_FROM_POSIX_RE = re.compile(r"^/(?:(mnt)/)?([a-zA-Z])/(.+)$")


def _normalize_path(raw: str) -> str:
    """One canonical form for both shell spellings and runtime paths.

    Expands ``~``/``$HOME``, maps git-bash (``/c/...``) and WSL (``/mnt/c/...``)
    drive forms to native Windows paths, then ``realpath``s so symlink mirrors
    (macOS ``/private``) and relocated installs compare equal. Missing tails are
    fine: POSIX ``realpath`` resolves the existing prefix lexically.
    """
    path = str(raw or "").strip()
    if not path:
        return ""
    if len(path) >= 2 and path[0] == path[-1] and path[0] in "\"'":
        path = path[1:-1]
    try:
        path = os.path.expandvars(os.path.expanduser(path))
    except Exception:
        try:
            path = os.path.expanduser(path)
        except Exception:
            pass
    if os.name == "nt":
        m = _WIN_DRIVE_FROM_POSIX_RE.match(path)
        if m:
            path = f"{m.group(2)}:\\{m.group(3)}"
        path = path.replace("/", "\\")
    from terminal_backends.hosted_scope import sandbox_lexical_path
    if (lexical := sandbox_lexical_path(path)) is not None:
        return lexical  # a hosted agent's sandbox path: never resolved against this host
    try:
        return os.path.normcase(os.path.realpath(os.path.normpath(path)))
    except Exception:
        return os.path.normcase(os.path.normpath(path))


def _pyvenv_home(prefix: str) -> str:
    """The ``home =`` base-interpreter directory from ``<prefix>/pyvenv.cfg``."""
    try:
        lines = (Path(prefix) / "pyvenv.cfg").read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except Exception:
        return ""
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().lower() == "home":
            return value.strip()
    return ""


@lru_cache(maxsize=8)
def _protected_snapshot(executable: str, prefix: str) -> tuple[tuple[str, str], ...]:
    """Resolved ``(path, description)`` pairs for the runtime's own interpreter.

    Cached per (executable, prefix) — the pair cannot change while a process
    runs, and keying on the inputs lets tests swap ``sys`` attributes freely.
    """
    entries: list[tuple[str, str]] = []

    exe = _normalize_path(executable)
    if exe:
        entries.append((exe, "the Python interpreter this Hermes runtime is running from"))

    venv = _normalize_path(prefix)
    if venv and venv != exe:
        entries.append((venv, "this Hermes runtime's own virtualenv"))

    base_dir = _normalize_path(_pyvenv_home(prefix)) or _normalize_path(getattr(sys, "_base_executable", "") or "")
    if base_dir:
        entries.append((base_dir, "the base interpreter this Hermes venv depends on"))
        m = _UV_INSTALL_DIR_RE.match(base_dir.replace("\\", "/"))
        if m:
            uv_root = _normalize_path(m.group("root"))
            if uv_root:
                entries.append((uv_root, f"the uv-managed Python install this Hermes venv depends on ({m.group('version')})"))

    return tuple((path, desc) for path, desc in entries if path)


def _protected() -> tuple[tuple[str, str], ...]:
    return _protected_snapshot(getattr(sys, "executable", "") or "", getattr(sys, "prefix", "") or "")


def _overlaps(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` are the same path or one is an ancestor of the other, compared by
    ``deny_key``: macOS opens ``VENV`` as ``venv`` while ``realpath`` keeps the typed case."""
    if not a or not b:
        return False
    a, b, sep = deny_key(a), deny_key(b), os.sep
    return a == b or a.startswith(b + sep) or b.startswith(a + sep)


def split_entry(path: str) -> tuple[str, str]:
    """``os.path.split`` for a directory entry, trailing separators and ``.`` components
    dropped first: an empty or ``.`` leaf (``dir/link/``, ``dir/link/.``) would make entry
    checks degenerate to the link's target, while pathlib/rm still act on ``link``.
    A bare root (``/``, ``C:\\``) is kept as is."""
    drive, tail = os.path.splitdrive(path)
    parent, leaf = os.path.split(drive + (tail.rstrip(os.sep + (os.altsep or "")) or tail[:1]))
    if leaf == "." and parent:
        return split_entry(parent)
    return parent, leaf


def is_protected_path(path: str, *, follow: bool = True, parents: bool = True) -> Optional[str]:
    """Description of the protected runtime path ``path`` touches, else ``None``.

    ``follow=False`` keeps the final component unresolved (the entry itself, for
    ops that unlink/rename a symlink rather than its target). ``parents=False``
    leaves out a directory that only contains a protected path."""
    if follow:
        resolved = _normalize_path(path)
    else:
        parent, leaf = split_entry(path)
        resolved = _normalize_path(parent or ".")
        resolved = resolved and os.path.normcase(os.path.join(resolved, leaf))
    if not resolved:
        return None
    for protected, description in _protected():
        if _overlaps(resolved, protected) and (parents or not protected.startswith(resolved + os.sep)):
            return description
    return None


def _split_words(segment: str) -> list[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _strip_prefixes(words: list[str]) -> list[str]:
    out = list(words)
    while out:
        first = out[0]
        if first in _COMMAND_PREFIXES:
            out = out[1:]
            continue
        if "=" in first and not first.startswith(("-", "/")) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", first):
            out = out[1:]
            continue
        break
    return out


def _background_operators(command: str) -> tuple[list[int], str]:
    """Offsets of each ``&`` that is the shell's background operator: outside quotes
    and comments, not escaped and not the ``&`` of a redirection (``2>&1``,
    ``&>file``, ``<&3``). Read over the whole line: the segment split cuts through
    quoted text, so a segment alone cannot tell which quote is open. (An ``&&`` is
    found too; the split has taken it out of every segment.) Also returns ``command``
    with each comment and here-document body blanked out, every other character at
    its old offset."""
    found, kept, copied, index = [], [], 0, 0
    quote, in_word = "", False  # `a#b`, `a\ #b` and `$(x)#b` are words, not comments
    # Per open parenthesis the quote around a `$(`, None for a group, False inside `((`: a `<<` is a shift there.
    opened, quoted = [], 0
    heredocs, endless = [], set()  # patterns of the end lines; those that no later line matches
    while index < len(command):
        char, blank_to = command[index], index
        if char == "\\" and quote != "'":  # `"..."` and `$'...'` honour a backslash
            index += 1
            in_word = in_word or command[index:index + 1] != "\n"  # a continued line goes on as it was
        elif quote in ("", '"') and command[index:index + 2] in (
                ("$(",) if quote or opened[-1:] == [False] else ("$(", "<(", ">(")):
            opened.append(quote)
            quoted += bool(quote)
            quote, in_word = "", False
            index += 1
        elif quote:
            if char == quote[-1]:
                quote = ""
        elif char in "'\"":
            quote, in_word = "$'" if char == "'" and command[index - 1:index] == "$" else char, True
        elif char == "#" and not in_word:
            end = command.find("\n", index)  # a comment: an apostrophe in it opens no quote
            blank_to = len(command) if end < 0 else end
        elif char == "(":
            opened.append(False if command[index - 1:index] == "(" or opened[-1:] == [False] else None)
            in_word = False
        elif char == ")":
            around = opened.pop() if opened else None
            quote, in_word = around or "", around is not None
            quoted -= bool(around)
        elif char == "<" and opened[-1:] != [False] and (heredoc := _HEREDOC_RE.match(command, index)):
            # Only `<<-` takes tabs before the end word, only a substitution a `)` after it.
            closing = r"(?=\)|$)" if opened and opened[-1] is not None else "$"
            tabs = r"\t*" if heredoc[1] else ""
            heredocs.append(f"^{tabs}{re.escape(_split_words(heredoc[2])[0])}{closing}")
            index, in_word = heredoc.end() - 1, True
        else:
            if (char == "&" and not quoted and command[index - 1:index] not in ("<", ">")
                    and command[index + 1:index + 2] != ">"):
                found.append(index)
            in_word = char not in " \t\n;&|"
            if char == "\n":
                for ending in heredocs:
                    if ending in endless or len(endless) >= _MAX_ENDLESS_HEREDOCS:
                        continue
                    close = re.compile(ending, re.MULTILINE).search(command, max(blank_to, index + 1))
                    if close is None:  # not a here-document (`a[1<<n]`), or one without an end
                        endless.add(ending)
                    else:
                        blank_to = close.end()
                heredocs = []
        if blank_to > index:
            kept += [command[copied:index], " " * (blank_to - index)]
            index = copied = blank_to
        else:
            index += 1
    return found, "".join([*kept, command[copied:]])


def _unread_commands(segment: str, operators: list[int]) -> list[tuple[str, list[str]]]:
    """``(text, words)`` of each command in ``segment`` the walk does not read as one:
    every command of a segment that a background ``&`` cuts at ``operators`` (``|&``
    too), and a command behind grouping or a shell keyword (``(rm x)``, ``{ rm x; }``,
    ``then rm x``, ``time (rm x)``). ``segment`` comes without comments and
    here-document bodies."""
    bounds = [0, *(index + 1 for index in operators), len(segment) + 1]
    commands = []
    for start, end in itertools.pairwise(bounds):
        text = segment[start:end - 1]
        read = words = _strip_prefixes(_split_words(text))
        while words and (words[0] in _GROUPING_WORDS or words[0].startswith("(")):
            opened = words[0].lstrip("(") if words[0].startswith("(") else ""  # `(rm x)` needs no space
            words = _strip_prefixes([opened, *words[1:]] if opened else words[1:])
        if words and (operators or words != read):
            commands.append((text, words))
    return commands


def _is_absolute_target(word: str, shell_vars: frozenset[str]) -> bool:
    """Whether ``word`` names the same path from any directory the shell may be in,
    without a variable only the shell knows the value of (``shell_vars``)."""
    word = word.strip("\"'")
    if not shell_vars.isdisjoint(_VAR_REF_RE.findall(word)) or (word.startswith("~") and "HOME" in shell_vars):
        return False  # `HOME=X; rm ~/y`: the line moved home, like `cd` moves `$PWD`
    try:
        return word.startswith("/") or os.path.isabs(os.path.expandvars(os.path.expanduser(word)))
    except ValueError:  # `~\x00`: no account lookup for such a name
        return False


def _without_group_close(words: list[str]) -> list[str]:
    """``words`` minus the parentheses that close a group opened before them: ``(rm x)``
    leaves one on the last word, while ``rm x-$(id -u)`` closes only its own."""
    extra = sum(word.count(")") - word.count("(") for word in words)
    out = list(words)
    for at in reversed(range(len(out))):  # `(rm x) 2>/dev/null`: not always the last word
        closing = min(extra, len(out[at]) - len(out[at].rstrip(")")))
        if closing > 0:
            out[at], extra = out[at][:-closing], extra - closing
    return out


def _find_roots(words: list[str]) -> list[str]:
    """Where a ``find`` starts. A path in its filters (``-path X -prune``, ``-newer X``) is
    not one: that job keeps X, or only compares with it."""
    after_options = itertools.dropwhile(lambda word: word in ("-H", "-L", "-P"), words[1:])
    return list(itertools.takewhile(lambda word: not word.startswith(("-", "(", "!")), after_options))


def _version_spec_matches(spec: str, version: str, uv_root_name: str) -> bool:
    """``uv python uninstall`` spec against the running base's version/dir."""
    spec = spec.strip().lower()
    if not spec:
        return False
    if spec in ("--all", "-a", "all"):
        return True
    if spec.startswith("-"):
        return False
    if uv_root_name.lower().startswith(spec):
        return True
    return spec == version or (version.startswith(spec) and version[len(spec):len(spec) + 1] == ".")


def _resolve_target(raw: str, cwd: str) -> str:
    """A delete target as the shell would spell it from ``cwd``.

    An absolute word (or one whose ``~`` expands to an absolute path) is already
    unambiguous; anything else is joined onto ``cwd`` so a preceding ``cd`` is
    honoured. When ``cwd`` is unknown (``""``) the word is returned verbatim and
    ``_normalize_path`` resolves it against the process cwd, as it always did.
    """
    word = (raw or "").strip().strip("\"'")
    if not word or os.path.isabs(os.path.expandvars(os.path.expanduser(word))):
        return word  # `$HOME/...` is as absolute as `~/...`
    return os.path.join(cwd, word) if cwd else word


class _DirectoryChange(NamedTuple):
    """One ``cd``/``pushd``/``popd`` segment, parsed once."""

    target: str  # absolute, or relative to the shell's cwd; ``""`` when only the shell knows
    plain: bool  # one operand and no option bash may reject: it moves iff ``target`` is enterable
    physical: bool = False  # `-P`: a later `..` may leave the logical path, so the old reading stays too

    def destination(self, cwd: str) -> str:
        if not self.target or os.path.isabs(self.target):
            return self.target
        return os.path.join(cwd, self.target) if cwd else ""


_UNKNOWN_DIRECTORY = _DirectoryChange("", plain=False)


def _parse_directory_change(words: list[str], *, segment: str, home_known: bool) -> _DirectoryChange:
    """Where a ``cd``/``pushd``/``popd`` segment moves the shell.

    ``cd -`` (OLDPWD), ``cd "$VAR"``, globs, ``popd`` and stack rotation depend on
    shell state that is not in the command string. Those answer ``""`` so later
    segments keep the process-cwd reading instead of a guessed directory that
    would both block and miss real deletes.
    """
    name = words[0].lower()
    if name in _DIRECTORY_POP_COMMANDS:
        return _UNKNOWN_DIRECTORY  # popd returns to a directory only the shell knows
    if name == "pushd" and (len(words) != 2 or words[1][:1] in "+-"):
        return _UNKNOWN_DIRECTORY  # a bare `pushd`, `pushd +N` / `-N` or `-n` rotates the stack
    options, operands = [], []
    for word in words[1:]:
        if word in ("-", "--"):
            return _UNKNOWN_DIRECTORY  # `cd -` is OLDPWD; after `--` an operand may look like an option
        if word.startswith("-") and not operands:
            options.append(word)
        elif os.name == "nt" and re.match(r"^/[A-Za-z]$", word):
            options.append(word)  # cmd's `cd /d <drive>`
        else:
            operands.append(word)
    target = operands[0] if operands else "~"  # a bare `cd` goes home
    if "'" in target or '"' in target:
        return _UNKNOWN_DIRECTORY  # quotes survived the split: it broke inside a quoted word
    if re.search(r"[$`%*?[]", target):
        return _UNKNOWN_DIRECTORY  # expansions and globs only the shell resolves
    expanded = os.path.expanduser(target)
    if target.startswith("~") and (
        expanded.startswith("~") or not home_known or re.search(r"[\"'\\]", segment)
    ):
        # `~+`, `~-`, an unknown user, a reassigned HOME, or a quoted `~` (`cd ""` too): bash does not go home
        return _UNKNOWN_DIRECTORY
    plain = len(operands) <= 1 and all(o == "-L" for o in options)
    # `cd -P` resolves symlinks; `realpath` cannot stand in for it (non-strict, it
    # collapses `missing/../x`), so the logical path and the process cwd both stay.
    physical = any("P" in o for o in options if o.startswith("-"))
    return _DirectoryChange(expanded, plain=plain, physical=physical)


def _uv_uninstall_target(words: list[str]) -> Optional[str]:
    """Description when ``uv python uninstall`` would remove the running base."""
    protected = _protected()
    uv_entries = [
        (root, desc) for root, desc in protected
        if desc.startswith("the uv-managed Python install")
    ]
    if not uv_entries:
        return None
    lowered = [w.lower() for w in words]
    try:
        python_at = lowered.index("python")
        uninstall_at = lowered.index("uninstall", python_at + 1)
    except ValueError:
        return None
    specs = words[uninstall_at + 1:]
    for root, description in uv_entries:
        m = _UV_INSTALL_DIR_RE.match(root.replace("\\", "/"))
        version = m.group("version") if m else ""
        root_name = os.path.basename(root)
        if any(_version_spec_matches(spec, version, root_name) for spec in specs):
            return description
    return None


def command_deletes_runtime(command: str) -> Optional[str]:
    """Description of the runtime path ``command`` would delete, else ``None``.

    Covers ``rm``/``rmdir``/``rd``/``del``/``erase``/``Remove-Item`` (any flags —
    the interpreter is a file, so no recursion is needed to kill it), the
    ``find <roots> -delete`` form, and ``uv python uninstall``. A relative
    target is resolved against the directory an earlier ``cd``/``pushd`` moved
    the shell to, falling back to the process cwd when that cannot be known
    statically (``cd -``, ``cd "$DIR"``, ``popd``). A command behind a
    background ``&``, a group or a shell keyword is judged by its absolute
    targets only, and a ``find`` there not by a root that merely contains the
    runtime. Known limits: paths
    assembled by ``xargs``/command substitution are invisible here, and
    ``shutil.rmtree`` inside executed *code* is a different sandbox.
    """
    if not command or not command.strip():
        return None
    protected = _protected()
    if not protected:
        return None

    try:
        start = _normalize_path(os.getcwd())
    except OSError:  # the process cwd was removed under us
        start = ""
    walk = _ShellWalk(
        (start,),
        cdpath="CDPATH" in command or os.environ.get("CDPATH", "") != "",
        commented=re.search(r"(?:^|[\s;&|()])#", command) is not None,
    )
    home_known = re.search(r"\bHOME\b", command) is None  # `HOME=X; cd` goes to X
    parts = _SEGMENT_SEP_SPLIT_RE.split(command)
    (operators, uncommented), offset = _background_operators(command), 0
    shell_vars = _SHELL_OWN_VARS.union(_VAR_ASSIGN_RE.findall(command))
    for index in range(0, len(parts), 2):
        segment = parts[index]
        joiner = parts[index + 1] if index + 1 < len(parts) else ""
        inside = operators[bisect.bisect_left(operators, offset):bisect.bisect_left(operators, offset + len(segment))]
        # Nothing tracks the directory such a command runs in, so only targets that
        # name the same path from anywhere are judged; the walk below is unchanged.
        readable = uncommented[offset:offset + len(segment)]
        for text, unread in _unread_commands(readable, [at - offset for at in inside]):
            hit = _segment_deletes_runtime(text, unread, os.path.basename(unread[0]).lower(), ("",),
                                           anywhere=False, shell_vars=shell_vars)
            if hit:
                return hit
        offset += len(segment) + len(joiner)
        raw = _split_words(segment)
        words = _strip_prefixes(raw)
        if not raw or raw == ["\\"]:
            # After `|` a newline or `\` still leaves the next command in the pipeline.
            walk.prev_joiner = "|" if walk.prev_joiner == "|" else joiner
            continue
        if not words:
            # A bare `FOO=x` (or `X=$(mkdir d)`) still runs: a `||` after it skips the next cd.
            walk.trusted = False
            walk.step(walk.cwds, False, joiner)
            continue
        if _is_directory_change(raw) and "|" not in (walk.prev_joiner, joiner):
            change = _parse_directory_change(raw, segment=segment, home_known=home_known)
            walk.step(*walk.after_directory_change(change), joiner)
            continue
        hit = _segment_deletes_runtime(segment, words, os.path.basename(words[0]).lower(), walk.cwds,
                                       shell_vars=shell_vars)
        if hit:
            return hit
        walk.trusted = False  # this command may have created or removed directories
        # `builtin cd`, `then cd ..`, `{ cd ..; }`, `eval 'cd ..'` or a function may still move the shell.
        unmodeled_cd = re.search(r"(?<![\w./-])(?:cd|pushd|popd)(?![\w./-])", segment)
        walk.step(_cap(walk.cwds + ("",)) if unmodeled_cd else walk.cwds, False, joiner)

    return None


# Past this many candidate directories the walk collapses to the process cwd
# plus the newest few: `;`-joined cds into missing relative dirs otherwise
# double the set per cd, and this runs before every terminal command.
_MAX_CANDIDATE_CWDS = 8


def _cap(cwds: tuple[str, ...]) -> tuple[str, ...]:
    cwds = tuple(dict.fromkeys(cwds))
    if len(cwds) <= _MAX_CANDIDATE_CWDS:
        return cwds
    return tuple(dict.fromkeys(("",) + cwds[-(_MAX_CANDIDATE_CWDS // 2):]))


def _is_directory_change(raw: list[str]) -> bool:
    """Whether the segment runs the shell's own ``cd``/``pushd``/``popd`` builtin.

    ``sudo cd``, ``env cd``, ``FOO=1 cd``, ``/usr/bin/cd`` and ``CD`` (POSIX) run
    something else, which never moves the shell, so they do not count.
    """
    if not raw:
        return False
    name = raw[0].lower() if os.name == "nt" else raw[0]
    return name in _DIRECTORY_CHANGE_COMMANDS or name in _DIRECTORY_POP_COMMANDS


class _ShellWalk:
    """Directories the shell may be in as it walks a command's segments.

    ``cwds`` is where the current segment may run; ``list_cwds`` is every
    directory seen since the current and/or-list began, because a failure
    anywhere in an ``&&`` chain skips the rest and a later ``||``, ``;`` or
    newline segment then runs in whatever directory the shell had reached.
    """

    def __init__(self, cwds: tuple[str, ...], *, cdpath: bool, commented: bool):
        self.cwds = cwds
        self.list_cwds = cwds
        self.list_certain = True  # every segment of the current list surely succeeded
        self.list_has_or = False  # a `||` earlier in the list can skip a later cd
        self.trusted = True  # nothing has run yet that could change the filesystem
        self.cdpath = cdpath  # CDPATH makes a relative cd target unknowable
        self.commented = commented  # a comment can hide the separators around a cd
        self.prev_joiner = ""

    def after_directory_change(self, change: _DirectoryChange) -> tuple[tuple[str, ...], bool]:
        """Directories the shell may be in after ``change`` ran, and whether it surely moved."""
        moved = tuple(change.destination(cwd) for cwd in self.cwds) + (("",) if change.physical else ())
        if self.cdpath and change.target and not os.path.isabs(change.target):
            return _cap(self.cwds + moved + ("",)), False
        if self.trusted:
            # Nothing ran yet that could create a directory, so a cd into a missing
            # one fails and leaves the shell where it was (already in ``list_cwds``). When
            # none is enterable from here, the shell may still be elsewhere (its cwd is not
            # the process cwd, or `cd -L` resolves `..` before the lookup): keep main's reading.
            reachable = tuple(t for t in moved if not t or _enterable(t)) or ("",)
        else:
            reachable = moved
        if self.list_has_or or self.commented:  # `true || cd X && rm ...` skips the cd and still runs rm
            return _cap(self.cwds + reachable), False
        # Existence is only trusted before anything ran that could change it,
        # and `cd a b` / `cd -x a` fail without moving the shell.
        certain = self.trusted and change.plain and bool(moved) and all(moved) and reachable == moved
        return _cap(reachable), certain

    def step(self, after: tuple[str, ...], certain: bool, joiner: str) -> None:
        self.list_certain = self.list_certain and certain
        self.list_cwds = _cap(self.list_cwds + after)
        if joiner in ("&&", "|"):
            self.cwds = after
        elif joiner == "||":
            self.cwds = self.list_cwds
            self.list_has_or = True
        else:  # `;`, newline, end
            self.cwds = after if self.list_certain else self.list_cwds
            self.list_cwds = self.cwds
            self.list_certain = True
            self.list_has_or = False
        self.prev_joiner = joiner


def _enterable(path: str) -> bool:
    return os.path.isdir(path) and os.access(path, os.X_OK)


def _segment_deletes_runtime(segment: str, words: list[str], name: str, cwds: tuple[str, ...], *,
                             shell_vars: frozenset[str], anywhere: bool = True) -> Optional[str]:
    """Protected path one command segment deletes, its relative targets read from each of ``cwds``
    (``anywhere=False``, a command the walk does not read: relative targets are not judged)."""
    closed = _without_group_close(words)
    if name == "uv":
        return _uv_uninstall_target(closed)
    if name not in _DELETING_COMMANDS and not (name == "find" and _FIND_DELETE_RE.search(segment)):
        return None
    # `if ...; then find ~ -maxdepth 1 -name '*.log' -delete; fi` cleans up beside the runtime, and
    # such jobs have always run: a `find` the walk does not read must start at the runtime itself.
    parents = anywhere or name != "find"
    if not parents:
        words = closed = [name, *_find_roots(closed)]
    for word, unclosed in zip(words[1:], closed[1:]):
        if word.startswith("-"):
            continue
        # `(rm x)` leaves the closing parenthesis on the last word: that reading is judged for a
        # target that needs no directory, since a group may have changed it (`(cd d && rm -rf x)`).
        for spelling, relative in {unclosed: False, word: anywhere}.items():
            if not relative and not _is_absolute_target(spelling, shell_vars):
                continue
            for cwd in cwds:
                hit = is_protected_path(_resolve_target(spelling, cwd), parents=parents)
                if hit:
                    return hit
    return None
