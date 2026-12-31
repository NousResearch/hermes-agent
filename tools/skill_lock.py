"""User skill locks, enforced on every agent write path.

``hermes curator lock <skill>`` (or the Desktop lock switch) records ``locked: true`` beside
``pinned`` in the profile's ``skills/.usage.json``. While a skill is locked the agent cannot change
it: ``skill_manage`` refuses every mutating action, ``write_file``/``patch`` refuse any path inside
the skill's directory, and ``terminal`` refuses commands that write there. The lock record itself
is protected the same way, and the agent cannot run ``hermes curator unlock``. The user's own edits
(Desktop editor, their own editor, the CLI) are not gated.

The terminal check reads the command's write targets (redirections, tee, cp/mv/rm/sed -i and
friends, git in the skill's tree or on a repository inside it, ``cd`` into it, inline interpreter code naming it). It is a
policy check, not a sandbox: a script that writes there through its own logic is not seen.
"""

from __future__ import annotations

import contextlib
import glob
import itertools
import os
import re
import shlex
from pathlib import PurePath
from typing import Iterable, Iterator

from agent.skill_utils import get_all_skills_dirs

try:
    from agent.skill_utils import iter_skill_index_entries
except ImportError:  # agent.skill_utils was loaded before an update: guard with the walk it has
    from agent.skill_utils import iter_skill_index_files as iter_skill_index_entries

# Verbs whose every path operand is written (or removed/renamed).
_WRITES_EVERY_OPERAND = frozenset({
    "rm", "rmdir", "truncate", "shred", "touch", "chmod", "chown", "chgrp", "chattr",
    "setfacl", "mkdir", "mv", "patch", "dos2unix", "unix2dos", "xattr", "ed", "ex", "vi", "vim",
    "nvim", "nano", "emacs", "remove-item", "del", "erase", "rd", "set-content", "add-content",
    "clear-content", "out-file", "new-item", "move-item", "move", "rename-item", "ren", "tee-object",
    "icacls", "attrib"})
# Verbs that write only to their LAST operand (the destination).
_WRITES_LAST_OPERAND = frozenset({"cp", "install", "ln", "rsync", "scp", "copy-item", "copy", "xcopy", "robocopy"})
# Verbs that reach INTO a directory operand recursively, so an ancestor of a locked skill counts.
_RECURSIVE = frozenset({
    "rm", "mv", "chmod", "chown", "chgrp", "chattr", "setfacl", "rsync", "find",
    "remove-item", "del", "erase", "rd", "move-item", "move", "rename-item", "ren"})
# cmd copy verbs take /switches anywhere, often after the destination.
_CMD_COPIES = frozenset({"copy", "xcopy", "robocopy"})
_CMD_SWITCH = re.compile(r"^//?-?[A-Za-z0-9]+[+-]?(?::.*)?$")  # also /-Y, /LOG+:FILE
# `rmdir` empties a tree only when told to (cmd `/s`, PowerShell `-Recurse`).
_RMDIR_TREE_FLAGS = frozenset({"/s", "//s", "-recurse", "-r"})
# Copy-Item and New-Item parameters that take no value; any other parameter is followed by its value.
_CMDLET_SWITCHES = ("-recurse", "-force", "-container", "-passthru", "-whatif", "-confirm", "-verbose", "-debug")
_INPLACE_EDITORS = frozenset({"sed", "perl", "ruby"})
_GIT_MUTATIONS = frozenset({
    "add", "am", "apply", "checkout", "clean", "commit", "merge", "mv", "pull", "rebase", "reset",
    "restore", "revert", "rm", "stash", "switch", "cherry-pick"})
_GIT_CONFIG_READS = frozenset({
    "-l", "--list", "--get", "--get-all", "--get-regexp", "--get-urlmatch", "--get-color", "--get-colorbool"})
_GIT_CONFIG_CHANGES = frozenset({
    "--add", "--replace-all", "--unset", "--unset-all", "--rename-section", "--remove-section", "-e", "--edit"})
_INTERPRETERS = re.compile(
    r"^(?:python[0-9.]*|node|nodejs|deno|bun|ruby|perl|php|bash|sh|zsh|dash|ksh|pwsh|powershell)$")
_WRAPPERS = frozenset({"sudo", "env", "command", "builtin", "exec", "nohup", "setsid", "time", "nice", "xargs"})
# Inline code that writes: open() with a write/append/create mode, pathlib/fs write calls, deletes,
# renames, copies, and shell write forms. A plain open(path) / read stays allowed.
_WRITEISH_CODE = re.compile(
    r"open\s*\([^)]*['\"][rbt]*[wax+][^'\"]*['\"]|\.write(?:_text|_bytes|lines)?\s*\(|"
    r"\b(?:unlink|rmtree|removedirs|remove|rmdir|rename|truncate|chmod|chown|mkdir|makedirs|symlink|"
    r"copyfile|copytree|copy2?|move|touch)\s*\(|\bos\.replace\s*\(|\.replace\s*\(\s*(?:Path|['\"]/)|"
    r"(?:write|append)File(?:Sync)?|(?:rm|unlink|rename|mkdir|copyFile|cp)Sync|"
    r"(?:^|[\s;|&])>{1,2}|\bsed\s+-i|\b(?:mv|rm|cp|tee|touch)\s", re.IGNORECASE)
_SEPARATORS = frozenset({";", "&", "&&", "|", "||", "(", ")", "|&", ";;"})


def _skill_usage():
    from tools import skill_usage
    return skill_usage


def _skill_dirs(names: set[str] | None) -> list[tuple[str, str]]:
    """``(name, path)`` of skills in the active profile from ONE walk of the skills dirs; *names*
    limits the result to them (None = every skill). A name carried by several distinct real
    directories yields one entry per directory, and a skill met through a link yields its real
    directory and the place it is linked in. Locks are keyed by directory name, so no
    frontmatter is read and a skill whose SKILL.md link lost its target stays guarded."""
    if names is not None and not names:
        return []
    found: set[tuple[str, str]] = set()
    for base in get_all_skills_dirs():
        if not base.is_dir():
            continue
        real_base = os.path.realpath(base)
        for skill_md in iter_skill_index_entries(base, "SKILL.md"):
            name = skill_md.parent.name
            if names is not None and name not in names:
                continue
            found.add((name, os.path.realpath(skill_md.parent)))
            # A command can name a linked skill by its place under the skills dir instead.
            found.add((name, os.path.normpath(os.path.join(real_base, os.path.relpath(skill_md.parent, base)))))
    return sorted(found)


def _guard_state() -> tuple[list[tuple[str, str]], str | None]:
    """The locked skills, plus the read error when the sidecar exists but cannot be read or parsed.
    The guards then fail CLOSED over every skill in the profile: an unknown lock set is not "nothing is
    locked", and ``locked_skill_names`` keeps its best-effort answer for the listings (#147986)."""
    try:
        names = set(_skill_usage().locked_skill_names(strict=True))
    except (OSError, ValueError) as e:  # json.JSONDecodeError subclasses ValueError
        return [], str(e) or type(e).__name__
    return _skill_dirs(names), None


def is_locked_skill(name: str, locked_names: Iterable[str] | None = None) -> bool:
    """Whether *name* (directory, ``cat/name`` or frontmatter name) is locked. Locks are keyed by
    directory name, while curator rows and some callers carry the frontmatter name."""
    names = set(_skill_usage().locked_skill_names() if locked_names is None else locked_names)
    if not names:
        return False
    if name in names or os.path.basename(name) in names:
        return True
    from tools.skill_manager_tool import _find_skill
    found = _find_skill(name)
    return bool(found) and found["path"].name in names


def _record_path() -> str:
    return os.path.realpath(_skill_usage()._usage_file())


def _inside(path: str, root: str) -> bool:
    path, root = os.path.normcase(path), os.path.normcase(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def skill_refusal(name: str) -> str:
    return (f"Skill '{name}' is locked by the user, so the agent cannot change it: skill_manage, "
            f"write_file, patch and terminal all refuse. Don't retry or work around it (no copying it "
            f"under another name); tell the user what you would change. They can unlock it with "
            f"`hermes curator unlock {name}` or the lock switch in Desktop.")


RECORD_REFUSAL = ("skills/.usage.json holds the user's skill locks, so the agent cannot change it "
                  "while any skill is locked.")
UNREADABLE_RECORD_REFUSAL = (
    "skills/.usage.json holds the user's skill locks but cannot be read right now ({detail}), so the "
    "agent cannot tell which skills are locked and refuses to change any of them. Don't retry or work "
    "around it (no copying a skill under another name); tell the user their lock record is damaged — "
    "repairing or deleting that file restores the guards.")
UNLOCK_REFUSAL = ("Only the user can unlock a skill. Ask them to run `hermes curator unlock <skill>` "
                  "themselves or use the lock switch in Desktop.")


def _skills_roots() -> list[str]:
    return [os.path.realpath(d) for d in get_all_skills_dirs()]


def _hit(path: str, locked: list[tuple[str, str]], record: str, *, ancestor: str = "") -> str | None:
    """Refusal text when *path* is the lock record or inside a locked skill. ``ancestor="any"`` also
    counts a directory ABOVE a locked skill (recursive deletes/moves); ``ancestor="skills"`` counts it
    only inside a skills root (a recursive copy or extraction there can merge into the skill)."""
    real = os.path.realpath(path)
    if os.path.normcase(real) == os.path.normcase(record) or (ancestor == "any" and real != os.sep and _inside(record, real)):
        return RECORD_REFUSAL
    # A link INSIDE a locked skill resolves elsewhere, yet writing through it changes the skill:
    # judge the path as written and the entry's own place (parent resolved, last component kept) too.
    plain = os.path.abspath(path)
    spots = (real, plain, os.path.join(os.path.realpath(os.path.dirname(plain)), os.path.basename(plain)))
    # Named through another way into the skill, such a link sits further up the path: every folder
    # the path passes counts.
    passed = [os.path.realpath(parent) for parent in PurePath(plain).parents]
    for name, root in locked:
        if any(_inside(spot, root) for spot in (*spots, *passed)):
            return skill_refusal(name)
        if ancestor and real != os.sep and _inside(root, real) and (
                ancestor == "any" or any(_inside(spot, r) for r in _skills_roots() for spot in spots)):
            return skill_refusal(name)
    return None


def _entries_on_the_way(path: str) -> set[str]:
    """Every directory entry the system passes to reach *path*, each by its own place (parent
    resolved, name kept): the folders above it, the links among them and what those pass in turn."""
    entries: set[str] = set()
    todo = [os.path.abspath(path)]
    while todo:
        step = PurePath(todo.pop())
        for part in (step, *step.parents):
            entry = os.path.join(os.path.realpath(part.parent), part.name)
            if entry not in entries:
                entries.add(entry)
                if os.path.islink(entry):
                    todo.append(os.path.join(os.path.dirname(entry), os.readlink(entry)))
    return entries


def _unlink_refusal(path: str, locked: list[tuple[str, str]], record: str) -> str | None:
    """`unlink` takes away one directory entry and never what it points to, so above a locked skill
    only an entry on the way to it (or to the lock record) counts, not a shortcut from elsewhere."""
    entry = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
    if os.path.islink(entry):  # it cannot take away a real folder
        if entry in _entries_on_the_way(str(_skill_usage()._usage_file())):
            return RECORD_REFUSAL
        for name, root in locked:
            if entry in _entries_on_the_way(root):
                return skill_refusal(name)
    return _hit(path, locked, record)


def path_refusal(paths: Iterable[str]) -> str | None:
    """write_file/patch guard: refusal text when any path lands in a locked skill or the lock record.
    An unreadable lock record is unknown ground: every skill is judged locked, and the refusal says so."""
    locked, unreadable = _guard_state()
    if unreadable:
        locked = _skill_dirs(None)  # the lock set is unknown: judge every skill in the profile as locked
    elif not locked:
        return None
    record = _record_path()
    for path in paths:
        if path and (reason := _hit(path, locked, record)):
            return UNREADABLE_RECORD_REFUSAL.format(detail=unreadable) if unreadable else reason
    return None


# ── terminal ──────────────────────────────────────────────────────────────────────────────────

_VAR = re.compile(r"\$\{(\w+)\}|\$(\w+)")


def _shell_env(assigned: dict[str, str] | None = None) -> dict[str, str]:
    from hermes_constants import get_hermes_home
    return {**os.environ, "HOME": os.path.expanduser("~"), "HERMES_HOME": str(get_hermes_home()),
            **(assigned or {})}


def _expand(word: str, cwd: str, env: dict[str, str] | None = None) -> list[str]:
    """Shell word -> absolute path(s): $VARS (environment + assignments earlier in the command), ~,
    relative to *cwd*; a glob expands against the filesystem the way the shell would (unmatched:
    its literal directory prefix)."""
    env = env if env is not None else _shell_env()
    word = _VAR.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), word)
    if os.name == "nt" and (msys := re.match(r"^/([A-Za-z])(/|$)", word)):
        word = f"{msys.group(1)}:/{word[3:]}"
    home = env["HOME"]
    if word == "~" or word.startswith("~/"):
        word = home + word[1:]
    path = os.path.normpath(os.path.join(cwd, word))
    if not any(ch in word for ch in "*?["):
        return [path]
    if matches := glob.glob(path):
        return matches
    return [path[: min(path.index(ch) for ch in "*?[" if ch in path)].rsplit(os.sep, 1)[0] or os.sep]


# Unquoted text to rewrite before splitting into words, by the shell that reads it (`""` is the bash
# command line). `fd`: the descriptor written against a redirection is not a word of the command, while
# in `rm 2 > log` the 2 is a file, and the split words no longer show the difference; digits
# after `<&` or `>&` are that operator's own operand and stay with it. `null`: that shell's null device; the same name is an
# ordinary file in the others. `end`: ends a command, unless that shell's escape character stands before
# the line end (`join`, `gap`). Any other escaped character passes as it is, so an escaped quote opens no string.
_OWN_OPERAND, _FD_START = r"[<>]&[ \t]*[0-9]+", r"(?<![^\s;&|()<>])"
_REWRITES = {
    "": re.compile(rf"{_OWN_OPERAND}|(?P<join>\\\n)|\\.|(?P<fd>{_FD_START}(?<!\\[^\S\n])[0-9]+(?=[<>]))|(?P<end>\n)"),
    "cmd": re.compile(
        rf"{_OWN_OPERAND}|(?P<join>\^\r?(?:\n|\Z))|\^."
        rf"|(?P<fd>{_FD_START}[0-9](?=[<>]))|(?P<null>(?<=>)[ \t]*nul:?(?![^\s;&|()<>]))|(?P<end>\n)", re.IGNORECASE),
    # `${name}` is a variable; any other brace opens or closes a block of commands. A quote in a comment
    # opens no string, and a here-string (`text`) is one word that ends only at its own mark.
    "powershell": re.compile(
        rf"{_OWN_OPERAND}|(?P<gap>`\r?(?:\n|\Z)|<\#(?s:.*?)(?:\#>|\Z)|(?<![^\s;&|(){{}}])\#[^\n]*)|`."
        r"|(?P<text>@(?P<mark>['\"])[ \t]*\r?\n(?P<body>(?s:.*?))(?:(?<=\n)(?P=mark)@|\Z))"
        r"|(?P<fd>(?<![^\s;&|()<>{])[1-6*](?=>))|(?P<null>(?<=>)[ \t]*\$null(?![^\s;&|()<>}]))|(?P<end>\n)"
        r"|\$\{[^{}]*\}|(?P<open>\{)|(?P<close>\})|(?P<comma>,\s*)", re.IGNORECASE),
}
# Characters no command text carries, so a quoted brace or comma is not taken for one of a block or an array.
_BLOCK_OPEN, _BLOCK_CLOSE, _COMMA = "\x02", "\x03", "\x04"
_BLOCK = _BLOCK_OPEN + _BLOCK_CLOSE  # a whole block that is an argument
_REWRITTEN = {"fd": " ", "null": "/dev/null", "end": ";", "join": "", "gap": " ",
              "open": f" {_BLOCK_OPEN} ", "close": f" {_BLOCK_CLOSE} ", "comma": f" {_COMMA} "}
# Each shell's quotes, its escape character and the quotes that one also works in. A backslash in
# PowerShell / cmd text separates path parts, it never escapes; an apostrophe is a plain character in cmd.
_QUOTING = {"": ("'\"", "\\", '"'), "powershell": ("'\"", "`", '"'), "cmd": ('"', "^", "")}
# ... but a program that cmd starts (PowerShell, bash) takes it for a quote, so cmd text has a second reading.
_CMD_READINGS = ("cmd", "cmd-program")
_REWRITES["cmd-program"], _QUOTING["cmd-program"] = _REWRITES["cmd"], ("'\"", "^", "")


def _rewrite_unquoted(command: str, shell: str) -> str:
    """*command* with the ``_REWRITES`` of *shell* applied outside quotes, e.g. newlines separate
    commands like ``;`` does; shlex would read them as plain whitespace."""
    quotes, escape, escaped_in = _QUOTING[shell]
    out: list[str] = []
    quote, at = "", 0
    while at < len(command):
        ch = command[at]
        if quote and ch == escape and quote in escaped_in:
            out.append(command[at:at + 2])
            at += 2
            continue
        if quote and shell in _CMD_READINGS and ch == "\n":  # cmd ends an open string with the line
            out.append(quote)
            quote = ""
        if quote:
            quote = "" if ch == quote else quote
        elif ch in quotes:
            quote = ch
        elif m := _REWRITES[shell].match(command, at):
            if m.lastgroup == "text":
                out.append('"' + re.sub('["`]', r"`\g<0>", m["body"]) + '"')
            else:
                out.append(_REWRITTEN[m.lastgroup] if m.lastgroup else m.group())
            at = m.end()
            continue
        out.append(ch)
        at += 1
    if shell in _CMD_READINGS:
        out.append(quote)
    return "".join(out)


def _tokens(command: str, shell: str = "") -> list[str]:
    lexer = shlex.shlex(_rewrite_unquoted(command, shell), posix=True, punctuation_chars=";&|<>()")
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.quotes, lexer.escape, lexer.escapedquotes = _QUOTING[shell]
    try:
        return list(lexer)
    except ValueError:  # unbalanced quotes: fall back to whitespace words
        return command.split()


# What follows `>&` when no file is meant: a descriptor (`1`, `-`).
_DESCRIPTOR = re.compile(r"[0-9]*-?")


def _segments(tokens: list[str], env: dict[str, str]) -> Iterable[tuple[list[str], list[str], str]]:
    """Yield ``(argv, redirect_targets, separator_that_ended_it)`` per simple command. The commands of a
    PowerShell block come before the command the block belongs to, which goes on after it. *env* is read
    when a command is reached, so the caller's assignments from the commands before it count."""
    argv: list[str] = []
    targets: list[str] = []
    around: list[tuple[list[str], list[str]]] = []
    it = iter(tokens)
    for tok in it:
        if ">" in tok and set(tok) <= set("&>|0123456789"):
            target = next(it, "")
            if tok.endswith("&"):
                value = _VAR.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), target)
                if _DESCRIPTOR.fullmatch(value) or (value.startswith("$") and "/" not in value):  # `$fd`, not set here
                    continue
            if target and not target.startswith("&") and target != "/dev/null":
                targets.append(target)
            continue
        if tok in ("<", "<<", "<<<", "<<-", "<&"):
            next(it, "")  # input file / descriptor / heredoc delimiter / here-string: read, never written
            continue
        if tok and set(tok) <= set(";&|()"):
            yield argv, targets, tok
            argv, targets = [], []
            continue
        if tok == _BLOCK_OPEN:
            around.append((argv, targets))
            argv, targets = [], []
            continue
        if tok == _BLOCK_CLOSE:
            yield argv, targets, ""
            argv, targets = around.pop() if around else ([], [])
            if argv:  # the block is an argument (`-Path { ... }`), else the body of `if`, `&`, ...
                argv.append(_BLOCK)
            continue
        argv.append(tok)
    yield argv, targets, ""
    yield from ((words, files, "") for words, files in around)  # blocks left open


_XARGS_OPTIONS_WITH_ARG = frozenset({"-n", "-I", "-L", "-P", "-d", "-E", "-s", "-a"})


def _strip_wrappers(argv: list[str]) -> list[str]:
    from approval.detection.self_repo_guard import _WRAPPER_OPTIONS_WITH_ARG
    while argv:
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[0]):
            argv = argv[1:]
            continue
        head = os.path.basename(argv[0])
        if head not in _WRAPPERS:
            break
        takes_value = _XARGS_OPTIONS_WITH_ARG if head == "xargs" else _WRAPPER_OPTIONS_WITH_ARG.get(head, frozenset())
        argv = argv[1:]
        while argv and argv[0].startswith("-"):
            argv = argv[2:] if argv[0] in takes_value else argv[1:]
    return argv


def _operands(args: list[str]) -> list[str]:
    return [a for a in args if a and a != _COMMA and not a.startswith("-")]


# cmd's one-letter switches. Git Bash spells drive F: as `/f`, so on Windows a switch kept as an
# operand would name a whole drive.
_CMD_LETTER_SWITCHES = {"del": "pfsqa", "erase": "pfsqa", "rd": "sq", "rmdir": "sq", "move": "y"}


# PowerShell parameters whose value is no file the cmdlet writes.
_VALUE_PARAMETERS = ("-value", "-encoding", "-filter", "-include", "-exclude", "-inputobject", "-itemtype",
                     "-variable", "-width", "-erroraction", "-warningaction")


def _mark_commas(words: list[str]) -> list[str]:
    """Words bash split and PowerShell reads again: a comma at the end of one goes on with an array."""
    marked: list[str] = []
    for word in words:
        body = word.strip(",")
        marked += [_COMMA] * word.startswith(",") + [body] * bool(body or not word) + [_COMMA] * bool(body and word.endswith(","))
    return marked


def _arrays(args: list[str]) -> list[list[str]]:
    """PowerShell arguments, each with every element of its array: `a, b` belongs to one parameter."""
    groups: list[list[str]] = []
    joined = False
    for word in args:
        if word != _COMMA:
            if joined and groups:
                groups[-1].append(word)
            else:
                groups.append([word])
        joined = word == _COMMA
    return groups


# Verbs with no dash that PowerShell reads as a cmdlet. `cp` is left out: with a program's options after the
# destination only the POSIX reading finds it.
_CMDLET_ALIASES = frozenset({"copy", "del", "erase", "rd", "rmdir", "rm", "move", "mv", "ren", "mkdir", "tee"})


def _powershell_arguments(verb: str, args: list[str]) -> list[str]:
    """*args* as *verb* gets them: only a cmdlet takes arrays, another program gets `a,b` as one word.
    A PowerShell started from here reads its words again, arrays included."""
    if "-" in verb or verb in _CMDLET_ALIASES or verb in ("powershell", "pwsh"):
        return args
    return [",".join(group) for group in _arrays(args)]


def _parameter_value(group: list[str], following: Iterator[list[str]]) -> list[str]:
    """The value of the parameter *group* starts with: joined (`-Path:X`), else the next argument."""
    joined = group[0].partition(":")[2]
    return [joined, *group[1:]] if joined else next(following, [])


def _without_parameter_values(groups: list[list[str]]) -> list[list[str]]:
    """*groups* of a PowerShell cmdlet without the values of its ``_VALUE_PARAMETERS``, also shortened;
    `-Fil` stays out because it is `-FilePath` for Out-File."""
    kept: list[list[str]] = []
    following = iter(groups)
    for group in following:
        name = group[0].lower().partition(":")[0]
        if len(name) > 3 and not "-filepath".startswith(name) and any(
                parameter.startswith(name) for parameter in _VALUE_PARAMETERS):
            _parameter_value(group, following)
        else:
            kept.append(group)
    return kept


def _hard_link_target_named(groups: list[list[str]]) -> list[list[str]]:
    """New-Item's `-Value` is the content of a file, but another name for `-Target` when it makes a link."""
    if not any(word.lower().rpartition(":")[2] == "hardlink" for group in groups for word in group):
        return groups
    named = [(group, group[0].partition(":")) for group in groups]
    return [["-target" + colon + joined, *group[1:]] if len(name) > 1 and "-value".startswith(name.lower()) else group
            for group, (name, colon, joined) in named]


def _new_item_paths(groups: list[list[str]]) -> list[str]:
    """What ``New-Item [-Path] DIR -Name FILE`` creates: the name below every path. The value of any
    other parameter counts by itself: a hard link to `-Target` is a second way to write that file."""
    names: list[str] = []
    paths: list[str] = []
    others: list[str] = []
    following = iter(groups)
    for group in following:
        name = group[0].lower().partition(":")[0]
        if not name.startswith("-"):
            paths += group
        elif not any(switch.startswith(name) for switch in _CMDLET_SWITCHES):
            value = _parameter_value(group, following)
            (names if "-name".startswith(name) else paths if "-path".startswith(name) else others).extend(value)
    if names:
        paths = [path.rstrip("/\\") + "/" + names[0] if path else names[0] for path in paths or [""]]
    return paths + others


def _written_operands(verb: str, args: list[str], powershell: bool = False) -> list[str]:
    """The operands of a verb that writes all of them; *powershell*: its aliases take cmdlet parameters."""
    if "-" in verb or (powershell and verb in _CMDLET_ALIASES):
        groups = _arrays(args if powershell else _mark_commas(args))
        if verb in ("new-item", "mkdir"):
            groups = _without_parameter_values(_hard_link_target_named(groups))
            return [path for path in _new_item_paths(groups) if path]
        groups = _without_parameter_values(groups)
        args = [word for group in groups for word in group]
    switches = {f"/{letter}" for letter in _CMD_LETTER_SWITCHES.get(verb, "")}
    operands = [a for a in _operands(args) if a.lower() not in switches]
    if verb == "move-item" or (powershell and verb == "move"):  # -Destination:DEST, also shortened
        operands += [value for name, _, value in (a.partition(":") for a in args)
                     if value and len(name) > 3 and "-destination".startswith(name.lower())]
    return operands


def _target_directory(args: list[str]) -> tuple[str | None, list[str]]:
    """``cp/mv/install/ln -t DIR`` / ``--target-directory[=]DIR``: (DIR, remaining args)."""
    rest = list(args)
    for i, arg in enumerate(rest):
        if arg.startswith("--target-directory="):
            return arg.split("=", 1)[1], rest[:i] + rest[i + 1:]
        if arg in ("-t", "--target-directory") and i + 1 < len(rest):
            return rest[i + 1], rest[:i] + rest[i + 2:]
        if arg.startswith("-t") and len(arg) > 2 and not arg.startswith("--"):
            return arg[2:], rest[:i] + rest[i + 1:]
    return None, rest


class _Scope:
    """What a command is checked against: its working dir, the locked skills and the lock record, and
    whether PowerShell reads its arguments."""

    def __init__(self, cwd: str, locked: list[tuple[str, str]], record: str, depth: int,
                 env: dict[str, str] | None = None, powershell: bool = False) -> None:
        self.cwd, self.locked, self.record, self.depth = cwd, locked, record, depth
        self.env = env if env is not None else _shell_env()
        self.powershell = powershell

    def hit(self, word: str, ancestor: str = "") -> str | None:
        return next((r for path in _expand(word, self.cwd, self.env)
                     if (r := _hit(path, self.locked, self.record, ancestor=ancestor))), None)

    def first_hit(self, words: Iterable[str], ancestor: str = "") -> str | None:
        return next((r for w in words if (r := self.hit(w, ancestor))), None)


def _check_unlock(verb: str, args: list[str], scope: _Scope) -> str | None:
    if verb == "hermes" or (verb.startswith("python") and "hermes_cli.main" in args):
        if "curator" in args and "unlock" in args[args.index("curator"):]:
            return UNLOCK_REFUSAL
    return None


_RECURSIVE_COPY_FLAGS = re.compile(r"^(?:-[A-Za-z]*[rRa][A-Za-z]*|--recursive|--archive)$")


def _copy_item_destination(args: list[str]) -> str | None:
    """``Copy-Item [-Path] SRC [-Destination] DEST``: by name, else the second positional word (the first
    when the source is named). A parameter that is not a switch takes the next word as its value."""
    positional: list[list[str]] = []
    source_named = False
    following = iter(_arrays(args))
    for group in following:
        if not group[0].startswith("-"):
            positional.append(group)
            continue
        name = group[0].lower().partition(":")[0]  # -Destination:DEST
        if any(switch.startswith(name) for switch in _CMDLET_SWITCHES):
            continue
        value = _parameter_value(group, following)
        if len(name) > 3 and "-destination".startswith(name):
            return next(iter(value), None)
        source_named = source_named or name in ("-path", "-literalpath")
    return next((group[0] for group in positional[0 if source_named else 1:]), None)


def _cmd_copy_operands(args: list[str]) -> list[str]:
    return [a for a in _operands(args) if a != _BLOCK and not _CMD_SWITCH.match(a)]


def _robocopy_deletes(args: list[str]) -> list[str]:
    """The folders robocopy takes files away from: the source it moves, the destination it mirrors into."""
    switches = {a.lower().lstrip("/") for a in args if a.startswith("/")}
    if "l" in switches:  # only lists
        return []
    source, dest = (folders := _cmd_copy_operands(args))[:1], folders[1:2]
    if "mov" in switches and not switches & {"s", "e", "mir", "move"}:
        source = [f"{folder}/.usage.json" for folder in source]  # files of that folder only: the lock record is one
    return source * bool(switches & {"mov", "move"}) + dest * bool(switches & {"mir", "purge"})


def _destination(verb: str, args: list[str], powershell: bool) -> tuple[str | None, list[str]]:
    """The written operand of a copy-like verb, plus the args that carry its flags."""
    if verb == "copy-item" or (powershell and verb == "copy"):
        return _copy_item_destination(args if powershell else _mark_commas(args)), args
    args = [a for a in args if a != _BLOCK]
    if verb in _CMD_COPIES:
        ops = _cmd_copy_operands(args)
        if verb == "robocopy":  # robocopy SOURCE DEST [FILE...]
            return (ops[1] if len(ops) > 1 else None), args
    else:
        target, args = _target_directory(args)
        if target is not None:
            return target, args
        ops = _operands(args)
    return (ops[-1] if ops else None), args


def _check_file_verbs(verb: str, args: list[str], scope: _Scope) -> str | None:
    if verb == "unlink":
        return next((r for word in _operands(args) for path in _expand(word, scope.cwd, scope.env)
                     if (r := _unlink_refusal(path, scope.locked, scope.record))), None)
    if verb in _WRITES_EVERY_OPERAND or verb == "tee":
        deep = verb in _RECURSIVE or (verb == "rmdir" and any(a.lower() in _RMDIR_TREE_FLAGS for a in args))
        return scope.first_hit(_written_operands(verb, args, scope.powershell), ancestor="any" if deep else "")
    if verb not in _WRITES_LAST_OPERAND:
        return None
    if verb == "robocopy" and (reason := scope.first_hit(_robocopy_deletes(args), ancestor="any")):
        return reason
    dest, rest = _destination(verb, args, scope.powershell)
    if dest is None:
        return None
    # A recursive copy into a directory above the skill merges into it; rsync is recursive with -a/-r.
    merges = verb == "rsync" or any(_RECURSIVE_COPY_FLAGS.match(a) for a in rest)
    return scope.hit(dest, ancestor="skills" if merges else "")


def _check_inplace(verb: str, args: list[str], scope: _Scope) -> str | None:
    if verb in _INPLACE_EDITORS and any(
            a.startswith("--in-place") or (a.startswith("-") and not a.startswith("--") and "i" in a) for a in args):
        return scope.first_hit(_operands(args))
    return None


def _find_exec_commands(args: list[str]) -> Iterable[list[str]]:
    group: list[str] | None = None
    for arg in args:
        if arg in ("-exec", "-execdir", "-ok", "-okdir"):
            group = []
        elif group is not None and arg in (";", "+"):
            yield group
            group = None
        elif group is not None:
            group.append(arg)
    if group:
        yield group


def _check_find(verb: str, args: list[str], scope: _Scope) -> str | None:
    """``find -delete``, or ``-exec`` of a command that writes, over a tree holding a locked skill."""
    if verb != "find":
        return None
    starts = list(itertools.takewhile(lambda a: not a.startswith("-"), args)) or ["."]
    writes = "-delete" in args
    for cmd in _find_exec_commands(args):
        # Judge the executed command as if `{}` were a file in the locked skill.
        # With no skill on disk (a damaged record), the record is the only thing left to protect.
        target = os.path.join(scope.locked[0][1], "SKILL.md") if scope.locked else scope.record
        probe = [w if w not in ("{}", _BLOCK) else target for w in cmd]
        writes = writes or (bool(probe) and _argv_refusal(
            probe, scope.cwd, scope.locked, scope.record, scope.depth, scope.env) is not None)
    return scope.first_hit(starts, ancestor="any") if writes else None


def _git_folder(where: str) -> str | None:
    """The folder that holds the repository git finds from *where*."""
    here = PurePath(os.path.realpath(where))
    for top in (here, *here.parents):
        if os.path.exists(found := os.path.join(top, ".git")):
            return _named_git_folder(found)
        if os.path.isfile(os.path.join(top, "HEAD")) and os.path.isdir(os.path.join(top, "objects")):
            return str(top)  # a bare repository, or a command run inside the folder itself
    return None


def _named_git_folder(found: str) -> str:
    """*found*, or the folder a ``.git`` file names (``gitdir: PATH``), which can be anywhere."""
    if os.path.isfile(found):
        with contextlib.suppress(OSError), open(found, encoding="utf-8-sig", errors="surrogateescape") as pointer:
            return os.path.join(os.path.dirname(found), pointer.read(8192).removeprefix("gitdir:").strip())
    return found


def _git_config_write(args: list[str]) -> tuple[bool, str | None]:
    """Whether these ``git config`` arguments change a setting, and the ``--file`` they name. ``--global`` and
    ``--system`` files are not the repository's."""
    names, file, changes, elsewhere = [], None, False, False
    rest = list(args)
    while rest:
        word = rest.pop(0)
        flag, glued, value = ("-f", "-f", word[2:]) if re.match("-f[^=]", word) else word.partition("=")
        if flag in ("--file", "-f", "--type", "--default", "--comment", "--value", "--blob", "--url"):
            value = value if glued else rest.pop(0) if rest else ""
            file = value if flag in ("--file", "-f") else file
        elif flag in _GIT_CONFIG_READS:
            return False, None
        elif word.startswith("-"):
            changes = changes or flag in _GIT_CONFIG_CHANGES
            elsewhere = elsewhere or flag in ("--global", "--system")
        else:
            names.append(word)
    if names[:1] in (["get"], ["list"]):
        return False, None
    changes = changes or len(names) > 1 or names[:1] == ["edit"]
    return changes and (file is not None or not elsewhere), file


def _check_git(verb: str, args: list[str], scope: _Scope) -> str | None:
    if verb != "git":
        return None
    where, rest = scope.cwd, list(args)
    folder = tree = None
    while rest and rest[0].startswith("-"):
        flag, glued, value = rest.pop(0).partition("=")
        if flag in ("-C", "-c", "--git-dir", "--work-tree") and not glued and rest:
            value = rest.pop(0)
        if flag == "-C" and value:
            where = _expand(value, where, scope.env)[0]
        elif flag == "--git-dir" and value:
            folder = value
        elif flag == "--work-tree" and value:
            tree = value
    if not rest:
        return None
    folder = _named_git_folder(_expand(folder, where, scope.env)[0]) if folder else _git_folder(where)
    if rest[0] == "config":
        writes, file = _git_config_write(rest[1:])
        target = _expand(file, where, scope.env)[0] if file else folder
        return _hit(target, scope.locked, scope.record) if writes and target else None
    if rest[0] not in _GIT_MUTATIONS:
        return None
    named = [_expand(tree, where, scope.env)[0]] if tree else []
    return _hit(where, scope.locked, scope.record, ancestor="any") or next(
        (r for path in (*named, folder) if path and (r := _hit(path, scope.locked, scope.record))), None)


def _check_extract(verb: str, args: list[str], scope: _Scope) -> str | None:
    if verb not in ("tar", "unzip", "bsdtar"):
        return None
    dest = scope.cwd
    for flag, value in itertools.pairwise(args):
        if flag in ("-C", "--directory", "-d"):
            dest = _expand(value, scope.cwd, scope.env)[0]
    bundled = bool(args) and not args[0].startswith("-") and "x" in args[0]  # `tar xzf a.tgz`
    extracting = verb == "unzip" or bundled or any(
        a == "--extract" or (a.startswith("-") and not a.startswith("--") and "x" in a) for a in args)
    # The archive's paths are unknown: extracting into a directory above the skill can overwrite it.
    return _hit(dest, scope.locked, scope.record, ancestor="skills") if extracting else None


def _check_interpreter(verb: str, args: list[str], scope: _Scope) -> str | None:
    if not _INTERPRETERS.match(verb):
        return None
    for flag, code in itertools.pairwise(args):
        if flag not in ("-c", "-e", "-E", "--eval", "-Command", "-r"):
            continue
        if verb in ("bash", "sh", "zsh", "dash", "ksh") and scope.depth < 3:
            reason = _command_refusal(code, scope.cwd, scope.locked, scope.record, scope.depth + 1)
        else:
            reason = _code_refusal(code, scope.locked, scope.record, scope.cwd)
        if reason:
            return reason
    return None


def _after_cmd_condition(argv: list[str]) -> list[str]:
    """The command cmd runs after ``if [/i] [not] CONDITION``, ``else`` or ``for ... do``; a leading
    ``@`` only keeps cmd from printing it."""
    while argv:
        argv = [argv[0].lstrip("@"), *argv[1:]]
        if (head := argv[0].lower()) not in ("if", "else", "do"):
            break
        argv = argv[1:]
        if head != "if":
            continue
        while argv and argv[0].lower() in ("/i", "not"):
            argv = argv[1:]
        if argv and argv[0].lower() in ("exist", "defined", "errorlevel", "cmdextversion"):
            argv = argv[2:]
        elif len(argv) > 1 and argv[1].lower() in ("==", "equ", "neq", "lss", "leq", "gtr", "geq"):
            argv = argv[3:]
        else:  # a==b
            argv = argv[1:]
    return argv


# `$r = `, `$r=`, `[string]$script:r += `; bash text in double quotes spells the variable `\$r`.
_POWERSHELL_VARIABLE = r"(?:\[[\w.\[\]]+\])?\\?\$[^\s=]*?"
_POWERSHELL_ASSIGNMENT = re.compile(rf"(?:{_POWERSHELL_VARIABLE})?(?:[-+*/%]|\?\?)?=(.*)", re.DOTALL)


def _after_powershell_assignment(argv: list[str]) -> list[str]:
    """The command whose output ``$r = COMMAND`` (also chained) keeps."""
    while argv and re.match(_POWERSHELL_VARIABLE, argv[0]):
        operator = 0 if "=" in argv[0] else 1
        if not (m := _POWERSHELL_ASSIGNMENT.fullmatch(argv[operator] if operator < len(argv) else "")):
            break
        argv = [m[1]] * bool(m[1]) + argv[operator + 1:]
    return argv


def _check_windows_shell(verb: str, args: list[str], scope: _Scope) -> str | None:
    """``powershell -Command ...`` / ``cmd /c ...``: the words after the flag are that shell's command."""
    if verb not in ("powershell", "pwsh", "cmd") or scope.depth >= 3:
        return None
    shell = "cmd" if verb == "cmd" else "powershell"
    for i, arg in enumerate(args):
        if arg.lower() in ("-c", "-command", "/c", "//c"):
            inner = args[i + 1:]
            # One quoted string is split the way that shell does, whatever follows it; unquoted
            # words are that command's arguments.
            if inner and (len(inner) == 1 or any(ch.isspace() for ch in inner[0])):
                readings = _CMD_READINGS if shell == "cmd" and "'" in inner[0] else (shell,)
                return next((r for reading in readings if (r := _command_refusal(
                    inner[0], scope.cwd, scope.locked, scope.record, scope.depth + 1, reading))), None)
            inner = _after_cmd_condition(inner) if shell == "cmd" else inner
            inner = _after_powershell_assignment(_mark_commas(inner)) if shell == "powershell" else inner
            return _argv_refusal(inner, scope.cwd, scope.locked, scope.record, scope.depth + 1, scope.env,
                                 shell == "powershell") if inner else None
    return None


_ARGV_CHECKS = (_check_unlock, _check_file_verbs, _check_inplace, _check_find, _check_git,
                _check_extract, _check_interpreter, _check_windows_shell)


def _argv_refusal(argv: list[str], cwd: str, locked, record, depth: int,
                  env: dict[str, str] | None = None, powershell: bool = False) -> str | None:
    scope = _Scope(cwd, locked, record, depth, env, powershell)
    # WSL and Git Bash start Windows programs by their file name (powershell.exe, cmd.exe).
    verb = os.path.basename(argv[0]).lower().removesuffix(".exe")
    args = _powershell_arguments(verb, argv[1:]) if powershell else argv[1:]
    return next((r for check in _ARGV_CHECKS if (r := check(verb, args, scope))), None)


def _code_refusal(code: str, locked, record, cwd: str = "") -> str | None:
    """Inline interpreter code that looks like it writes AND names a locked skill (or the record),
    or runs with its working directory inside one (relative paths)."""
    from hermes_constants import get_hermes_home
    if not _WRITEISH_CODE.search(code):
        return None
    if cwd and (reason := _hit(cwd, locked, record)):
        return reason
    home, hermes_home = os.path.expanduser("~"), str(get_hermes_home())
    text = code.replace("$HERMES_HOME", hermes_home).replace("~", home)
    skills_root = os.path.realpath(_skill_usage()._skills_dir())
    if ".usage.json" in text:
        return RECORD_REFUSAL

    def named(path: str) -> bool:  # the path or something below it, not a neighbour that starts the same
        return re.search(re.escape(path) + r"(?![\w.-])", text) is not None

    for name, root in locked:
        rel = os.path.relpath(root, skills_root) if skills_root and _inside(root, skills_root) else ""
        # A linked skill's real directory may carry another name: under skills/ it goes by the
        # skill's own, and by the directory's only where that one sits in a skills/ directory too.
        own = {name, os.path.basename(root)} if os.path.basename(os.path.dirname(root)) == "skills" else {name}
        if named(root) or (rel and named(f"skills/{rel}")) or any(named(f"skills/{n}") for n in own):
            return skill_refusal(name)
    return None


_ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)


def _cd_target(argv: list[str], native: bool) -> str | None:
    """Where a directory change goes. On the bash command line ``cd DIR`` / ``pushd DIR``: the first
    word, as ever. In text for cmd / PowerShell the verb is any letter case, also ``chdir`` /
    ``Set-Location`` / ``Push-Location``, and ``/d`` and dash parameters are not the directory."""
    if not native:
        return argv[1] if argv[0] in ("cd", "pushd") and len(argv) > 1 else None
    if argv[0].lower() not in ("cd", "pushd", "chdir", "set-location", "push-location"):
        return None
    return next((a for a in argv[1:] if not a.startswith("-") and a.lower() not in ("/d", "//d")), None)


def _command_refusal(command: str, cwd: str, locked, record, depth: int = 0, shell: str = "") -> str | None:
    if "<<" in command and (reason := _code_refusal(command, locked, record, cwd)):
        return reason  # heredoc-fed interpreter body
    env = _shell_env()
    subshells: list[str] = []  # cwd to restore when each ( ... ) closes
    for argv, targets, separator in _segments(_tokens(command, shell), env):
        words = argv[1:] if argv[:1] == ["export"] else argv
        if words and all(_ASSIGNMENT.match(w) for w in words):  # `p=...` / `export p=...` persist
            for w in words:
                m = _ASSIGNMENT.match(w)
                if m is None:
                    continue
                name, value = m.groups()
                env[name] = _VAR.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), value)
            argv = []
        for target in targets:
            if reason := next((r for path in _expand(target, cwd, env)
                               if (r := _hit(path, locked, record))), None):
                return reason
        argv = _strip_wrappers(_after_powershell_assignment(argv) if shell == "powershell" else argv)
        if shell in _CMD_READINGS:
            argv = _after_cmd_condition(argv)
        if argv and (directory := _cd_target(argv, bool(shell))) is not None:
            cwd = _expand(directory, cwd, env)[0]
        elif argv and (reason := _argv_refusal(argv, cwd, locked, record, depth, env, shell == "powershell")):
            return reason
        for ch in separator:
            if ch == "(":
                subshells.append(cwd)
            elif ch == ")" and subshells:
                cwd = subshells.pop()
    return None


def command_refusal(command: str, cwd: str) -> str | None:
    """terminal guard: refusal text when *command* writes into a locked skill, the lock record, or
    runs ``hermes curator unlock``. None when nothing is locked. An unreadable lock record is unknown
    ground: a command that would write into any skill in the profile is refused, and the text says why."""
    locked, unreadable = _guard_state()
    if unreadable:
        locked = _skill_dirs(None)  # the lock set is unknown: judge every skill in the profile as locked
    elif not locked:
        return None
    reason = _command_refusal(command, cwd or os.getcwd(), locked, _record_path())
    return UNREADABLE_RECORD_REFUSAL.format(detail=unreadable) if unreadable and reason else reason
