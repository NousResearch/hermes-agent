"""A command text with the paths written out that the path rules only know in full.

``~/a/../.ssh/x`` and ``cd ~/.ssh && touch x`` write the same file as ``touch ~/.ssh/x``, but the rules compare
text. :func:`resolved_paths` returns the command with such words replaced, for an extra look by the path rules.
Only the text is read: links, variables and the directory of an earlier call stay unknown, and an unknown
directory changes nothing.
"""

import itertools
import os
import posixpath
import re

from approval.detection.hermes_store import _HERMES_STORE_PATH
from approval.detection.home_fold import _rewrite_resolved_hermes_home, _rewrite_resolved_user_home, unquoted_home_variables
from approval.detection.output_options import OUTPUT_OPTION_TOOLS, output_operands
from approval.detection.parser_budget import _quoted_heredoc_body_spans
from approval.detection.wrappers import _option_kind

# What the path rules may protect. Below the Hermes home that is only the stores and the config, so that a second look is
# rare in a checkout there. `/private/etc` is macOS's /etc; the rest of /private holds its temp folders.
_PROTECTED_RE = re.compile(
    r"~/\.(?!/|hermes/)|(?:/private)?/etc(?:/|$)|/dev/sd|~/\.hermes/(?:profiles/[^/]+/)?(?:(?:\.op)?\.env|config\.yaml|$)"
    rf"|~/\.hermes/profiles/[^/]+$|{_HERMES_STORE_PATH}", re.IGNORECASE)
# A word with a `.` or `..` in it, also glued to its option letter (`-C/root/../etc`).
_DOTTED_PATH_RE = re.compile(r"""(?<![^\s"'`;|&<>()=])(-\w)?([~/$][^\s"'`;|&<>()=]*?/\.\.?(?![^\s"'`;|&<>()=/~])[^\s"'`;|&<>()=]*)""")
# Words that leave the next one in command position.
_PREFIXES = frozenset(("if then elif else do while until ! { time sudo doas env exec nohup setsid command builtin nice timeout "
                       "stdbuf busybox toybox xargs function").split())
# Commands whose plain operands the path rules read. `echo done` after a `cp` is not a file to them.
_WRITERS = frozenset("touch mkdir ln cp mv install rsync rm unlink shred truncate tee dd sqlite3 sed perl ruby".split())
# The options of the copy commands that take a value: short letters, then long names. `-t DIR` of all but rsync is the target.
_COPY_OPTIONS = {
    "cp": ("St", "--suffix|--sparse|--no-preserve|--t[a-z-]*"), "ln": ("St", "--suffix|--t[a-z-]*"),
    "install": ("Stmog", "--suffix|--mode|--owner|--group|--strip-program|--t[a-z-]*"),
    "rsync": ("efBTM", "--(?:(?:ex|in)clude(?:-from)?|files-from|filter|rsh|rsync-path|remote-option|(?:backup|partial|temp)-dir|suffix"
                       "|(?:compare|copy|link)-dest|chmod|chown|(?:user|group)map|(?:max|min|block)-size|max-delete|bwlimit|(?:con)?timeout"
                       "|port|password-file|log-file(?:-format)?|out-format|info|debug|compress-(?:level|choice)|skip-compress|iconv)"),
}
# Words that start a list of commands of its own, and those that end it.
_OPENERS = frozenset("{ if while until for select".split())
_CLOSERS = frozenset("} fi done".split())
# `((n > 5))` compares and runs no `cd`. A variant breaks the line in it.
_ARITHMETIC = r"\$?\(\s*\((?:(?!\bcd\b)[^()]){0,200}\)\)|\$\[(?:(?!\bcd\b)[^\[\]]){0,200}\]|"
_SCRIPT_OPTION = r"-\w*[ef]|--expression|--file"  # of sed, perl and ruby
_PIECE_RE = re.compile(
    _ARITHMETIC + r"(?P<open>[$<>]?\()|(?P<redirect>\d*(?:<<<|<<-?|[<>]&|>>|>\||<>|[<>])|&>>?)|(?P<end>&&|\|\|?|[;&\n)])"
    r"""|(?P<skip>[^\S\n]+|(?<![^\s;&|()`])\#[^\n]*)|'[^']*'|[^\s'"`$()<>|;&]++|.""")
_QUOTED_PIECE_RE = re.compile(_ARITHMETIC + r'(?P<open>\$\()|[^"`$]++|.', re.DOTALL)


def _resolve(path: str, cwd: str | None) -> str | None:
    """*path* without `.` and `..`, below *cwd* when it is relative; None when unknown."""
    path = re.sub(r"(?i)^\$(?:hermes_home|\{hermes_home\})(?=/|$)", "~/.hermes", path)
    path = re.sub(r"(?i)^\$(?:home|\{home\})(?=/|$)", "~", path)
    if path.startswith("$") or (cwd is None and not path.startswith(("/", "~"))):
        return None
    if not path.startswith(("/", "~")):
        path = f"{cwd}/{path}"
    slash = "/" if posixpath.basename(path) in ("", ".", "..") else ""  # names a folder: keep the slash the rules want
    # The home fold also folds inside a word: `/work/../home/me/x` arrives as `/work/..~/x`.
    before, home, below = path.rpartition("~/")
    if home and posixpath.normpath(before or "/") == "/":
        path = "~/" + posixpath.normpath(below.lstrip("/"))
        if path.startswith("~/.."):
            path = os.path.expanduser("~") + path[1:]
    if path.startswith("/"):
        path = "/" + posixpath.normpath(path).lstrip("/")
    return path.rstrip("/") + slash


def _copy_targets(name: str, args: list) -> list:
    """The words of a copy command that name what it writes: its `-t DIR`, or else the last operand."""
    letters, names = _COPY_OPTIONS[name]
    option = re.compile(rf"(-[^\W{letters}]*([{letters}])|(?:{names})(?==|$))(.*)", re.DOTALL)
    operands, words = [], iter(args)
    for word in words:
        match = option.match(word[2])
        if word[2] == "--":
            operands += words
        elif match:
            value = [] if match[3] else list(itertools.islice(words, 1))
            if name != "rsync" and (match[2] == "t" or match[1].startswith("--t")):
                return value  # the rules do not read a target glued to its option
        elif word[2][:1] != "-":
            operands.append(word)
    # A variant breaks the line after a `{`.
    return [word for word in operands[-1:] if word[2] != "{"]


class _Scope:
    """One list of commands (a shell level, a group, an `if`, a loop) and the directories to go back to in it."""

    def __init__(self, cwd: str | None, function: bool = False) -> None:
        self.start = self.list = self.pipeline = cwd  # where it, its `a && b` and its `a | b` started
        self.piped, self.function = False, function  # the body of a function: only defined here
        self.tried: tuple | None = None  # where the `cd` of a `cd DIR || ...` leads if it works


class _Shell:
    """One shell level (the command itself, a subshell or a substitution): its directory and its unfinished command."""

    def __init__(self, cwd: str | None, closer: str = "") -> None:
        self.cwd, self.closer, self.quoted = cwd, closer, False
        self.start: int | None = None  # where the unfinished word starts
        self.redirect = ""  # the operator the next word belongs to
        self.words: list[tuple[int, int, str, str]] = []  # start, end, text without quotes, redirect
        self.scopes, self.last = [_Scope(cwd)], ""  # the last separator, `()` after a function's name

    def end_word(self, text: str, end: int) -> None:
        if self.start is not None:
            self.words.append((self.start, end, re.sub("[\"']", "", text[self.start:end]), self.redirect))
            self.start, self.redirect = None, ""

    def end_command(self, text: str, end: int, separator: str, edits: list) -> None:
        self.end_word(text, end)
        words, self.words = self.words, []
        args = [word for word in words if not word[3]]  # without the redirections
        if not words and self.last in ("&&", "||", "|", "()") and separator in ("\n", "&"):  # goes on; `|&` is a pipe
            return
        cwd, self.last = self.strip_prefixes(args), separator
        name = posixpath.basename(args[0][2]).lower() if args else ""
        for a, b, before, value in self.targets(name, args, words) if cwd else ():
            if not re.search(r"^[-~/$]|[\s:`();&|<>]|^\d*$", value):  # a number is an option's value or a comparison
                edits.append((a, b, before, _resolve(value, cwd)))
        self.move(name, args, separator)

    def strip_prefixes(self, args: list) -> str | None:
        """Drop the words before the command's name from *args*, and return the directory its files are in."""
        cwd, wrapper = self.cwd, ""
        while args and (args[0][2] in _PREFIXES | _OPENERS | _CLOSERS or re.match(r"-|\d|\w+=", args[0][2])):
            word = args[0][2]
            wrapper = word if word in _PREFIXES else wrapper
            if word == "function":
                self.last = "()"
                del args[:2]
            elif word in _OPENERS:
                self.scopes.append(_Scope(self.cwd, word == "{" and self.last == "()"))
                del args[:1 if word in _PREFIXES else None]
            elif word in _CLOSERS and len(self.scopes) > 1:
                scope = self.scopes.pop()
                cwd = scope.start  # `{ ...; } > x` opens x first
                self.cwd = scope.start if scope.function else self.cwd
                args.clear()
            else:  # `sudo -u NAME`, `xargs -I {}`
                valued = word in ("-u", "--user", "-g", "--group", "-I") or word[0] == "-" and _option_kind(wrapper, word) and not (
                    args[1:] and args[1][2] in (_WRITERS | OUTPUT_OPTION_TOOLS) - {"git"})  # `sudo -p '' tee`: '' is gone here
                del args[:2 if valued else 1]
        return cwd

    def targets(self, name: str, args: list, words: list) -> list:
        """``(start, end, text before the path, path)`` of the words that may name a file the command writes."""
        targets = [(a, b, "", value) for a, b, value, redirect in words if ">" in redirect and name not in ("[", "[[")]
        if name in _COPY_OPTIONS:
            targets += [(a, b, "", value) for a, b, value, _ in _copy_targets(name, args[1:])]
        elif name in _WRITERS:
            scripted = name in ("sed", "perl", "ruby")  # the script is no file: after its option, or else the first operand
            operands = [word for i, word in enumerate(args[1:])
                        if word[2][:1] != "-" and not (scripted and re.fullmatch(_SCRIPT_OPTION, args[i][2]))]
            operands = operands[scripted and not any(re.match(_SCRIPT_OPTION, word[2]) for word in args):]
            targets += [(a, b, "of=" * value.startswith("of="), value.removeprefix("of=")) for a, b, value, _ in operands]
        elif name in OUTPUT_OPTION_TOOLS:
            paths = [path for path, _ in output_operands(name, [word[2] for word in args[1:]])][:100]
            for a, b, value, _ in args[1:]:  # the path as its own word or glued to its option
                path = next((path for path in paths if value == path or value[:1] == "-" and value.endswith(path)), "")
                targets.append((a, b, value.removesuffix(path), path))
        return targets

    def move(self, name: str, args: list, separator: str) -> None:
        """Set the directory of the next command: after a `cd`, and back where that ran in a process of its own."""
        scope, cwd, moves = self.scopes[-1], self.cwd, name in ("cd", "pushd", "popd")
        if separator in ("(", "()"):
            return
        if moves:
            operand = next((word[2] for word in args[1:] if not re.match("-.", word[2])), "~" if name == "cd" else "-")
            cwd = None if operand == "-" or "\n" in operand else _resolve(operand, cwd)
            cwd = cwd if len(cwd or "") < 4096 else None  # no such path
        if scope.piped or separator == "|":
            cwd, moves = scope.pipeline, False
        if separator == "|":
            scope.piped, self.cwd = True, cwd
            return
        if separator == "||" and moves:
            scope.tried, cwd = scope.tried or (cwd,), self.cwd
        elif scope.tried:
            cwd, scope.tried = scope.tried[0], None
        self.cwd = scope.list if separator == "&" else cwd
        scope.pipeline, scope.piped = self.cwd, False
        scope.list = scope.list if separator in ("&&", "||") else self.cwd


def _follow_cd(text: str) -> list:
    """``(start, end, text before the path, path)`` of the words that may name a file below the directory a `cd`
    before them changed to."""
    edits: list[tuple[int, int, str, str]] = []
    heredocs: list[tuple[str, bool, bool]] = []  # announced on this line
    stack, pos, lines = [_Shell(None)], 0, text + "\n"
    while pos < len(text):
        shell, begin = stack[-1], pos
        match = (_QUOTED_PIECE_RE if shell.quoted else _PIECE_RE).match(text, pos)
        piece, kind, pos = match[0], match.lastgroup, match.end()  # ty: ignore[not-subscriptable, missing-union-attribute]  # `.` takes the rest
        if piece == shell.closer and not shell.quoted:
            shell.end_command(text, begin, "", edits)
            stack.pop()
        elif kind == "open" or piece == "`":
            if piece == "(":
                shell.end_command(text, begin, "()" if re.compile(r"\(\s*\)").match(text, begin) else "(", edits)
            elif shell.start is None:
                shell.start = begin
            stack.append(_Shell(shell.cwd, "`" if piece == "`" else ")"))
        elif kind == "end" and (piece != "\n" or shell.start is not None or not shell.redirect):  # a variant breaks `2>&1`
            shell.end_word(text, begin)
            heredocs += [(word + "\r" * (text[begin - 1:begin + 1] == "\r\n"), redirect == "<<-", True) for _, _, word, redirect in shell.words
                         if redirect in ("<<", "<<-")]
            shell.end_command(text, begin, piece, edits)
            if piece == "\n" and heredocs and lines:  # their bodies are data
                closed = _quoted_heredoc_body_spans(lines, begin, heredocs)[-1][1]
                # Without its closing line it is a shift such as `a[1<<2]=3` or a word misread here: the rest runs.
                pos, lines = (closed, lines) if closed <= len(text) else (pos, "")
                heredocs = []
        elif kind:  # a blank, a comment or a redirection
            shell.end_word(text, begin)
            shell.redirect = piece if kind == "redirect" else shell.redirect
        else:
            shell.start = begin if shell.start is None else shell.start
            shell.quoted ^= piece == '"'
    for shell in reversed(stack):
        shell.end_command(text, len(text), "", edits)
    return edits


def _replace(text: str, edits: list) -> str:
    """*text* with the *edits* that name a protected path. The homes are folded in all of them at once."""
    paths = _rewrite_resolved_user_home(_rewrite_resolved_hermes_home("\n".join(path for *_, path in edits))).split("\n")
    parts, done = [], 0
    for (start, end, before, _), path in sorted(zip(edits, paths)):
        if _PROTECTED_RE.match(path):
            parts += [text[done:start], before, path]
            done = end
    return "".join(parts) + text[done:]


def resolved_paths(command: str) -> str | None:
    """*command* (a detection variant) as the path rules should read it a second time, or None when that adds nothing:
    ``"$HOME"/x`` unquoted, `.` and `..` resolved, and relative names after a `cd` in full."""
    text = unquoted_home_variables(command) or command
    dotted = [(*match.span(), match[1] or "", _resolve(match[2], None) or "") for match in _DOTTED_PATH_RE.finditer(text)]
    text = _replace(text, dotted) if dotted else text
    text = _replace(text, _follow_cd(text)) if re.search(r"\b(?:cd|pushd)\b", text) else text
    return None if text == command else text
