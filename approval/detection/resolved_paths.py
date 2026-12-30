"""A command text with the paths written out that the path rules only know in full.

``~/a/../.ssh/x`` and ``cd ~/.ssh && touch x`` write the same file as ``touch ~/.ssh/x``, but the rules compare
text. :func:`resolved_paths` returns the command with such words replaced, for an extra look by the path rules.
Only the text is read: links, variables and the directory of an earlier call stay unknown, and an unknown
directory changes nothing.
"""

import os
import posixpath
import re

from approval.detection.hermes_store import _HERMES_STORE_PATH
from approval.detection.home_fold import _rewrite_resolved_hermes_home, _rewrite_resolved_user_home, unquoted_home_variables
from approval.detection.output_options import OUTPUT_OPTION_TOOLS, output_operands
from approval.detection.parser_budget import _quoted_heredoc_body_spans

# What the path rules may protect. Below the Hermes home that is only the stores and the config, so that a second look is
# rare in a checkout there. `/private/etc` is macOS's /etc; the rest of /private holds its temp folders.
_PROTECTED_RE = re.compile(
    r"~/\.(?!/|hermes/)|(?:/private)?/etc(?:/|$)|/dev/sd|~/\.hermes/(?:profiles/[^/]+/)?(?:(?:\.op)?\.env|config\.yaml|$)"
    rf"|~/\.hermes/profiles/[^/]+$|{_HERMES_STORE_PATH}", re.IGNORECASE)
# A word with a `.` or `..` in it, also glued to its option letter (`-C/root/../etc`).
_DOTTED_PATH_RE = re.compile(r"""(?<![^\s"'`;|&<>()=])(-\w)?([~/$][^\s"'`;|&<>()=]*?/\.\.?(?![^\s"'`;|&<>()=/~])[^\s"'`;|&<>()=]*)""")
# Words that leave the next one in command position.
_PREFIXES = frozenset(("if then elif else do while until ! { time sudo doas env exec nohup setsid command builtin nice timeout "
                       "stdbuf busybox toybox xargs").split())
# Commands whose plain operands the path rules read. `echo done` after a `cp` is not a file to them.
_WRITERS = frozenset("touch mkdir ln cp mv install rsync rm unlink shred truncate tee dd sqlite3 sed perl ruby".split())
# `((n > 5))` compares and runs no `cd`. A variant breaks the line in it.
_ARITHMETIC = r"\$?\(\s*\((?:(?!\bcd\b)[^()]){0,200}\)\)|"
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


class _Shell:
    """One shell level (the command itself, a subshell or a substitution): its directory and its unfinished command."""

    def __init__(self, cwd: str | None, closer: str = "") -> None:
        self.cwd, self.closer, self.quoted = cwd, closer, False
        self.start: int | None = None  # where the unfinished word starts
        self.redirect = ""  # the operator the next word belongs to
        self.words: list[tuple[int, int, str, str]] = []  # start, end, text without quotes, redirect

    def end_word(self, text: str, end: int) -> None:
        if self.start is not None:
            self.words.append((self.start, end, re.sub("[\"']", "", text[self.start:end]), self.redirect))
            self.start, self.redirect = None, ""

    def end_command(self, text: str, end: int, separator: str, edits: list) -> None:
        self.end_word(text, end)
        words, self.words = self.words, []
        args = [word for word in words if not word[3]]  # without the redirections
        while args and (args[0][2] in _PREFIXES or re.match(r"-|\d|\w+=", args[0][2])):
            del args[:2 if args[0][2] in ("-u", "--user", "-g", "--group", "-I") else 1]  # `sudo -u NAME`, `xargs -I {}`
        name = posixpath.basename(args[0][2]).lower() if args else ""
        targets = [(a, b, "", value) for a, b, value, redirect in words if ">" in redirect and name not in ("[", "[[")]
        if name in _WRITERS:
            scripted = name in ("sed", "perl", "ruby")  # the script is no file: after its option, or else the first operand
            operands = [word for i, word in enumerate(args[1:])
                        if word[2][:1] != "-" and not (scripted and re.fullmatch(_SCRIPT_OPTION, args[i][2]))]
            if name in ("cp", "install", "rsync"):  # copying out is no write; a variant breaks the line after a `{`
                operands = [word for word in operands[-1:] if word[2] != "{"]
            operands = operands[scripted and not any(re.match(_SCRIPT_OPTION, word[2]) for word in args):]
            targets += [(a, b, "of=" * value.startswith("of="), value.removeprefix("of=")) for a, b, value, _ in operands]
        elif name in OUTPUT_OPTION_TOOLS:
            paths = [path for path, _ in output_operands(name, [word[2] for word in args[1:]])][:100]
            for a, b, value, _ in args[1:]:  # the path as its own word or glued to its option
                path = next((path for path in paths if value == path or value[:1] == "-" and value.endswith(path)), "")
                targets.append((a, b, value.removesuffix(path), path))
        for a, b, before, value in targets if self.cwd else ():
            if not re.search(r"^[-~/$]|[\s:`();&|<>]|^\d*$", value):  # a number is an option's value or a comparison
                edits.append((a, b, before, _resolve(value, self.cwd)))
        if name in ("cd", "pushd", "popd") and separator not in ("|", "&"):
            operand = next((word[2] for word in args[1:] if not re.match("-.", word[2])), "~" if name == "cd" else "-")
            self.cwd = None if operand == "-" or "\n" in operand else _resolve(operand, self.cwd)


def _follow_cd(text: str) -> list:
    """``(start, end, text before the path, path)`` of the words that may name a file below the directory a `cd`
    before them changed to."""
    edits: list[tuple[int, int, str, str]] = []
    heredocs: list[tuple[str, bool, bool]] = []  # announced on this line
    stack, pos = [_Shell(None)], 0
    while pos < len(text):
        shell, begin = stack[-1], pos
        match = (_QUOTED_PIECE_RE if shell.quoted else _PIECE_RE).match(text, pos)
        piece, kind, pos = match[0], match.lastgroup, match.end()  # ty: ignore[not-subscriptable, missing-union-attribute]  # `.` takes the rest
        if piece == shell.closer and not shell.quoted:
            shell.end_command(text, begin, "", edits)
            stack.pop()
        elif kind == "open" or piece == "`":
            if piece == "(":
                shell.end_command(text, begin, "", edits)
            elif shell.start is None:
                shell.start = begin
            stack.append(_Shell(shell.cwd, "`" if piece == "`" else ")"))
        elif kind == "end":
            shell.end_word(text, begin)
            heredocs += [(word, redirect == "<<-", True) for _, _, word, redirect in shell.words
                         if redirect in ("<<", "<<-")]
            shell.end_command(text, begin, piece, edits)
            if piece == "\n" and heredocs:  # their bodies are data
                pos = _quoted_heredoc_body_spans(text, begin, heredocs)[-1][1]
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
