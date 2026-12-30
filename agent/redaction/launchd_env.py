"""Masks the ``NAME => value`` environment lines ``launchctl print``, ``procinfo`` and ``dumpstate`` write.

A launchd job's environment often holds its API keys. ``=>`` also appears in Perl, PHP and Ruby source,
so the pass runs only for output of those commands.
"""

import re
from bisect import bisect_left

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

# ``procinfo`` and ``dumpstate`` list environments in the same form as ``print``.
_LISTING_SUBCOMMANDS = (["print"], ["procinfo"], ["dumpstate"])
# Words a shell allows in front of the command it runs, and programs that run the command after them. The
# pattern matches an option whose argument is the next word: ``-Hu root``, but not ``-uroot``.
_NO_ARGUMENT_RE = re.compile(r"(?!)")
_PREFIX_WORDS = dict.fromkeys(
    ("if", "then", "else", "elif", "do", "while", "until", "!", "{", "builtin", "nohup"), _NO_ARGUMENT_RE) | {
    "command": re.compile(r"-p*[vV]\w*"),  # looks up every word after it and runs none
    "time": re.compile(r"-[^-fo]*[fo]|--(?:format|output)"),
    "exec": re.compile(r"-[^-a]*a"),
    "sudo": re.compile(
        r"-[^-CDRTUghprtu]*[CDRTUghprtu]|--(?:chdir|chroot|close-from|command-timeout|group|host|other-user|prompt"
        r"|role|type|user)"),
    "nice": re.compile(r"-[^-n]*n|--adjustment"),
    "caffeinate": re.compile(r"-[^-tw]*[tw]"),
    "arch": re.compile(r"-arch|-[de]"),
    "script": re.compile(r"-[^-tT]*[tT]"),
} | dict.fromkeys(("timeout", "gtimeout"), re.compile(r"-[^-ks]*[ks]|--(?:kill-after|signal)"))
_ARGUMENT_FIRST = frozenset({"timeout", "gtimeout", "script"})  # a duration or a file comes before the command
_LAUNCHCTL = (["launchctl"], ["/bin/launchctl"])
_LAUNCHCTL_RUNNERS = (["asuser"], ["bsexec"])  # ``launchctl asuser <uid> <command>``
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_]\w*\+?=")
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
# Shell syntax outside quotes, and inside double quotes or a heredoc body. The group that matched names the token.
_SUBSTITUTION = r"`(?P<ticks>(?:[^`\\]|\\.)*+)`?"
_UNQUOTED_RE = re.compile(
    r"(?P<skip>\\\n)|\\(?P<escaped>.)|\$'(?P<ansi>(?:[^'\\]|\\.)*+)'?|'(?P<single>[^']*+)'?|(?P<quote>\")|"
    + _SUBSTITUTION + r"|(?P<open>\$?\()|(?P<close>\))|(?P<comment>\#)"
    r"|<<(?!<)(?P<tabs>-?)[ \t]*(?P<heredoc>(?:\\.|'[^']*'|\"[^\"]*\"|[^\s;|&()<>'\"\\])++)"
    r"|(?P<redirect>&>>?|[<>]{1,2}[&|]?)|(?P<end>[\n;|&])|(?P<space>[^\S\n]+)"
    r"|(?P<text>[^\s\\'\"`$()<>;|&\#]+|.)", re.DOTALL)
_QUOTED_RE = re.compile(
    r"(?P<skip>\\\n)|\\(?P<escaped>[\"$`\\])|(?P<quote>\")|" + _SUBSTITUTION
    + r"|(?P<open>\$\()|(?P<text>[^\\\"`$]+|.)", re.DOTALL)
_HEREDOC_BODY = "<<"  # quoting state of a heredoc body: like double quotes, but ``"`` is plain text
_MAX_NESTING = 8  # heredoc bodies and backticks inside one another; deeper commands count as a listing
# The line-number gutter of ``grep -n`` and ``cat -n`` stays in front of the name.
_ENV_LINE_RE = re.compile(
    rf"^([ \t]*+{_LINE_NUMBER_GUTTER})([A-Za-z_]\w{{0,100}}+)([ \t]*+=>[ \t]*+)(\S.*)$", re.MULTILINE)


class _Scan:
    """Splits shell text into the words of each simple command, quotes and redirections removed.

    Quoted text stays one word, so a file name or pattern that merely contains the command never matches.
    ``$( )`` and ``( )`` hold commands of their own; the command around them goes on after them. The text of
    backticks and the heredoc bodies the shell expands or runs go to ``inner`` with their quoting state."""

    def __init__(self, text: str, quoted: str) -> None:
        self.text, self.quoted = text, quoted
        self.word: list[str] | None = None  # its parts
        self.redirected = False  # the next word is the target of a redirection
        self.current: list[str] = []
        self.commands = [self.current]
        self.line = 0  # the first command of this line
        self.inner: list[tuple[str, str]] = []
        self.heredocs: list[tuple[str, bool]] = []  # opened on this line: delimiter as written, tabs allowed
        self.lines: dict[tuple[str, bool], list[int]] = {}
        outer: list[tuple[list[str], list[str] | None, bool, str]] = []  # what each open substitution interrupted
        i = 0
        while m := (_QUOTED_RE if self.quoted else _UNQUOTED_RE).match(text, i):
            i = m.end()
            kind = str(m.lastgroup)
            if kind == "open":
                outer.append((self.current, self.word, self.redirected, self.quoted))
                self.word, self.quoted = None, ""
                self._next_command()
            elif kind == "comment" and self.word is None:  # ends at the newline, whatever quotes it holds
                end = text.find("\n", i)
                i = len(text) if end < 0 else end
            elif kind in ("close", "heredoc", "redirect", "end", "space"):
                self._end_word(kind)
                if kind == "close" and outer:
                    self.current, self.word, self.redirected, self.quoted = outer.pop()
                    self._add("text", "$")  # stands for what the substitution printed
                elif kind in ("close", "end"):
                    self._next_command()
                elif kind == "heredoc":
                    self.heredocs.append((m["heredoc"], bool(m["tabs"])))
                elif kind == "redirect":
                    self.redirected = True
                if m[0] == "\n":
                    i = self._after_heredocs(i)
            else:
                self._add(kind, m[kind])
        self._end_word("end")

    def _next_command(self) -> None:
        self.current, self.redirected = [], False
        self.commands.append(self.current)

    def _add(self, kind: str, value: str) -> None:
        if kind == "skip":  # a continued line
            return
        if kind == "quote" and self.quoted != _HEREDOC_BODY:
            self.quoted, value = "" if self.quoted else value, ""
        elif kind == "ansi":
            value = re.sub(r"\\(.)", r"\1", value, flags=re.DOTALL)
        elif kind == "ticks":
            escapable = r"\\([`$\\\"])" if self.quoted else r"\\([`$\\])"
            self.inner.append((re.sub(escapable, r"\1", value), ""))
            value = "$"
        self.word = self.word or []
        self.word.append(value)

    def _end_word(self, kind: str) -> None:
        if self.word is None:
            return
        word = "".join(self.word)
        if kind in ("heredoc", "redirect") and word.isdigit():  # ``2`` of ``2>``
            self.word = None
            return
        if not self.redirected:
            self.current.append(word)
        self.word, self.redirected = None, False

    def _after_heredocs(self, i: int) -> int:
        """Where the commands go on after the bodies of this line's heredocs, which start at ``i``."""
        words = [word for command in self.commands[self.line:] for word in command]
        fed_to_shell = any(word.rpartition("/")[2] in _SHELLS for word in words)
        if self.heredocs and not self.lines:
            for m in re.finditer(r"^(\t*)(.*)$", self.text, re.MULTILINE):
                self.lines.setdefault((m[0], False), []).append(m.start())
                self.lines.setdefault((m[2], True), []).append(m.start())
        for written, tabs in self.heredocs:
            delimiter = re.sub(r"'([^']*)'|\\(.)|\"", r"\1\2", written)
            starts = self.lines.get((delimiter, tabs), [])
            at = bisect_left(starts, i)
            if at == len(starts):  # no closing line: a shift such as ``$((1 << n))``, not a heredoc
                continue
            if fed_to_shell or delimiter == written:
                self.inner.append((self.text[i:starts[at]], "" if fed_to_shell else _HEREDOC_BODY))
            end = self.text.find("\n", starts[at])
            i = len(self.text) if end < 0 else end + 1
        self.heredocs, self.line = [], len(self.commands) - 1
        return i


def _lists_launchd_env(words: list[str]) -> bool:
    i = 0
    prefix = ""  # the prefix word whose options may follow
    argument_first = False  # the next word that is not an option belongs to the prefix
    while i < len(words):
        word = words[i]
        name = word.rpartition("/")[2] if word.startswith("/") else word
        if prefix and word.startswith("-"):
            takes_argument = _PREFIX_WORDS[prefix].fullmatch(word) is not None
            if takes_argument and prefix == "command":
                return False
            i += takes_argument
        elif argument_first:
            prefix, argument_first = "", False
        elif name in _PREFIX_WORDS:
            prefix, argument_first = name, name in _ARGUMENT_FIRST
        elif [word] in _LAUNCHCTL and words[i + 1:i + 2] in _LAUNCHCTL_RUNNERS:
            prefix, argument_first = "", True
            i += 1
        elif not _ASSIGNMENT_RE.match(word):
            break
        i += 1
    return words[i:i + 1] in _LAUNCHCTL and words[i + 1:i + 2] in _LISTING_SUBCOMMANDS


def _runs_listing(command: str) -> bool:
    texts = [(command, "", 0)]
    for text, quoted, depth in texts:
        if depth > _MAX_NESTING:
            return True
        scan = _Scan(text, quoted)
        if any(map(_lists_launchd_env, scan.commands)):
            return True
        texts += [(inner, state, depth + 1) for inner, state in scan.inner]
    return False


def redact_launchd_env(output: str, command: str | None, mask, should_redact_assignment) -> str:
    """Mask the value (the rest of the line) of each variable whose name marks a credential.

    The policy helpers are agent.redact's own, passed in so this module never imports the facade back."""
    if "=>" not in output or not isinstance(command, str):
        return output
    # The shell drops quotes, escapes and line continuations inside a word.
    if "launchctl" not in re.sub(r"\\\n|[\\'\"]", "", command) or not _runs_listing(command):
        return output

    def _sub(m: "re.Match[str]") -> str:
        indent, name, arrow, value = m.groups()
        if not should_redact_assignment(name, value, check_keyword=True):
            return m.group(0)
        return f"{indent}{name}{arrow}{mask(value)}"

    return _ENV_LINE_RE.sub(_sub, output)
