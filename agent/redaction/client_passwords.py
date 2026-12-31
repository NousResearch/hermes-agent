"""Passwords after the short ``-p`` of the MySQL / MariaDB clients and of ``sshpass``.

``-p`` is a port, a path or a mode nearly everywhere else, and ``mysql`` is also a user, a unit and a container. So the
flag counts only where the call is certain: after a login option (``mysql -u root -p…``), and for ``sshpass`` when the
command it runs follows. The MySQL clients take a password only when it is glued to the flag (``-p mydb`` asks for one
and opens ``mydb``). A call without a login option (``mysqldump -p… app``) is not masked: it reads like other uses.
"""

import re
from collections.abc import Callable, Iterator

from agent.redact_db_url import _is_userinfo_placeholder

# Between two words, also in JSON or in an argument list with one item on each line
_BREAK = r"(?:\r?\n|(?:\\++r)?\\++n)"
_GAP = (rf"(?:,[ \t]*+{_BREAK}(?=[ \t]*+\\*[\"'])|(?<=[\"'],){_BREAK}"
        r"|[ \t\"',]|\\\r?\n|\\{3,}+n|\\++[\"'])++")
_CHAR = r"[^\s\"',;|&<>()`\\]"
_CMD_SUB = r"(?:\$\([^()\n]{1,300}+\)|`[^`\n]{1,300}+`)"


def _quoted(name: str, *, lines: bool = False, blank: bool = False) -> str:
    """A quoted value up to the quote that is escaped as often as the first one; ``name`` is a free group name. ``lines``:
    it may hold line breaks (SQL). ``blank``: it may start with a blank. Never the flag itself (``-uroot "-p…"``)."""
    first = r"(?![,;]|-p)" if blank else r"(?![\s,]|-p)"
    stop = "" if lines else r"(?!\n)"
    # In JSON, a line break has fewer backslashes than the text ``\n`` of ``--lines-terminated-by="\n"``.
    json_stop = "" if lines else rf"(?!(?!(?P={name})\\)\\++n)"
    return (rf"(?:(?P<{name}>\\*+)\"{first}(?:{stop}{json_stop}(?:[^\"\\]|(?:(?P={name})\\){{2}}|(?!(?P={name})\")\\++\"?)){{0,3000}}+(?P={name})\""
            rf"|\\*+'{first}(?:{stop}(?:[^']|'\\++'')){{0,3000}}+')")  # ``'a'\''b'``


_ARG = rf"(?:{_CMD_SUB}|{_CHAR})++"
_FLAG = r"-(?!p)(?:(?!\$\()[^\s\"',;|&<>()`\\])*+"
_OPTION = (rf"(?:(?:-\w*[ew]|--(?:execute|where|init-command))=?(?:[ \t]++{_quoted('sql', lines=True, blank=True)}|{_quoted('sql_glued', lines=True)})"
           rf"|{_FLAG}(?:{_CMD_SUB}|{_quoted('glued')})?+"  # ``-uroot``, ``--user="a b"``, ``--host=$(hostname)``
           rf"(?:[ \t]++(?:{_quoted('value', blank=True)}|{_CMD_SUB})|{_GAP}(?!-|\d*[<>]){_ARG})?+"  # ``-u root``, ``-h $(cat host)``
           rf"|(?:\d*|&)[<>]{{1,2}}&?[ \t]*+{_CHAR}++){_GAP}")  # ``2>/dev/null`` between options
# ``-user``, ``-uid`` and ``-used`` are options of ``find``
_LOGIN = r"(?:-(?!u(?:ser|id|sed)\b)[uhPS]|--(?:user|host|port|socket))"
_QUOTE_RE = re.compile(r"\n|(?<!\\)(\\*+)([\"'])")
# One shell word, or a quoted value that was cut. It ends before a quote, also an escaped one, and before a line break
# spelled ``\n``.
_PLAIN_RE = re.compile(r"(?:\\++(?![\"'nrt\s])|[^\s\"'\\`;|&<>()])+")
_MYSQL_RE = re.compile(  # ``journalctl -u mysql`` names a unit
    r"(?<!-u )(?<!--unit )(?:(?<![\w.=:/\\-])|(?<=bin[/\\])|(?<=\./)(?<!\.\./)|(?<=\d:)|(?<=\\[nrt]))"
    r"(?:mysql(?:dump|admin|check|import|show|slap|_upgrade)?|mariadb(?:-(?:dump|admin|check|import|show|slap|upgrade))?)"
    rf"(?:\.exe)?{_GAP}(?P<word>(?!-){_CHAR}++{_GAP}(?={_LOGIN}))?+(?P<options>(?:{_OPTION}){{0,60}}+)(?P<flag>-p)(?=\S)"
)
_SSHPASS_OPTIONS = rf"(?:(?:-v|-P(?:[ \t]*+(?:{_quoted('prompt', lines=True, blank=True)}|{_ARG})|{_GAP}{_ARG})){_GAP}){{0,9}}+"
_SSHPASS_RE = re.compile(
    rf"(?:(?<![\w.-])|(?<=\\[nrt]))sshpass(?P<item>\\*[\"'])?{_GAP}{_SSHPASS_OPTIONS}(?P<flag>-p)"
    # The next item of an argument list, when it is a string: ``["sshpass", "-p", password]`` holds no password.
    rf"(?(item)\\*[\"']\s*,(?:\s|\\++[nr])*+(?=\\*[\"'])|(?:[ \t]|\\\r?\n)*+)(?=\S)"
)
# With a value: ``ls mysql -h -print`` is no login
_LOGIN_RE = re.compile(rf"(?:^|[\s\"',]){_LOGIN}(?:=?\\*[\"']?[^\s\"',\\=]|{_GAP}[^\s-])")
# ``docker run mysql -p3306:3306``, ``nmap -p3306,33060``, ``kubectl logs mysql -p=true``
_PORT_RE = re.compile(r"=(?:true|false)|\d{1,5}(?:[,-]\d{1,5})*"
                      r"|(?:[\d.]+:|\[[\da-f:]+\]:)?\d+(?:-\d+)?:\d+(?:-\d+)?(?:/(?:tcp|udp))?")
_RUNS_RE = re.compile(rf"(?:{_GAP}|\s|\\++)++{_SSHPASS_OPTIONS}(?:[^\s\"',]*/)?(?:ssh|scp|sftp|rsync|sudo|autossh|git)\b")
_WORDS = frozenset(("to", "with", "and", "or", "for", "in", "before", "when", "option", "flag"))  # "Use sshpass -p with ssh"
# A variable, a template field, ``-p[password]`` in a manual, or prose without blanks (``-p，然后``, also as JSON escapes).
_NO_PASSWORD_RE = re.compile(r"\\*[$<{%`]|#\{|\[.*\][,.;:?!]*(?:$|[^\x00-\x7f]|\\+u)"
                             r"|[,.:;!?]*(?:[^\x00-\x7f]|\\+u(?!00[0-7])[\da-fA-F]{4})")


# What an example writes in place of a password; a scan that refuses files with secrets must accept such a README.
_EXAMPLE_RE = re.compile(r"(?i:(?:your|my)(?:[-_][a-z]+){0,2}[-_]?(?:password|passwd|pass)|x{3,})"
                         r"|[A-Z][A-Z_]*_(?:PASSWORD|PASSWD|PASS)")
# ``systemctl show mysql -P ExecStart -pMainPID``: a unit and its properties
_UNIT_RE = re.compile(r"\bsystemctl(?:[ \t]++-[^\s\"',;|&\\]++)*+[ \t]++show[ \t]++\Z")


class _Quotes:
    """The quotes open at a position of the text, read once from left to right and forgotten at a line break."""

    def __init__(self, text: str) -> None:
        self.text, self.pos = text, 0
        self.open: list[tuple[tuple[str, int], int]] = []  # the quote, and where it ends
        self.left: set[tuple[str, int]] = set()  # open at the end of an earlier line

    def advance(self, pos: int) -> None:
        for m in _QUOTE_RE.finditer(self.text, self.pos, pos):
            quote, tokens = _quote(m), [token for token, _ in self.open]
            if quote is None:
                self.left.update(tokens)
                self.open.clear()
            elif quote in tokens:
                if not _in_word(m):
                    del self.open[tokens.index(quote):]
            elif quote[0] == '"' or not _after_word(m):
                self.open.append((quote, m.end()))
        self.pos = pos

    def value(self, flag: int, start: int) -> tuple[int, int, bool] | None:
        """Start and end of the value of the option at ``flag``, and whether it runs up to a closing quote. None when
        there is no value, it starts with a blank, or the quote after the flag ends a string."""
        self.advance(start)
        outer = [token for token, _ in self.open]
        first, closes, end = _QUOTE_RE.match(self.text, start), False, None
        opened = start == flag + 2 and bool(self.open) and self.open[-1][1] == flag  # ``"-p…"``
        if first or opened:
            quote = _quote(first) if first else outer.pop()
            if closes := quote in outer:
                del outer[outer.index(quote):]
            start = first.end() if first else start
            ends = self._same(quote, outer, start, start + 513)
            end = next(ends, (None, 0))[0]
        quoted = end is not None
        if end is None:
            plain = _PLAIN_RE.match(self.text, start)
            end = plain.end() if plain else start
        if end == start or self.text[start].isspace():
            return None
        if first and closes and re.fullmatch(r"([+.]).*\1[rbfu]{1,2}", self.text[start:end], re.IGNORECASE):
            return None  # ``b'mysql -u root -p'+pw+b' db'``
        if first and _closes_a_string(self.text[start:end], cut=not quoted):
            # A string can also begin on an earlier line. Then the quotes of this kind after it on the line pair up, or
            # the value is code between two ends of the string (``-p'" . $pw . "'``, ``-p'"$pw"'``).
            later = sum(n for _, n in self._same(quote, outer, start, start + 1000))
            left = quote in self.left or (self.text[start] in "+." and self.text[end - 1] == self.text[start])
            if (closes or later == 0 or (left and later % 2 == 0)
                    or re.fullmatch(r"\\*([\"'])\1*\s*[$.+,%&|{].*\1", self.text[start:end])):
                return None
        return start, end, quoted

    def _same(self, quote: tuple[str, int] | None, outer: list[tuple[str, int]], start: int, stop: int
              ) -> Iterator[tuple[int, int]]:
        """Where the same quote comes again before an outer one or a line break, and 0 for an apostrophe, else 1."""
        for m in _QUOTE_RE.finditer(self.text, start, stop):
            token = _quote(m)
            if token is None or token in outer:
                return
            if quote and token[0] == quote[0] == "'" and token[1] > quote[1]:
                # The shell knows no escape between apostrophes: the quote ends here, and the word goes on or ends too.
                word = _PLAIN_RE.match(self.text, m.end())
                yield word.end() if word else m.end() - (1 << quote[1]), 1
            elif token == quote:
                yield m.end() - (1 << token[1]), int(not _in_word(m))


def _quote(m: re.Match[str]) -> tuple[str, int] | None:
    """The quote and how often it is escaped (``\\"`` in a JSON string: once). A password's own quote is escaped once
    more than the quotes around it, and an even rest of backslashes belongs to the text before the quote."""
    if m[2] is None:
        return None  # a line break
    slashes, levels = len(m[1]), 0
    while slashes % 2:
        slashes, levels = slashes // 2, levels + 1
    return m[2], levels


def _after_word(m: re.Match[str]) -> bool:
    before = m.string[max(m.start() - 3, 0):m.start()]
    if m[0] != "'" or len(before) < 2 or not before[-2:].isalnum():
        return False
    return not re.search(r"(?<!\w)(?:r[bf]|[bf]r)$", before, re.IGNORECASE)  # ``rb'…'`` opens a string


def _in_word(m: re.Match[str]) -> bool:
    return _after_word(m) and m.string[m.end():m.end() + 1].isalnum()  # ``don't``


def redact_client_passwords(text: str, mask: Callable[[str], str]) -> str:
    """Mask those passwords; the flag and the quotes stay."""
    if "-p" not in text:
        return text
    if "mysql" in text or "mariadb" in text:
        text = _redact(_MYSQL_RE, text, mask)
    if "sshpass" in text:
        text = _redact(_SSHPASS_RE, text, mask)
    return text


def _redact(pattern: re.Pattern[str], text: str, mask: Callable[[str], str]) -> str:
    out, done, pos, quotes = [], 0, 0, _Quotes(text)
    while m := pattern.search(text, pos):
        pos = m.end()
        if pattern is _MYSQL_RE and (not _LOGIN_RE.search(m["options"])
                                     or (not m["word"] and _UNIT_RE.search(text, max(m.start() - 200, 0), m.start()))):
            continue
        if not (value := quotes.value(m.start("flag"), pos)):
            continue
        start, end, quoted = value
        if _is_password(m, start, end, quoted):
            # Without backslashes and quotes: a kept head or tail must not cut a JSON escape in half.
            out += text[done:start], mask(re.sub(r"[\\\"']", "", text[start:end]))
            pos = done = end
        elif end - pos > 512:
            pos = end  # not read again: such a word can be as long as the text
    return "".join(out) + text[done:]


def _is_password(m: re.Match[str], start: int, end: int, quoted: bool) -> bool:
    value = m.string[start:end]
    if not value.strip(".…*,:?!)]}`\"'\\ -–—/") or value.startswith("«redacted"):
        return False  # the end of a sentence or of a code span, or masked already
    if _NO_PASSWORD_RE.match(value) or (not quoted and re.fullmatch(r",[a-z]*", value)):
        return False
    example = value if quoted else value.rstrip(".,:;?")
    if _is_userinfo_placeholder(example) or _EXAMPLE_RE.fullmatch(example):
        return False
    if m.re is _MYSQL_RE:
        return not _PORT_RE.fullmatch(value)
    return _RUNS_RE.match(m.string, end) is not None and value.lower() not in _WORDS


def _closes_a_string(value: str, *, cut: bool) -> bool:
    """True when the quote after the flag ends a string (``"mysql -u root -p" + password``): what follows is code or prose."""
    if value[0] in ",)]}> \t\\\"'" or re.match(r"\.\w+\(", value) or re.fullmatch(r"\W{1,3}", value):
        return True  # also ``"mysql -u root -p".split(" ")`` and an operator between two strings
    return (value[0] in "+.;:%/?!" and (cut or any(c.isspace() or c == "\\" for c in value))) or (value[0] in "+." and value[-1] == value[0])
