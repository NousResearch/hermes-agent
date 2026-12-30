"""Passwords after the short ``-p`` of the MySQL / MariaDB clients and of ``sshpass``.

``-p`` is a port, a path or a mode nearly everywhere else, and ``mysql`` is also a user, a unit and a container. So the
flag counts only where the call is certain: after a login option (``mysql -u root -p…``), and for ``sshpass`` when the
command it runs follows. The MySQL clients take a password only when it is glued to the flag (``-p mydb`` asks for one
and opens ``mydb``). A call without a login option (``mysqldump -p… app``) is not masked: it reads like other uses.
"""

import re
from collections.abc import Callable

_GAP = r"(?:[ \t\"',]|\\\r?\n|\\{3,}+n|\\++[\"'])++"  # between two words, also in JSON or in an argument list
_CHAR = r"[^\s\"',;|&<>()`\\]"
_QUOTED = r"\\*+(?:\"(?![\s,])[^\"\n]{0,300}+\"|'(?![\s,])[^'\n]{0,300}+')"
_OPTION = (rf"-(?!p){_CHAR}*+{_QUOTED}?+"  # ``-uroot``, ``--user="a b"``
           rf"(?:[ \t]++{_QUOTED}|{_GAP}(?!-){_CHAR}++)?+{_GAP}")  # ``-u root``
_LOGIN = r"(?:-(?!user\b)[uhPS]|--(?:user|host|port|socket))"  # ``-user`` is an option of ``find``
_VALUE = (
    # Quoted; ``\"`` is the quote of a command inside a JSON string, and such a string can end inside the quotes.
    r"(?:(?P<quote>\\*[\"'])(?P<quoted>(?:(?!(?P=quote)|\"\s{0,9}[,}\]:])(?:\\.|[^\\\n])){1,512})(?P=quote)"
    # One shell word, or a quoted value that was cut. It ends before a quote, also an escaped one, and before a line
    # break spelled ``\n``.
    r"|(?P<open>\\*[\"'])?(?P<plain>(?:\\++(?![\"'nrt\s])|[^\s\"'\\`;|&<>()])+))"
)
_MYSQL_RE = re.compile(  # ``journalctl -u mysql`` names a unit
    r"(?<!-u )(?:(?<![\w.=:/\\-])|(?<=bin[/\\])|(?<=\./)(?<!\.\./)|(?<=\d:)|(?<=\\[nrt]))"
    r"(?:mysql(?:dump|admin|check|import|show|slap|_upgrade)?|mariadb(?:-(?:dump|admin|check|import|show|slap|upgrade))?)"
    rf"(?:\.exe)?{_GAP}(?:(?!-){_CHAR}++{_GAP}(?={_LOGIN}))?+(?P<options>(?:{_OPTION}){{0,60}}+)-p{_VALUE}"
)
_SSHPASS_RE = re.compile(
    rf"(?:(?<![\w.-])|(?<=\\[nrt]))sshpass(?P<item>\\*[\"'])?{_GAP}(?:-v{_GAP})*+"
    rf"(?:-P[ \t]*+(?:{_QUOTED}|{_CHAR}++){_GAP})?+-p"
    # The next item of an argument list, when it is a string: ``["sshpass", "-p", password]`` holds no password.
    rf"(?(item)\\*[\"']\s*,\s*(?=\\*[\"'])|(?:[ \t]|\\\r?\n)*){_VALUE}"
)
_LOGIN_RE = re.compile(rf"(?:^|[\s\"',]){_LOGIN}")
# ``docker run mysql -p3306:3306``, ``nmap -p3306,33060``, ``kubectl logs mysql -p=true``
_PORT_RE = re.compile(r"=(?:true|false)|\d{1,5}(?:[,-]\d{1,5})*"
                      r"|(?:[\d.]+:|\[[\da-f:]+\]:)?\d+(?:-\d+)?:\d+(?:-\d+)?(?:/(?:tcp|udp))?")
_RUNS_RE = re.compile(r"[\s\"',\\]++(?:[^\s\"',]*/)?(?:ssh|scp|sftp|rsync|sudo|autossh|git)\b")
_WORDS = frozenset(("to", "with", "and", "or", "for", "in", "before", "when", "option", "flag"))  # "Use sshpass -p with ssh"
# A variable, a template field, ``-p[password]`` in a manual, or prose without blanks (``-p，然后``, also as JSON escapes).
_NO_PASSWORD_RE = re.compile(r",[a-z]*$|\\*[$<{%`]|#\{|\[.*\][,.;:]*$|[,.:;!?]*(?:[^\x00-\x7f]|\\+u(?!00[0-7])[\da-fA-F]{4})")


def redact_client_passwords(text: str, mask: Callable[[str], str]) -> str:
    """Mask those passwords; the flag and the quotes stay."""
    if "-p" not in text:
        return text

    def sub(m: re.Match[str]) -> str:
        group = "plain" if m["quoted"] is None else "quoted"
        value, in_quotes = m[group], bool(m["quote"] or m["open"])
        if in_quotes and _closes_a_string(value, cut=m["quote"] is None):
            return m[0]
        if not value.strip(".…*,:?!)]}`\"'\\ -–—/") or value.startswith("«redacted"):
            return m[0]  # the end of a sentence or of a code span, or masked already
        if _NO_PASSWORD_RE.match(value):
            return m[0]
        if m.re is _MYSQL_RE:
            called = _LOGIN_RE.search(m["options"]) and not _PORT_RE.fullmatch(value)
        else:
            called = _RUNS_RE.match(m.string, m.end()) and value.lower() not in _WORDS
        if not called:
            return m[0]
        start, end = m.start(group) - m.start(), m.end(group) - m.start()
        return m[0][:start] + mask(value) + m[0][end:]

    if "mysql" in text or "mariadb" in text:
        text = _MYSQL_RE.sub(sub, text)
    if "sshpass" in text:
        text = _SSHPASS_RE.sub(sub, text)
    return text


def _closes_a_string(value: str, *, cut: bool) -> bool:
    """True when the quote after the flag ends a string (``"mysql -u root -p" + password``): what follows is code or prose."""
    if value[0] in ",)]}> \t\\\"'" or re.match(r"\.\w+\(", value) or re.fullmatch(r"\W{1,3}", value):
        return True  # also ``"mysql -u root -p".split(" ")`` and an operator between two strings
    return (value[0] in "+.;:%/?!" and (cut or any(c.isspace() or c == "\\" for c in value))) or (value[0] in "+." and value[-1] == value[0])
