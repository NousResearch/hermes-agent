"""Exact pre-gates for the credential patterns of ``agent.redact``.

A gate may only skip a pattern that cannot match, so each one is a condition the pattern itself requires:

* :class:`FoldedText` for case-insensitive patterns: a literal the pattern spells out, looked up in the folded
  text. ``re.IGNORECASE`` lets four non-ASCII characters match an ASCII letter (``ſ`` s, ``ı``/``İ`` i, the
  Kelvin sign k); :func:`fold` maps each to that letter, so a folded lookup never misses a match.
* the ``*_GATE_RE`` patterns: a run every match contains, written so it opens on a literal character. The regex
  engine then jumps from literal to literal instead of trying the full pattern at every position.
"""

import re


def fold(text: str) -> str:
    """*text* with every character ``re.IGNORECASE`` equates with an ASCII letter mapped to that lower-case letter."""
    low = text.lower()  # the Kelvin sign becomes ``k`` here, and ``İ`` becomes ``i`` + U+0307
    return low if low.isascii() else low.replace("i\u0307", "i").replace("\u0131", "i").replace("\u017f", "s")


class FoldedText:
    """``contains(text, literals)`` for one redaction call, folding *text* once and again only when a pass changed it."""

    __slots__ = ("_low", "_text")

    def __init__(self) -> None:
        self._text = self._low = ""

    def contains(self, text: str, literals: tuple[str, ...]) -> bool:
        if text is not self._text:
            self._text, self._low = text, fold(text)
        return any(literal in self._low for literal in literals)


# Literals (folded), one of which every match of the named pattern contains. A new alternative in one of those
# patterns belongs here too; tests/agent/redaction/test_gates.py expands the patterns and fails when one is missing.
SECRET_HEADER_LITERALS = ("api-key", "apikey", "api-token", "auth-token", "access-token")
COOKIE_LITERALS = ("cookie",)
CURL_HEADER_LITERALS = ("-h",)  # ``-H`` and ``--header``
# JSON / Python repr / bare-number / YAML fields: the key policies of _redact_assignments' ``:`` passes.
FIELD_KEY_LITERALS = ("key", "token", "secret", "pass", "pwd", "bearer", "credential", "authorization")
CLI_FLAG_LITERALS = ("-pass", "-token", "-api", "-client", "-access", "-account", "-auth", "-session",
                     "-secret", "-bearer", "-credential")
CONTAINER_CLI_LITERALS = ("docker", "podman", "nerdctl")
CONNSTR_LITERALS = ("accountkey", "sharedaccesskey", "sharedaccesssignature")
KV_PASSWORD_LITERALS = ("password", "pwd")
BASIC_PAIR_NAME_LITERALS = ("auth", "basic", "cred", "login", "proxy", "userpass", "userinfo")
DB_SCHEME_LITERALS = ("postgres", "mysql", "mariadb", "mongodb", "redis", "amqp")
WEBHOOK_LITERALS = ("hooks.slack", "webhooks/", "office.com", "logic.azure.com", "api.powerplatform.com")

ZHIPU_GATE_RE = re.compile(r"\.(?<=[0-9a-f]{32}\.)[A-Za-z0-9]{16}")
DISCORD_GATE_RE = re.compile(r"\.(?:(?<=mfa\.)|[A-Za-z0-9_-]{6,7}\.[A-Za-z0-9_-]{27})")
INFISICAL_GATE_RE = re.compile(r"st\.[0-9a-fA-F]{8}-")  # a fixed literal start, unlike the two above: found by a plain search
TELEGRAM_GATE_RE = re.compile(r":(?<=\d{8}:)[-A-Za-z0-9_]{30}")
URL_BARE_TOKEN_GATE_RE = re.compile(r"://[^\s:@/\"]{8,}@")
NETWORK_PATH_GATE_RE = re.compile(r"//[^/\s?#@:\"]+:[^/\s?#@\"]{8,}@")
PHONE_GATE_RE = re.compile(r"\+[1-9]\d{6}")


def compile_literal_gates(literals, *, word_start: bool = False) -> tuple["re.Pattern[str]", ...]:
    """Patterns, one of which matches a text exactly when it holds one of *literals* (with ``word_start``: one not
    preceded by an ASCII alphanumeric). Each opens on the literals' shared last character, so the many ``…_`` and
    ``…-`` key prefixes are checked at the separators of a text instead of by one full scan each."""
    left = r"(?<![A-Za-z0-9])" if word_start else ""
    by_last: dict[str, dict[int, dict[str, None]]] = {}
    for literal in literals:
        if literal:
            by_last.setdefault(literal[-1], {}).setdefault(len(literal), {})[literal] = None
    return tuple(
        re.compile(re.escape(last) + "(?:" + "|".join(
            f"(?<={left}(?:{'|'.join(map(re.escape, same_length))}))" for same_length in by_length.values()) + ")")
        for last, by_length in by_last.items())
