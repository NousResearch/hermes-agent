"""The copy of a flagged command that the smart-approval reviewer reads, with credential values masked.

``redact_sensitive_text`` is made for display: it reads ``DB_PASSWORD=x;next`` or ``--password "$(next)"`` as
one long value, so its output can lack something that will run. The reviewer decides on this copy, so here a value
is masked only when it cannot be read anyway: random characters, not words. Every operator, quote, expansion, name
and path step stays, also under a secret-looking name (``TOKEN_FILE=ProdDb2024; rm $TOKEN_FILE``). A password made
of words is therefore left as it is.
"""

import re
from collections import Counter
from urllib.parse import unquote

from agent.redact import (
    _is_sensitive_url_param, _key_has_secret_keyword, _redact_exact_values,
    contains_secret_prefix, redact_sensitive_text,
)

# A word: a run without blanks, quotes, or a character that can start a command, an expansion or a call.
_WORD_RE = re.compile(r"""[^\s;&|<>(){}`$"'\\]{8,}+""")
_NAME_RE = re.compile(r"-{0,2}[\w.\-]{1,100}+[=:](?=[^=:])")
# A URL inside a word. It ends before ``,NAME=`` and before a flag (``https://h/--password=x/../y``), whose value
# the display redactor would take up to the next blank. A comma in the userinfo belongs to the password.
_URL_RE = re.compile(r"(?<![A-Za-z0-9+.\-])[A-Za-z][A-Za-z0-9+.\-]*+://(?:[^/?#]*@)?"
                     r"(?:[^,\-]|,(?![\w.\-]{1,100}+[=:])|(?<=\w)-|-(?![A-Za-z\-]))*+")
_USERINFO_RE = re.compile(r"([^:]*+://)([^/?#:]*)(:[^/?#]*|)@")
_GLUE_RE = re.compile(r"((?<![,:\[\]])[,:\[\]]++(?=[A-Za-z_][\w.\-]{0,100}+=(?!=)|$))")

# What the shell keeps together: a quoted string, or a run up to a blank or an operator (an unquoted ``&`` ends a URL).
_SHELL_TOKEN_RE = re.compile(r""""(?:[^"\\]|\\.)*+"|'[^']*+'|(?:[^\s"'\\;&|<>]|\\.)++""", re.DOTALL)
_QUERY_RE = re.compile(r"(?:://|\?(?=[\w.~%\-\[\]]{1,100}+=))\S*+")
# The same where no URL is in sight: ``"$BLOB_URL&sig=<key>"``, ``"&sig=<key>"``.
_QUERY_TAIL_RE = re.compile(r"""(?:\$\{?\w++\}?[^\s&"'$]*+(?=&)|(?<=["'])(?=&))\S*+""")
_PARAM_RE = re.compile(r"""([?#&])([\w.~%\-\[\]]{1,100}+)=([^\s;&|<>(){}`$"'\\#]++)""")

# Text the shell does not read: the value of a credential name or flag in quotes, and in a quoted URL the password and
# the parameters. ``"..."`` counts when nothing in it expands, or as JSON: ``"password":"<value>"``.
_QUOTED_VALUE_RE = re.compile(r"""(?<![\w.\-])([\w.\-]{1,100}+)(\\?["']?)(?:\s*+[=:]\s*+|\s++)"""
                              r"""('[^'\s]{8,}+'|"[^"\s]{8,}+(?<!\\)"|\\"[^"\s]{8,}+(?<=\\)")""")
_QUOTED_PASSWORD_RE = re.compile(r"""(://[^\s/?#:"']*+:)([^\s/?#"']{8,})(?=@)""")
_QUOTED_PARAM_RE = re.compile(r"""([?#&])([\w.~%\-\[\]]{1,100}+)=([^\s?&#"']{8,}+)""")
_EXPANDS_RE = re.compile(r"[$`\\]")
# Code for an inner shell, not a password: ``${name}``, ``$IFS``, ``$(call)``, a call in backticks, ``{rm,-rf,name}`` (no quote: JSON).
_CODE_RE = re.compile(r"\$\{[^{}]++\}|\$IFS\b|\$\(|`[\w./\-]++`|\{[^{},\x22]*+,[^{}\x22]*+\}")
# Where a quoted value is taken apart: operators, and characters written as a code (``%3B``, ``\x3B``, ``\u003B``).
_CUT_RE = re.compile(r"(%[0-9A-Fa-f]{2}|\\++(?:x?[0-9A-Fa-f]{2}|[xuU]\{?[0-9A-Fa-f]{2,8})|[;&|<>(){}`$]++|\\++)")
# With a slash these are part of a path or address: ``10.0.0.5:80/K8s``, ``~/K8s/*``.
_PUNCTUATION_RE = re.compile(r"[^\w./+=\-:@~*,\[\]#%]|^[^/:@~*,\[\]#%]*[:@~*,\[\]#%][^/]*$")

_KEY_BLOCK_RE = re.compile(r"-----BEGIN[A-Z ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END")
_KEY_LINE_RE = re.compile(r"(?:(?<![\w./+=~\-\\])|(?<=\\n))[A-Za-z0-9+/]{2,}+={0,2}(?![\w./+=~(\-])")

_RUN_RE = re.compile(r"[A-Za-z0-9]+")
_NAME_PART_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_HASH_RE = re.compile(r"[0-9a-fA-F]{16,}+|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_CAPITALS_RE = re.compile(r"(?<![A-Z0-9])(?=[A-Z]*[0-9])(?=[0-9]*[A-Z])[A-Z0-9]{24,}")
_LOWER_RUN_RE = re.compile(r"(?<![A-Za-z0-9])[a-z0-9]{20,}+(?![A-Z])")
# A path step that can be read: ``x86``, ``v4l2``, a commit hash, ``ProdDb2024``, ``API``.
_STEP_RE = re.compile(r"[a-z0-9]{0,8}|[0-9a-f]{7,}|(?:[A-Z][a-z]++|[a-z]{2,}+|[A-Z]{2,}+|[0-9]++)+")
# A part of a password that is no reason to hide it, and could matter: ``id``, ``IFS``, ``10``, ``x86``, ``V2``, ``Data2024``.
_KEPT_RUN_RE = re.compile(rf"(?=[^A-Z]|.{{4}})(?:{_STEP_RE.pattern})|[A-Z]?[0-9]+|[A-Z]+")
# The same for text with a vendor prefix, where ``abc123def456`` is a key: ``sk-prod-backup-2024``.
_PLAIN_WORDS_RE = re.compile(r"(?:(?:[A-Z]?[a-z]{1,19}(?:[A-Z][a-z]{1,19}+)*+)?[0-9]{0,8}(?:[^A-Za-z0-9]++|$))+")


def _is_random(text: str, one_in: int = 4) -> bool:
    """Case and digits change about every second character of a random key, and once per word in a name."""
    runs = _RUN_RE.findall(text)
    changes = sum(len(_NAME_PART_RE.findall(run)) - 1 for run in runs)
    return changes > 0 and one_in * changes >= sum(map(len, runs))


def _is_key(text: str) -> bool:
    if contains_secret_prefix(text):
        return _PLAIN_WORDS_RE.fullmatch(text) is None
    if len(text) < 12 or not re.search(r"[A-Z0-9]", text):
        return False
    if _HASH_RE.fullmatch(text) or _CAPITALS_RE.search(text):
        return True
    # ``addPairToJSMap.js`` and ``getElementByIdOrName2`` change often for a name; a long run in one case changes less in a key too.
    return _is_random(text, 6 if _LOWER_RUN_RE.search(text) else 3 if len(text) < 20 or _STEP_RE.fullmatch(text) else 4)


def _is_password(value: str) -> bool:
    """A random value with punctuation, judged as a whole: much of it cannot be read."""
    runs = _RUN_RE.findall(value)
    size, unread = sum(map(len, runs)), sum(len(run) for run in runs if not _KEPT_RUN_RE.fullmatch(run))
    return (size >= 10 and 5 * unread >= 2 * size and 2 * len(_NAME_PART_RE.findall(value)) >= size
            and re.search(r"[a-z]", value) is not None and _PUNCTUATION_RE.search(value) is not None
            and "://" not in value and not contains_secret_prefix(value))


def _mask_runs(text: str) -> str:
    """What is left of a password after the rules for words. Operators, words and numbers stay: an inner shell may run them."""
    return _RUN_RE.sub(lambda m: m[0] if _KEPT_RUN_RE.fullmatch(m[0]) else "***", text)


def _mask_literal(value: str) -> str:
    """*value* is text for the shell: a ``;`` or ``$`` in it does not end a password, but may still matter to an inner shell."""
    plain = unquote(value)
    if _CODE_RE.search(plain) or not _is_password(plain):
        return value
    parts = _CUT_RE.split(value)
    parts[::2] = [_mask_runs(_mask_glued(part, True)) for part in parts[::2]]
    return "".join(parts)


def _mask_value(value: str) -> str:
    """*value* with its random parts as ``***``. Steps of a path are judged one by one, so ``..`` and names stay."""
    steps = value.split("/")
    if len(steps) == 1:
        return "***" if _is_key(value) else value
    unread = "/".join(step for step in steps if not _STEP_RE.fullmatch(step))
    if contains_secret_prefix(steps[0]):
        masked = [step if _PLAIN_WORDS_RE.fullmatch(step) else "***" for step in steps]
    elif len(unread) >= 12 and re.fullmatch(r"[A-Za-z0-9+/=_\-]+", value) and _is_random(unread):
        masked = [step if _STEP_RE.fullmatch(step) else "***" for step in steps]  # one key whose base64 holds ``/``
    else:
        masked = ["***" if _is_key(step) and not _HASH_RE.fullmatch(step) else step for step in steps]
    shown = "***" if set(masked) == {"***"} else "/".join(masked)
    return _mask_runs(shown) if _is_password(value) else shown


def _mask_key_line(m: "re.Match[str]") -> str:
    """A line between the markers of a private key. A command between two echoed markers stays."""
    steps = m[0].rstrip("=").split("/")
    return m[0] if all(map(_STEP_RE.fullmatch, steps)) or not _is_random(m[0], 6) else "***"


def _mask_param(m: "re.Match[str]") -> str:
    """``?api_key=<key>`` without the key. ``?code=rm+-rf`` or ``?key=https://host`` tells what the request does: kept."""
    if not _is_sensitive_url_param(m[2]) or m.string.startswith("(", m.end()):
        return m[0]
    value = unquote(m[3])
    plain = re.fullmatch(r"[\w.~/+=\-]+", value)
    masked = _mask_value(value) if plain else _mask_literal(m[3])
    return m[0] if masked == value else f"{m[1]}{m[2]}={masked}"


def _mask_quoted(command: str) -> str:
    """Passwords that the rules for words would judge in pieces, cut at a ``;`` or ``$`` that is only text here."""
    found: dict[str, str] = {}

    def _mask(value: str) -> str:
        masked = _mask_literal(value)
        if masked != value:
            found[value] = masked
        return masked

    def _mask_url_password(m: "re.Match[str]") -> str:
        return m[0] if m[0][0] not in "\"'" else _QUOTED_PASSWORD_RE.sub(
            lambda p: p[0] if m[0][0] == '"' and _EXPANDS_RE.search(p[2]) else p[1] + _mask(p[2]), m[0])

    def _mask_named(m: "re.Match[str]") -> str:
        mark = m[3][:1 + m[3].startswith("\\")]
        value = m[3][len(mark):-len(mark)]
        is_json = m[2] + mark == '""' and ":" in m.string[m.end(2):m.start(3)]
        if mark != "'" and not is_json and _EXPANDS_RE.search(value):
            return m[0]
        # Not a credential name: look inside, ``-d '{"password":"<value>"}'``.
        masked = _mask(value) if _key_has_secret_keyword(m[1]) else _QUOTED_VALUE_RE.sub(_mask_named, value)
        return m[0][:-len(m[3])] + mark + masked + mark

    command = _SHELL_TOKEN_RE.sub(_mask_url_password, _QUOTED_VALUE_RE.sub(_mask_named, command))
    for value, masked in found.items():
        command = command.replace(value, masked)
    return command


def _mask_params(command: str) -> str:
    """URL parameters only: ``true &code=x`` assigns a shell variable. In a here-document ``&`` is text."""
    def _mask_query(url: "re.Match[str]") -> str:
        return _PARAM_RE.sub(_mask_param, url[0])

    def _mask_queries(m: "re.Match[str]") -> str:
        def _mask_quoted_query(url: "re.Match[str]") -> str:
            return _PARAM_RE.sub(_mask_param, _QUOTED_PARAM_RE.sub(
                lambda p: p[0] if m[0][0] == '"' and _EXPANDS_RE.search(p[3]) else _mask_param(p), url[0]))

        mask = _mask_quoted_query if m[0][0] in "\"'" else _mask_query
        return _QUERY_TAIL_RE.sub(mask, _QUERY_RE.sub(mask, m[0]))

    command = _SHELL_TOKEN_RE.sub(_mask_queries, command)
    return _QUERY_RE.sub(_mask_query, command) if "<<" in command else command


def _mask_glued(text: str, exposed: bool) -> str:
    """A word, or what stands beside the URL in it: ``API_TOKEN=<key>,B=c``."""
    parts = _GLUE_RE.split(text)
    for i in range(0, len(parts), 2):
        name = _NAME_RE.match(parts[i])
        start = name.end() if name else 0
        if exposed or name and _key_has_secret_keyword(name[0].strip("-=:")):
            parts[i] = parts[i][:start] + _mask_value(parts[i][start:])
    return "".join(parts)


def _mask_url(url: str) -> str:
    """*url* without password, token or webhook secret. No assignment rules: ``AUTH_URL=https://host/x`` is a destination.
    The userinfo is taken off first: the display redactor reads ``x-access-token:<key>@host/x`` as one value."""
    userinfo = _USERINFO_RE.match(url)
    if userinfo:
        scheme, user, colon = userinfo.groups()
        url = scheme + url[userinfo.end():]
    shown = redact_sensitive_text(url, force=True, code_file=True, keep_phone_numbers=True)
    if not userinfo:
        return shown
    return f"{scheme}{_mask_value(user)}{colon and ':***'}@{shown.removeprefix(scheme)}"


def mask_for_review(command: str) -> str:
    """*command* with each unreadable credential replaced by ``***``. Works whatever ``security.redact_secrets`` says."""
    command = _redact_exact_values(command)  # vault values never reach a model, whatever they look like
    last = command.rfind("-----END") + len("-----END")
    command = _KEY_BLOCK_RE.sub(lambda m: _KEY_LINE_RE.sub(_mask_key_line, m[0]), command[:last]) + command[last:]
    command = _mask_params(_mask_quoted(command))
    shown = redact_sensitive_text(command, force=True, keep_phone_numbers=True)
    written, still_shown = (Counter(_WORD_RE.findall(text)) for text in (command, shown))

    def _mask(m: "re.Match[str]") -> str:
        word = m.group()
        if command.startswith("(", m.end()):
            return word  # a call is code, not a value
        if command.endswith("${", 0, m.start()) and command.startswith("}", m.end()) and re.fullmatch(r"\w+", word):
            return word  # the name of a variable; ``${NAME:-<key>}`` holds a value too
        # Every copy of a key is masked: the one after ``echo`` gives it away as well as the one after ``--token``.
        exposed = still_shown[word] < written[word]
        out, pos = [], 0
        for url in _URL_RE.finditer(word) if "://" in word else ():
            out += _mask_glued(word[pos:url.start()], exposed), _mask_url(url[0])
            pos = url.end()
        return "".join(out) + _mask_glued(word[pos:], exposed)

    return _WORD_RE.sub(_mask, command)
