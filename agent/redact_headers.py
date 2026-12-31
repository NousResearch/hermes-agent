"""Credential-bearing HTTP header masking for agent.redact.

Authorization / Proxy-Authorization headers (scheme word kept), API-key style headers
(``x-api-key``…) and Cookie / Set-Cookie headers in raw header lines, curl ``-H`` arguments,
mid-line log text and JSON-serialized request dumps.
"""

import re

from agent.redaction.gates import COOKIE_LITERALS, CURL_HEADER_LITERALS, SECRET_HEADER_LITERALS, FoldedText
from agent.redaction.quoted_authorization import redact_quoted_authorization

# A header value that only names where the credential lives (a shell or env reference, a
# template expression, a docs placeholder) holds no secret bytes. Masking it corrupts the
# command or config the agent reads back and then copies (#96529, #133402, #141960). A full
# match keeps it fail-closed: ``${X}opaque…`` still masks. A bare ``$NAME`` counts only in
# env-var case, because a ``$``-led mixed-case run in a log line is a value (``$opaqueValue…``).
# ``${…}`` holds a name path only, never a ``:-default``. An expression body (``$(…)``,
# ``{{ … }}``, ``<…>``) can embed the key itself, so it must carry no literal-looking run; a
# name arm needs no such check (``${SERVICE1_API_KEY}``). A trailing run of closers (a JS
# template's backtick, the enclosing literal's ``)``/``}``) carries no secret.
_NAME_PATH = r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*"
# ``$(…)`` counts only for a read-only operation that fetches a stored secret by name or path,
# never for the tool alone: ``$(vault login ab-cd-ef)`` / ``$(gh auth login --with-token …)`` /
# ``$(security add-generic-password -w …)`` and ``$(printf …)`` take the value as an argument.
# The operation's arguments name a path or item only (``$HOME``/``${DIR}`` may spell it): a
# redirect, pipe, separator or nested substitution (``$(cat <<<ab-cd-ef)``) can feed it a
# literal, and a ``key=value`` data argument (``vault read auth/token/lookup token=…``) is one,
# so those mask. Only ``$NAME`` / ``${NAME}`` expand there: ``${X:-ab-cd-ef}`` carries a default.
_SECRET_READ_OPERATIONS = (
    "cat", "printenv", "op read", "op item get", "pass show", "gopass show",
    "gcloud secrets versions access", "gcloud auth print-access-token",
    "gcloud auth print-identity-token", "gcloud auth application-default print-access-token",
    "gh auth token", "vault kv get", "vault read", "vault print token",
    "security find-generic-password", "security find-internet-password", "secret-tool lookup",
)
_SECRET_READER = "(?:{})(?![\\w.-])".format(
    "|".join(re.escape(op).replace("\\ ", "[ \\t]+") for op in _SECRET_READ_OPERATIONS))
_READER_ARG_CHAR = r"(?:[^()<>|&;$`=\s]|\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*+))"
# An argument is a ``-option[=value]`` or a bare word with no ``=``; possessive, so no backtracking.
_READER_ARGS = (rf"(?:[ \t]+(?:-{_READER_ARG_CHAR}*+(?:={_READER_ARG_CHAR}*+)?|(?!-){_READER_ARG_CHAR}++)){{0,24}}"
                r"[ \t]*")
# A template expression is a reference only when its body is a variable path (Helm's
# ``.Values.key``, ``secrets['KEY']``, filters ``| b64enc``); a bare quoted literal
# ``{{ 'ab-cd-ef' }}`` is the value. A quoted key only counts as a lookup on a name.
_TEMPLATE_PATH = rf"\.?{_NAME_PATH}(?:\[\s*(?:'[\w.-]+'|\"[\w.-]+\"|\d+)\s*\])*"
_TEMPLATE_BODY = rf"\s*{_TEMPLATE_PATH}(?:\s*\|\s*{_NAME_PATH})*\s*"
# A CI expression reads contexts by name (``${{ secrets.KEY }}``, ``${{ steps.app-token.outputs.token || github.token }}``).
_CI_CONTEXT = r"[a-z]{2,12}(?:\.[A-Za-z_][\w-]*|\[\s*'[\w.-]+'\s*\])+"
_REFERENCE_VALUE_RE = re.compile(
    rf"(?:(?P<name>\\?\$\{{(?:env:)?{_NAME_PATH}\}}"  # ${VAR}, ${env:VAR}, ${opts.key}, n8n ${$env.KEY}
    r"|\$[A-Z_][A-Z0-9_]*|\$env:[A-Za-z_]\w*"  # $API_KEY, PowerShell $env:KEY
    rf"|\$\{{\{{\s*{_CI_CONTEXT}(?:\s*\|\|\s*{_CI_CONTEXT})*\s*\}}\}}"
    r"|\{[A-Za-z_][\w.]*\}|%(?:\([A-Za-z_]\w*\))?s|%[A-Z_][A-Z0-9_]*%"  # f-string {token}, %s, %API_KEY%
    r"|(?:\$env|process\.env|import\.meta\.env)\.[A-Za-z_]\w*)"
    rf"|\$\({_SECRET_READER}{_READER_ARGS}\)"  # $(cat key.txt), $(op read op://…)
    rf"|\$?\{{\{{(?:{_TEMPLATE_BODY}\}}\}}|\.?(?:{_NAME_PATH})?)|<[A-Za-z][\w.-]*>"  # {{ secrets.KEY }}, <token>
    r")[`)\]},;]*"
)
_ALNUM_RUN_RE = re.compile(r"[A-Za-z0-9]{8,}")


def _is_reference(m: "re.Match[str] | None") -> bool:
    """A 16+ alnum run, or an 8+ one with a digit, in an expression body is literal key
    material (``$(printf …)``, ``{{ "…" }}``); variable names split at ``_`` and ``.``."""
    return m is not None and (m.group("name") is not None or not any(
        len(run) >= 16 or not run.isalpha() for run in _ALNUM_RUN_RE.findall(m.group(0))))


def is_reference_value(value: str) -> bool:
    """True when a header value is a reference or placeholder, not a literal credential."""
    return _is_reference(_REFERENCE_VALUE_RE.fullmatch(value.strip().strip("\"'")))


def _reference_at(text: str, pos: int) -> bool:
    """A reference starts at ``pos`` and ends at a word boundary: the inline pass's value
    class stops inside ``$(cat key.txt)`` and ``<token>`` before the reference does."""
    m = _REFERENCE_VALUE_RE.match(text, pos)
    return m is not None and _is_reference(m) and (m.end() == len(text) or text[m.end()] in " \t\r\n\"'")


# Authorization / Proxy-Authorization, any scheme or bare credential; header
# name and scheme word preserved. The credential class excludes quotes: pulling
# a closing quote into the mask turns value corruption into SYNTAX corruption
# (unterminated quote → shell EOF / SyntaxError). A scheme word with no token after it
# (``"authorization: bearer "``, ``(Authorization: Basic)``) is not a credential: the optional
# scheme group backs off and would otherwise mask the scheme word itself (#142574).
# The scheme may open a JS template literal (`` `Bearer ${KEY}` ``), or the backtick
# would become the masked "credential" and take the scheme word with it (#133402). A
# regex whitespace class right after the colon is this pattern's own source, not a header.
_AUTH_SCHEME_WORD = r"(?:bearer|basic|bot|token|digest|negotiate|ntlm|oauth)(?=[`)\],.;:!?]*(?:[\s\"']|$))"
_AUTH_HEADER_RE = re.compile(
    rf"((?:Proxy-)?Authorization:\s*)(?!\\s[*+?])(`?[A-Za-z][\w.+-]*\s+)?(?!{_AUTH_SCHEME_WORD})([^\s\"']+)",
    re.IGNORECASE)

# Gate for _AUTH_HEADER_RE: the header-name substring in ANY casing. A mixed-case
# name (aUtHoRiZaTiOn) contains neither the all-lower nor the all-upper run, so
# plain substring checks would never reach the IGNORECASE regex (issue #108807).
_AUTH_GATE_RE = re.compile(r"uthorization", re.IGNORECASE)


def redact_authorization_headers(text: str, mask, is_opaque) -> str:
    """Mask Authorization credentials with ``mask``; references and placeholders stay."""
    if not _AUTH_GATE_RE.search(text):  # cheapest gate over every casing
        return text

    def sub(m: re.Match) -> str:
        # The value class stops at a space, so ``$(gh auth token)`` is judged on the whole text.
        if is_reference_value(m.group(3)) or (m.group(3).startswith("$(") and _reference_at(text, m.start(3))):
            return m.group(0)
        return m.group(1) + (m.group(2) or "") + mask(m.group(3))

    return redact_quoted_authorization(_AUTH_HEADER_RE.sub(sub, text), mask, is_reference_value, is_opaque)


# What follows a ``,`` ``;`` ``|`` that ends a value: white space, a quote, a bracket, the end or a ``name=value`` field.
# The field needs its value: ``12|opaque=`` ends in base64 padding.
_AFTER_FIELD = r"(?:[\s\"'`&\\()<>{},;|]|$|[A-Za-z_][\w.\-]*+=\\*[\"']?[^\s\"'`&\\()<>{},;|=])"
# ``authorization=Bearer <key>`` / ``API_TOKEN="Bearer <key>"``: the assignment passes in agent/redact.py read an
# unquoted value up to the first space, so they mask the scheme word and leave the credential.
_SCHEME_ASSIGN_RE = re.compile(
    r"(?<![\w.\-])(?P<key>[\w.\-]++)(?P<sep>[^\S\r\n]*=[^\S\r\n]*\\*[\"']?)"
    r"(?P<scheme>(?:bearer|basic|bot|token|digest|negotiate|ntlm|oauth)[ \t]+)"
    # ``,`` ``;`` ``|`` belong to the credential (``12|opaque``) unless they end it (_AFTER_FIELD).
    r"(?P<cred>[A-Za-z0-9+/_\-~.](?:[^\s\"'`&\\()<>{},;|]"
    r"|[,;|](?!" + _AFTER_FIELD + r"))*+)",
    re.IGNORECASE)
_SCHEME_ASSIGN_GATE_RE = re.compile(r"=\s*\\*[\"']?(?:bearer|basic|bot|token|digest|negotiate|ntlm|oauth)[ \t]", re.IGNORECASE)
# ``token``, ``basic`` and ``bot`` are variable names and words too (``token = token + char``, ``auth = basic
# authentication``), so what follows counts as a credential only with a digit in it. ``YOUR_API_KEY_1`` is a metavar.
_SCHEME_CREDENTIAL_RE = re.compile(r"(?!_*+[A-Z][A-Z0-9]*_[A-Z0-9_]*+(?![\w.~+/=\-]))(?=[^\d\s]*\d)\S{6}")
# Behind an ``authorization`` key also letters that change case more than a name does: ``Basic dXNlcjpwYXNz``.
# No dot: ``client.getApiKey`` is a name.
_MIXED_CASE_RE = re.compile(r"(?=\S*[a-z][A-Z]\S*[a-z][A-Z])[A-Za-z+/=_~\-]{8,}+(?!\.?\w)")
# How a value starts that is masked already. The ENV patterns do not match there: their ``\S+`` would read on through the
# closing quote and the next fields of a JSON string, ``{"cmd": "API_TOKEN=***", "n": 1}``.
MASKED_VALUE_START = rf"\\*[\"']?(?:\*{{3}}(?:[\"'`)>}}](?!\w)|\\|$|[&,;|]{_AFTER_FIELD})|«redacted)"
# What is joined to a masked value, up to the next space. A ``Password=`` or ``token=`` in mid-line, or behind the ``n`` of
# an encoded line break, is a field that no other pattern finds.
_SECRET_WORD_KEY = r"(?=[\w.\-]*(?:key|token|secret|pass|pw|auth|cred))[\w.\-]++"
_JOINED_TO_MASK_RE = re.compile(
    rf"(?<![\w.\-])(?P<key>{_SECRET_WORD_KEY})(?P<mask>\s*=\s*\\*[\"']?(?:\*{{3}}|«redacted[^«»\s]*»))(?P<joined>\S++)",
    re.IGNORECASE)
# ``\u0026`` is how Go writes ``&`` in JSON.
_ENCODED_SEPARATOR = r"\\++(?:[nrt]|u0026)"
_CLOSING_QUOTE = r"[\"'`](?=[\s\"'`\\,;:|&)\]}>]|$)"
_NEXT_FIELD = r"[A-Za-z_][\w.\-]*+=\\*[\"']?[^\s\"'`\\=&,;|]"
# A key in capitals is left to the ENV patterns. The value ends before a closing quote, and before a separator that a
# ``name=value`` field, white space, a closing quote or the end follows: a password may hold any of these characters.
_JOINED_FIELD_RE = re.compile(
    rf"(?P<lead>(?<![\w.\-\\])|(?<!\\){_ENCODED_SEPARATOR})(?P<key>(?=[\w.\-]*(?-i:[a-z])){_SECRET_WORD_KEY})"
    # An opening quote, not the closing one behind an empty value: ``password=":x"`` against ``{"o": "password="}``.
    rf"(?P<sep>[=:](?:\\*(?:(?!{_CLOSING_QUOTE})[\"']|(?P<q>[\"'])(?=[^\w\s\"'`]++\w[^\s\"'`]*+(?P=q))))?+)(?!\*{{3}}|«redacted)"
    rf"(?P<value>(?:[^\s\"'`\\&,;|]++|(?!(?:{_ENCODED_SEPARATOR}){{1,2}}+{_NEXT_FIELD}|\\++{_CLOSING_QUOTE})\\++"
    rf"|(?!{_CLOSING_QUOTE})[\"'`]|[&,;|](?!{_NEXT_FIELD}|\s|$|\\*{_CLOSING_QUOTE}))++)",
    re.IGNORECASE)
# ``compass`` and ``bypass`` are words.
_PASSWORD_KEY_RE = re.compile(r"(?:passw(?:or)?d|passphrase|passcode|(?<!com)(?<!by)pass|pwd?)$", re.IGNORECASE)
# ``use_token=false``, ``max_tokens=4096`` and ``token_type=bearer`` are settings; ``password=4096`` and the
# ``secret_id`` of a Vault role are not.
_SETTING_VALUE_RE = re.compile(r"true|false|yes|no|on|off|null|none", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d{1,7}(?:\.\d{1,3})?")
_SETTING_KEY_RE = re.compile(r"(?:type|ur[li]|file|path|name|(?<!secret)(?<!secret[_.\-])id|endpoint|provider|limit|count)$", re.IGNORECASE)


def _is_secret_field(key: str, value: str, key_is_secret) -> bool:
    if _SETTING_VALUE_RE.fullmatch(value) or is_reference_value(value):
        return False
    if _PASSWORD_KEY_RE.search(key):
        return True
    return not (_NUMBER_RE.fullmatch(value) and "passw" not in key.lower() or _SETTING_KEY_RE.search(key)) and (
        key_is_secret(key) or key.lower().endswith("authorization"))


def redact_fields_joined_to_a_mask(text: str, mask, key_is_secret) -> str:
    """Mask the secret fields behind a value that is masked already: ``API_TOKEN=***,Password=<key>``."""
    if "***" not in text and "«redacted" not in text:
        return text
    has_url = "://" in text  # ``?token=***&key=…`` stays, as in the lower-case passes; the ENV pattern reads URLs too

    def field(m: re.Match) -> str:
        return m["lead"] + m["key"] + m["sep"] + mask("") if _is_secret_field(m["key"], m["value"], key_is_secret) else m[0]

    def sub(m: re.Match) -> str:
        if has_url and not m["key"].isupper():
            return m[0]
        return m["key"] + m["mask"] + _JOINED_FIELD_RE.sub(field, m["joined"])

    return _JOINED_TO_MASK_RE.sub(sub, text)


def redact_scheme_assignments(text: str, mask, key_is_secret) -> str:
    """Mask the credential after an auth scheme word in a ``key=Scheme credential`` assignment. An
    ``authorization`` key keeps the scheme word, as the header form does."""
    if not _SCHEME_ASSIGN_GATE_RE.search(text):
        return text

    def sub(m: re.Match) -> str:
        authorization = m.group("key").lower().endswith("authorization")
        if not _SCHEME_CREDENTIAL_RE.match(m.group("cred")) and not (authorization and _MIXED_CASE_RE.match(m.group("cred"))):
            return m.group(0)
        if authorization:
            # A head and tail over a credential and the text joined to it would show a short one in full.
            cred = "" if re.search(r"[,;|]", m.group("cred")) else m.group("cred")
            return m.group("key") + m.group("sep") + m.group("scheme") + mask(cred)
        if not key_is_secret(m.group("key")):
            return m.group(0)
        # Masked as one value: the scheme word left alone would be masked again by the next pass. ``mask("")`` is
        # the marker without a head or tail, which MASKED_VALUE_START knows.
        return m.group("key") + m.group("sep") + mask("")

    return _SCHEME_ASSIGN_RE.sub(sub, text)


# NOTE(perf): value loops here and in agent/redact.py are possessive where what follows cannot start inside a
# value: ``re`` otherwise stores 100 to 300 bytes per character of a long one, for the same match.
# API-key style headers (single opaque value, no scheme word): non-vendor-prefix
# values would otherwise leak when a curl command is echoed into tool output.
SECRET_HEADER_NAME_LIST = ("x-api-key", "x-goog-api-key", "api-key", "apikey", "x-api-token", "x-auth-token", "x-access-token")
_SECRET_HEADER_NAMES = rf"(?:{'|'.join(SECRET_HEADER_NAME_LIST)})"
_SECRET_HEADER_LINE_RE = re.compile(
    rf"(^[ \t]*(?:[<>][ \t]+)?{_SECRET_HEADER_NAMES}[ \t]*:[ \t]*)([^\r\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_SECRET_HEADER_INLINE_RE = re.compile(
    # ``$`` and ``&``/``;``/``|`` stay in the value (``x-api-key: &opaque…`` / ``a|opaque…`` in a
    # log is one credential) unless whitespace, end of text or another separator follows
    # (``&& ls``, ``; next``, ``||true``). A leading ``<``/``(`` is part of a log value
    # (``<opaque>``); later ``<>()`` are redirections/grouping and end the value.
    rf"({_SECRET_HEADER_NAMES}[ \t]*:[ \t]*)"
    rf"((?:[<(&;|]+(?![\s;&|<>()]|$))?(?:[^\s\"';&|<>()`\\]|[;&|](?![\s;&|<>()]|$))+)",
    re.IGNORECASE,
)
_SECRET_HEADER_DOUBLE_QUOTED_RE = re.compile(
    rf'((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)'
    rf'|--header(?:(?:[ \t]|\\\r?\n)+|=))")'
    rf'({_SECRET_HEADER_NAMES}:[ \t]*)'
    r'((?:\\\r?\n|\\.|[^"\\\r\n])++)(")',
    re.IGNORECASE,
)
_SECRET_HEADER_SINGLE_QUOTED_RE = re.compile(
    rf"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    rf"|--header(?:(?:[ \t]|\\\r?\n)+|=))')"
    rf"({_SECRET_HEADER_NAMES}:[ \t]*)([^'\r\n]+)(')",
    re.IGNORECASE,
)
_SECRET_HEADER_UNQUOTED_CURL_RE = re.compile(
    rf"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    rf"|--header(?:(?:[ \t]|\\\r?\n)+|=)){_SECRET_HEADER_NAMES}:)"
    r"((?:\\[^\r\n]|[^ \t\r\n;&|<>()$`\\])++)",
    re.IGNORECASE | re.MULTILINE,
)

# Same secret headers serialized in JSON form (``"x-api-key": "<value>"``). The
# bare-header regex above cannot match this shape — the closing quote sits
# between the name and the colon — and ``_JSON_FIELD_RE``'s key list omits the
# hyphenated header names, so opaque custom/local-backend keys (no vendor prefix
# for ``_PREFIX_RE`` to catch) leak verbatim from serialized request dumps. This
# mirrors the JSON-field redaction shape, so it is applied under the same
# ``code_file`` gate.
_SECRET_HEADER_JSON_RE = re.compile(
    # ``(?:\\.|[^"\\])`` consumes JSON string contents escape-aware, so a value
    # containing an escaped quote (``"ab\"cd"``) is masked whole rather than
    # truncated at the embedded quote (which would leave the tail in cleartext).
    rf'("{_SECRET_HEADER_NAMES}"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])++)(")',
    re.IGNORECASE,
)

# Fail closed for a recognized JSON header whose string value is truncated at
# a line boundary. The primary regex above handles all valid JSON strings; this
# fallback is deliberately line-bounded and its alternatives are disjoint so
# malformed diagnostic output cannot trigger unbounded backtracking.
_SECRET_HEADER_JSON_UNTERMINATED_RE = re.compile(
    rf'("{_SECRET_HEADER_NAMES}"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])*+(?:\\)?)(?=\r?\n|\Z)',
    re.IGNORECASE | re.MULTILINE,
)

# Cookie: / Set-Cookie: headers carry session, auth and CSRF tokens and were
# previously unhandled. The full cookie payload is masked while the header name
# is preserved. A ``name=value`` pair is required so plain prose ("the cookie:
# …") is left untouched.
# Restrict raw Cookie matching to an actual header line. A bounded cookie-name
# class avoids repeatedly scanning whole suffixes for '=' on malformed input.
_COOKIE_HEADER_LINE_RE = re.compile(
    r"(^[ \t]*(?:[<>][ \t]+)?(?:Set-)?Cookie:[ \t]*)"
    r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^\r\n]*)",
    re.IGNORECASE | re.MULTILINE,
)

# Shell commands commonly embed a header in a quoted ``-H`` argument. Separate
# delimiter-specific patterns cannot scan across another candidate opener, so
# repeated malformed fragments remain linear rather than quadratic.
_COOKIE_HEADER_DOUBLE_QUOTED_RE = re.compile(
    r'((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)'
    r'|--header(?:(?:[ \t]|\\\r?\n)+|=))")'
    r'((?:Set-)?Cookie:[ \t]*)'
    r'([!#$%&\'*+\-.^_`|~0-9A-Za-z]+=(?:\\\r?\n|\\.|[^"\\\r\n])*+)(")',
    re.IGNORECASE,
)
_COOKIE_HEADER_SINGLE_QUOTED_RE = re.compile(
    r"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    r"|--header(?:(?:[ \t]|\\\r?\n)+|=))')"
    r"((?:Set-)?Cookie:[ \t]*)([!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^'\r\n]*)(')",
    re.IGNORECASE,
)

# An unquoted ``-H Cookie:name=value`` argument cannot contain whitespace, so
# its token boundary is unambiguous and needs no open-ended delimiter search.
_COOKIE_HEADER_UNQUOTED_CURL_RE = re.compile(
    r"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    r"|--header(?:(?:[ \t]|\\\r?\n)+|=))"
    r"(?:Set-)?Cookie:[ \t]*)"
    r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+="
    r"(?:\\[^\r\n]|[^ \t\r\n;&|<>()$`\\])*+)",
    re.IGNORECASE | re.MULTILINE,
)

# The on-disk request/response dump sink serializes headers as JSON, so cookies
# also appear as ``"Cookie": "<name=value…>"`` — the bare regex above cannot see
# that shape. A ``name=value`` pair is required so non-header ``"Cookie"`` values
# are left untouched. JSON-shaped, so applied under the ``code_file`` gate.
_COOKIE_HEADER_JSON_RE = re.compile(
    # Escape-aware single-group value match (see _SECRET_HEADER_JSON_RE): the
    # whole JSON string value of a "Cookie"/"Set-Cookie" key is masked. A single
    # unambiguous group (no internal "=" split) avoids superlinear backtracking
    # on malformed/unterminated JSON. A JSON key literally named Cookie is a
    # strong-enough header signal that the "name=value" requirement is dropped.
    r'("(?:Set-)?Cookie"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])*+)(")',
    re.IGNORECASE,
)

_COOKIE_HEADER_JSON_UNTERMINATED_RE = re.compile(
    r'("(?:Set-)?Cookie"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])*+(?:\\)?)(?=\r?\n|\Z)',
    re.IGNORECASE | re.MULTILINE,
)

# A Cookie/Set-Cookie header in the middle of a line (log records, prose dumps) that the
# line/curl/JSON passes above did not see. Every ``name=value`` pair is masked, not only
# the first; ``Set-Cookie:`` also masks a bare 16+ char token (``Set-Cookie: header`` is prose).
# An apostrophe is a cookie-octet (``sid=pre'opaque``) unless it closes a shell word.
_COOKIE_PAIR = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+=(?:\"[^\"\r\n]*\"|(?:[^\s;\\\"'`]|'(?![\s'\"`;&|<>()]|$))*)"
_COOKIE_HEADER_INLINE_RE = re.compile(
    rf"(\b(?P<set>Set-)?Cookie:[ \t]*)"
    rf"(?:{_COOKIE_PAIR}(?:;[ \t]*{_COOKIE_PAIR})*|(?(set)[^\s\\\"';&|<>()$`*=]{{16,}}+(?![^\s;])|(?!)))",
    re.IGNORECASE,
)


_MASKED_VALUE_RE = re.compile(r"(?:\*{3}|«redacted(?::[^»\s]*|-secret)»|\[REDACTED\])(?:\s|$)")


def _redact_inline_secret_header(m: re.Match) -> str:
    """Mask an inline header token without stealing an empty curl header's URL."""
    before = m.string[max(0, m.start() - 32):m.start()]
    if re.search(r"(?:-H|--header)(?:[ \t]*|=)[\"']?$", before, re.IGNORECASE):
        return m.group(0)
    if is_reference_value(m.group(2)) or _reference_at(m.string, m.start(2)):
        return m.group(0)
    return m.group(1) + "***"


def _redact_header_line_value(m: re.Match) -> str:
    """Mask a header line unless it is the continued argument of curl -H."""
    line_start = m.string.rfind("\n", 0, m.start()) + 1
    if line_start:
        previous_start = m.string.rfind("\n", 0, line_start - 1) + 1
        previous = m.string[previous_start:line_start - 1].rstrip("\r")
        if previous.rstrip().endswith("\\") and re.search(
            r"(?:^|[ \t])(?:-H|--header)(?:[ \t]+|=).*\\[ \t]*$",
            previous,
            re.IGNORECASE,
        ):
            return m.group(0)
    # An earlier pass already masked the value: what follows the marker is prose, and
    # re-masking it would make the redactor non-idempotent (``x-api-key: *** see docs``).
    if _MASKED_VALUE_RE.match(m.group(2)):
        return m.group(0)
    # A Cookie line's ``name=value`` list never fullmatches a reference.
    if is_reference_value(m.group(2)):
        return m.group(0)
    return m.group(1) + "***"


def _mask_quoted_header_value(m: re.Match) -> str:
    if is_reference_value(m.group(3)):
        return m.group(0)
    return m.group(1) + m.group(2) + "***" + m.group(4)


def _mask_unquoted_curl_header_value(m: re.Match) -> str:
    if is_reference_value(m.group(2)):
        return m.group(0)
    return m.group(1) + "***"


def redact_header_credentials(text: str, folded: FoldedText | None = None) -> str:
    """Mask secret-header and cookie-header values in raw, curl and inline forms; the JSON
    forms run with the assignment passes in agent/redact.py."""
    folded = folded or FoldedText()
    if folded.contains(text, SECRET_HEADER_LITERALS):
        text = _SECRET_HEADER_LINE_RE.sub(_redact_header_line_value, text)
        if folded.contains(text, CURL_HEADER_LITERALS):
            for pattern in (_SECRET_HEADER_DOUBLE_QUOTED_RE, _SECRET_HEADER_SINGLE_QUOTED_RE):
                text = pattern.sub(_mask_quoted_header_value, text)
            text = _SECRET_HEADER_UNQUOTED_CURL_RE.sub(_mask_unquoted_curl_header_value, text)
        text = _SECRET_HEADER_INLINE_RE.sub(_redact_inline_secret_header, text)

    # Cookie: / Set-Cookie: header values (session/auth/CSRF tokens), whole payload masked.
    # Not gated on ``code_file``: terminal output from ``curl -i`` is scrubbed with
    # code_file=True, and a raw ``Cookie: name=value`` line is a credential wherever it
    # appears, like the secret headers above. The JSON-fixture exemption lives in the
    # assignment passes. IGNORECASE is the filter, so ``CoOkie:`` cannot slip past.
    if not folded.contains(text, ("cookie:",)):
        return text
    text = _COOKIE_HEADER_LINE_RE.sub(_redact_header_line_value, text)
    if folded.contains(text, CURL_HEADER_LITERALS):
        for pattern in (_COOKIE_HEADER_DOUBLE_QUOTED_RE, _COOKIE_HEADER_SINGLE_QUOTED_RE):
            text = pattern.sub(lambda m: m.group(1) + m.group(2) + "***" + m.group(4), text)
        text = _COOKIE_HEADER_UNQUOTED_CURL_RE.sub(lambda m: m.group(1) + "***", text)
    return _COOKIE_HEADER_INLINE_RE.sub(lambda m: m.group(1) + "***", text)


# Cookie credentials are bearer credentials, but ``cookie`` stays out of the shared
# secret-keyword set (``cookie_policy: strict``, ``cookies enabled`` are prose). The
# assignment form needs a key that IS ``cookie`` or ends in ``_cookie``; ``mycookiejar=1``,
# ``cookie_policy=x`` and URL query params (``?cookie=``) never match.
_COOKIE_ASSIGN_RE = re.compile(
    r"(?<![\w?&])((?:[A-Za-z0-9]+_)*+cookie\s*=(?!=)\s*)"
    # A joined ``"…"`` piece holds no JSON punctuation, so a JSON string's closing quote never
    # starts one. A bare value ends at its own boundary: quotes, ``,``, whitespace, and a ``;`` /
    # ``&`` that is not followed by another cookie pair / value character.
    r"(?:(?P<q>[\"'])(?P<quoted>(?:(?!(?P=q))[^\\\r\n]|\\.)*+)(?P=q)"
    r"(?P<tail>(?:\\.|'[^'\r\n]*+'|\"[^\"\s\\,:{}\[\]]*+\"|[^\s\"'\\;&|<>(),]++)*+)"
    r"|(?P<bare>(?:[^\s\"'`\\;,&|<>()]|&(?![&\s]|$)|;(?=[!#$%'*+\-.^_|~0-9A-Za-z]+=))++))",
    re.IGNORECASE,
)


def cookie_value_is_credential(value: str, *, qualified: bool = False) -> bool:
    """A bare ``cookie`` key is weak, so the value shape decides as it does for ``token=``:
    a ``name=value`` pair is a cookie payload; ``getCookie()``, ``None``, ``$(cat jar)`` and
    ``chocolate`` are code or prose, while an opaque token is masked. A qualified
    ``SESSION_COOKIE`` is as strong as ``SESSION_TOKEN`` and masks any literal value."""
    from agent.redact import _should_redact_assignment
    if value.startswith("«redacted"):
        return False
    key = "session_token" if qualified else "cookie"
    return ("=" in value and not value.startswith("$")) or _should_redact_assignment(key, value, check_keyword=False)


def json_header_value_is_credential(key: str, value: str) -> bool:
    """Gate for a JSON ``"<header>": "<value>"`` field: cookie fields follow the cookie value
    shape; an API-key header masks every value but a whole ``${API_KEY}`` / env-lookup
    placeholder (no path exemption: ``/abc…`` is a valid key shape)."""
    from agent.redact import _ENV_LOOKUP_VALUE_RE, _SHELL_VAR_REF
    if "cookie" in key.lower():
        return cookie_value_is_credential(value)
    # An earlier pass's marker keeps its vendor label (``«redacted:ghp_…»``), as main's field pass does.
    return not (value == "***" or value.startswith("«redacted") or _ENV_LOOKUP_VALUE_RE.match(value)
                or re.fullmatch(_SHELL_VAR_REF, value))


def _redact_cookie_assignment(m: "re.Match[str]", mask) -> str:
    """Mask a ``cookie=`` value; a lone quoted value keeps its quotes, and a shell word joining
    quoted and bare parts (``'sid='\\''opaque'``) is masked as one word."""
    joined = m.group("q") is None or m.group("tail")
    value = m.group(0)[len(m.group(1)):] if joined else m.group("quoted")
    if not cookie_value_is_credential(value, qualified="_" in m.group(1)):
        return m.group(0)
    q = "" if joined else m.group("q")
    return f"{m.group(1)}{q}{mask(value)}{q}"


def redact_cookie_assignments(text: str, mask) -> str:
    """``cookie=`` / ``*_COOKIE=`` assignment values (an ``=`` gated assignment pass in
    agent/redact.py)."""
    return _COOKIE_ASSIGN_RE.sub(lambda m: _redact_cookie_assignment(m, mask), text)
