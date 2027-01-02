"""Authorization credentials written as a quoted value.

A JSON request dump (``"Authorization": "Token …"``), a HAR/Postman header object (``name``/``key``
and ``value`` fields in any order), the same escaped inside a JSON string, and a JS/YAML literal
(``Authorization: "Basic …"``). The raw-header rule in agent/redact_headers.py stops at the quote.

Strings are read escape-aware at their own nesting depth, so an escaped quote never ends a value.
Each scan is linear: a backslash run is entered once and an object is walked once.
"""

import base64
import binascii
import re
from itertools import pairwise

_NAME_RE = re.compile(r"(?<![\w-])(?:Proxy-)?Authorization(?![\w-])", re.IGNORECASE)
_GAP = r"(?:\s|\\+[nrt])*+"  # whitespace, also as a pretty-printed dump inside a JSON string spells it
_COLON_RE = re.compile(rf"{_GAP}:{_GAP}")
_COMMA_RE = re.compile(rf"{_GAP},{_GAP}")
_ARRAY_RE = re.compile(rf"\[{_GAP}")
_PAIR_NAME_RE = re.compile(rf"([\"'])(?:name|key)(\\*+)\1{_GAP}:{_GAP}\Z", re.IGNORECASE)
_OPEN_RE = re.compile(r"(\\*+)([\"'])")
_QUOTE = r"(?<!\\)(\\*+)([\"'])"
_TOKEN_RE = re.compile(_QUOTE + r"|[{}]")
_STOP_RE = re.compile(_QUOTE + r"|[\r\n]")
_PAIR_NAME_KEYS = frozenset({"name", "key"})

_SCHEME_RE = re.compile(r"[A-Za-z][\w.+-]*\s+(?=\S)")
_KNOWN_SCHEMES = frozenset({
    "bearer", "basic", "bot", "token", "digest", "negotiate", "ntlm", "oauth", "apikey", "hawk", "aws4-hmac-sha256"})
_WORD_SPLIT_RE = re.compile(r"[\s,;\"'\\]+")

# ``"Bearer " + "<token>"`` (#180714): the scheme word and the token are two separate strings, so
# the quoted value after the header name holds no credential and the next string is never seen.
# ``***`` is the already-masked scheme word the Python repr pass leaves behind
# (``{'Authorization': '***' + '<token>'}``).
_SCHEME_LITERAL_RE = re.compile(
    r"(?:(?:bearer|basic|bot|token|digest|negotiate|ntlm|oauth|apikey|hawk)[ \t]*"
    r"(?:(?:%(?:\([A-Za-z_]\w*\))?[sdr]|\{[A-Za-z_0-9]*\})[ \t]*)?|\*{3})",
    re.IGNORECASE,
)
# A plain scheme word that continues into a separate literal: ``"Bearer "`` before ``+`` or an
# f-string replacement field, ``"Bearer"`` as a ``join`` item. A format placeholder belongs to the
# ``+``/``%``/``.format(`` shape only, so it is not part of this one.
_PLAIN_SCHEME_RE = re.compile(
    r"(?:bearer|basic|bot|token|digest|negotiate|ntlm|oauth|apikey|hawk)[ \t]*", re.IGNORECASE)
# A separator between the header name and its first value string: ``Name: "value"``,
# ``headers["Name"] = "value"``, ``add_header("Name", "value")``.
_AUTH_SEPARATOR_RE = re.compile(rf"{_GAP}(?::|\]{_GAP}={_GAP}|,){_GAP}")
# Whitespace between the pieces of a literal split over two lines; a ``read_file`` page puts its
# ``11|`` line-number gutter at the start of the second line, between the strings.
_CONTINUATION_GAP = r"(?:\n[ \t]*\d{1,7}\||\s|\\+[nrt])*+"
# What joins the scheme literal to the credential: ``+``, ``%``, ``.format(``, or nothing
# (adjacent string literals).
_CONTINUED_LITERAL_RE = re.compile(
    rf"{_CONTINUATION_GAP}(?:\+{_CONTINUATION_GAP}|%{_CONTINUATION_GAP}"
    rf"|\.{_CONTINUATION_GAP}format{_CONTINUATION_GAP}\({_CONTINUATION_GAP})?")
# ``f"Bearer {'<token>'}"``: an f-string whose literal text is a scheme word and whose only
# replacement field is a quoted string literal.
_FSTRING_OPEN_RE = re.compile(r"(?:[fF][rR]?|[rR][fF])(\\*+)([\"'])")
_FIELD_END_RE = re.compile(r"[ \t]*}")
# ``" ".join(["Bearer", "<token>"])``: the separator string, the call, and the bracket after the
# credential item. The separator is whitespace (or the ``***`` a ``' '`` became in a repr mapping).
_JOIN_HEAD_RE = re.compile(rf"\.{_GAP}join{_GAP}\({_GAP}(?P<open>[\[(]){_GAP}")
_JOIN_SEP_RE = re.compile(r"(?:[ \t]*|\*{3})")
_JOIN_COMMA_RE = re.compile(rf"{_CONTINUATION_GAP},{_CONTINUATION_GAP}")
_JOIN_CLOSE_RE = re.compile(rf"{_GAP},?{_GAP}([\]\)])")
# An identifier or sample with a short number: ``oauth2ClientCredentials``, ``test-token-123``. A short acronym
# counts in front of a capitalized word: ``OpenIDConnect``, ``HTTPBearerAuth``, ``HmacSHA256Signature``.
_IDENTIFIER_RE = re.compile(
    r"(?!.*[a-z]{15})(?:[A-Z]?[a-z]{3,}+\d?|OAuth\d?|(?:Api|Key|Id)(?![a-z])|X509|[A-Z]{2,5}\d{0,3}(?=[A-Z][a-z]{2})"
    r"|[vV]\d{1,3}|[-_.](?:\d{1,4}(?![a-zA-Z\d]))?)++")
# ``\/`` and ``\u003d``: how some JSON encoders spell characters of a token.
_ESCAPE_RE = re.compile(r"(?<!\\)\\++(?:u([0-9a-fA-F]{4})|/)")
# Sample or prose words, not a credential: ``YOUR_API_KEY``, ``my-test-token``.
_PLAIN_WORDS_RE = re.compile(r"(?:[a-z]{1,14}(?:[-_.][a-z]{1,14})*+|[A-Z]{1,14}(?:[-_.][A-Z]{1,14})*+)")


def _quote_kind(run: int, depth: int) -> str:
    """A quote behind *run* backslashes, seen from a string opened behind *depth*: the string's own
    ``delimiter``, an ``escaped`` quote inside it, or the end of the text the string is ``outer`` to."""
    if run < depth:
        return "outer"
    pairs, rest = divmod(run - depth, depth + 1)
    return "delimiter" if not rest and pairs % 2 == 0 else "escaped"


def _string_end(text: str, start: int, depth: int, quote: str) -> int:
    """Where the string whose content begins at *start* ends; a cut-off one ends with its line."""
    for m in _STOP_RE.finditer(text, start):
        if not m.group(2):
            return m.start()
        if m.group(2) == quote and (kind := _quote_kind(len(m.group(1)), depth)) != "escaped":
            return m.end() - 1 - depth if kind == "delimiter" else m.start()
    return len(text)


def _object_start(text: str, floor: int, pos: int, depth: int, quote: str) -> int:
    """Just past the ``{`` of the object that holds the string opening at *pos*. Without one after *floor*,
    the first place from there on that is outside a string. Read backwards in growing steps, so the cost
    follows the distance to the brace."""
    nested, inside, outside = 0, False, floor
    high, size = pos, 64
    while high > floor:
        low = max(floor, high - size)
        while low > floor and text[low - 1] == "\\":  # a backslash run belongs to the quote behind it
            low -= 1
        for m in reversed(list(_TOKEN_RE.finditer(text, low, high))):
            if m.group(2):
                if m.group(2) == quote:
                    kind = _quote_kind(len(m.group(1)), depth)
                    if kind == "outer":
                        return m.end()
                    if kind == "delimiter":
                        inside, outside = not inside, m.end()
            elif not inside:
                if m.group() == "{" and not nested:
                    return m.end()
                nested += 1 if m.group() == "}" else -1
        high, size = low, size * 2
    return outside if inside else floor


def _object_strings(text: str, start: int, depth: int, quote: str) -> "tuple[list[tuple[int, int]], int]":
    """Content spans of the strings directly in the object that begins at *start*, and its end."""
    spans, nested, pos = [], 0, start
    while m := _TOKEN_RE.search(text, pos):
        pos = m.end()
        if m.group(2):
            if m.group(2) != quote or (kind := _quote_kind(len(m.group(1)), depth)) == "escaped":
                continue
            if kind == "outer":
                return spans, m.start()
            end = _string_end(text, pos, depth, quote)
            if not nested:
                spans.append((m.end(), end))
            pos = min(end + depth + 1, len(text))
        elif m.group() == "}":
            if not nested:
                return spans, m.start()
            nested -= 1
        else:
            nested += 1
    return spans, len(text)


def _is_credential(word: str, is_opaque) -> bool:
    if "://" in word or word[:1] in "$<" or any(c in word for c in "(){}[]") or _PLAIN_WORDS_RE.fullmatch(word) or _IDENTIFIER_RE.fullmatch(word):
        return False
    return is_opaque(word)


def _masked(value: str, mask, is_reference, is_opaque) -> "str | None":
    """*value* with its credential masked and scheme word kept; None when it holds none."""
    scheme = _SCHEME_RE.match(value)
    lead, raw = (scheme.group(), value[scheme.end():]) if scheme else ("", value)
    rest = _ESCAPE_RE.sub(lambda m: chr(int(m[1], 16)) if m[1] else "/", raw)
    if is_reference(rest):
        return None
    words = [word for word in _WORD_SPLIT_RE.split(rest) if word]
    if len(words) == 1 and words[0] == rest:
        if not _is_marked(rest) and (_is_credential(rest, is_opaque) or lead.strip().lower() == "basic" and _is_basic_pair(rest)):
            return lead + (mask(rest) if rest == raw else "***")
        return None
    # Several parameters (``Digest username=…, response=…``): partial masks could split an escape.
    if lead.strip().lower() in _KNOWN_SCHEMES and any(
            _is_credential(p, is_opaque) for p in map(_parameter_value, words) if not _is_marked(p)):
        return lead + "***"
    return None


def _is_marked(word: str) -> bool:
    return "***" in word or "..." in word or "«redacted" in word


def _parameter_value(word: str) -> str:
    """``response=6629…`` is judged by its value; base64 padding is not a separator."""
    value = word.partition("=")[2]
    return value if value.strip("=") else word


def _is_basic_pair(value: str) -> bool:
    try:
        return b":" in base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False


def _value_spans(text: str, pos: int, depth: "int | None") -> "list[tuple[int, int]]":
    """Content spans of the string at *pos*, or of each string in the array there. *depth*: the quoted key's own."""
    spans: list[tuple[int, int]] = []
    array = _ARRAY_RE.match(text, pos)
    pos = array.end() if array else pos
    while (opening := _OPEN_RE.match(text, pos)) and depth in (None, len(opening.group(1))):
        run = len(opening.group(1))
        end = _string_end(text, opening.end(), run, opening.group(2))
        spans.append((opening.end(), end))
        comma = _COMMA_RE.match(text, end + run + 1) if array else None
        if not comma:
            break
        pos = comma.end()
    return spans


def _split_literal_spans(text: str, pos: int, depth: "int | None") -> "list[tuple[int, int, str]]":
    """``(start, end, scheme)`` of the credential string when a header's quoted value is an auth scheme
    literal composed with the next quoted string (``"Bearer " + "<token>"``, ``"Bearer %s" % "<token>"``,
    ``"Bearer {}".format("<token>")``, ``"Bearer " "<token>"``), an f-string whose literal text is the
    scheme and whose field is a quoted string (``f"Bearer {'<token>'}"``), or a ``join`` of the two
    (``" ".join(["Bearer", "<token>"])``). The scheme is kept so the Basic ``user:password`` shape,
    which the single-string path recognizes by its scheme word, still masks. Empty otherwise."""
    for finder in (_concatenated_spans, _fstring_spans, _join_spans):
        if spans := finder(text, pos, depth):
            return spans
    return []


def _concatenated_spans(text: str, pos: int, depth: "int | None") -> "list[tuple[int, int, str]]":
    """``"Bearer " + "<token>"``, ``"Bearer %s" % "<token>"``, ``"Bearer {}".format("<token>")``,
    ``"Bearer " "<token>"``, also across lines and a ``read_file`` ``N|`` gutter between them."""
    opening = _OPEN_RE.match(text, pos)
    if not opening or depth not in (None, len(opening.group(1))):
        return []
    run = len(opening.group(1))
    end = _string_end(text, opening.end(), run, opening.group(2))
    scheme = text[opening.end():end]
    if not _SCHEME_LITERAL_RE.fullmatch(scheme):
        return []
    joined = _CONTINUED_LITERAL_RE.match(text, end + run + 1)
    opened = _OPEN_RE.match(text, joined.end()) if joined else None
    if not opened or depth not in (None, len(opened.group(1))):
        return []
    next_run = len(opened.group(1))
    next_end = _string_end(text, opened.end(), next_run, opened.group(2))
    return [(opened.end(), next_end, scheme)]


def _fstring_spans(text: str, pos: int, depth: "int | None") -> "list[tuple[int, int, str]]":
    """``f"Bearer {'<token>'}"``: the literal text is the scheme word and the only replacement field
    is a quoted string literal. A field that names a variable (``f"Bearer {tok}"``) holds no literal
    and stays readable. Empty otherwise."""
    opening = _FSTRING_OPEN_RE.match(text, pos)
    if not opening or depth not in (None, len(opening.group(1))):
        return []
    run, quote = len(opening.group(1)), opening.group(2)
    start = opening.end()
    field = start
    while field < len(text) and text[field] not in "{}\r\n\\" and text[field] != quote:
        field += 1
    scheme = text[start:field]
    if (field >= len(text) or text[field] != "{" or not _PLAIN_SCHEME_RE.fullmatch(scheme)
            or scheme == scheme.rstrip()):
        return []
    inner = _OPEN_RE.match(text, field + 1)
    if not inner:
        return []
    inner_run = len(inner.group(1))
    inner_end = _string_end(text, inner.end(), inner_run, inner.group(2))
    close_field = _FIELD_END_RE.match(text, inner_end + inner_run + 1)
    if not close_field:
        return []
    closing = _OPEN_RE.match(text, close_field.end())
    if not closing or closing.group(2) != quote or len(closing.group(1)) != run:
        return []
    return [(inner.end(), inner_end, scheme)]


def _join_spans(text: str, pos: int, depth: "int | None") -> "list[tuple[int, int, str]]":
    """``" ".join(["Bearer", "<token>"])`` (also a tuple, and the ``***`` the Python repr pass leaves
    for a masked ``' '`` separator). The separator must be whitespace, so ``",".join(["Bearer",
    "<token>"])`` is not read as one; the scheme item must end with that separator, so a bare
    ``"".join(["Bearer", "<token>"])`` is not."""
    opening = _OPEN_RE.match(text, pos)
    if not opening or depth not in (None, len(opening.group(1))):
        return []
    run = len(opening.group(1))
    end = _string_end(text, opening.end(), run, opening.group(2))
    sep = text[opening.end():end]
    if not _JOIN_SEP_RE.fullmatch(sep):
        return []
    head = _JOIN_HEAD_RE.match(text, end + run + 1)
    if not head:
        return []
    first = _OPEN_RE.match(text, head.end())
    if not first or depth not in (None, len(first.group(1))):
        return []
    first_run = len(first.group(1))
    first_end = _string_end(text, first.end(), first_run, first.group(2))
    scheme = text[first.end():first_end] + (" " if sep == "***" else sep)
    if not _PLAIN_SCHEME_RE.fullmatch(scheme) or scheme == scheme.rstrip():
        return []
    comma = _JOIN_COMMA_RE.match(text, first_end + first_run + 1)
    second = _OPEN_RE.match(text, comma.end()) if comma else None
    if not second or depth not in (None, len(second.group(1))):
        return []
    second_run = len(second.group(1))
    second_end = _string_end(text, second.end(), second_run, second.group(2))
    closer = "]" if head.group("open") == "[" else ")"
    tail = _JOIN_CLOSE_RE.match(text, second_end + second_run + 1)
    return [(second.end(), second_end, scheme)] if tail and tail.group(1) == closer else []


def redact_quoted_authorization(text: str, mask, is_reference, is_opaque) -> str:
    """Mask quoted Authorization values with *mask*; references, samples and prose stay. The value checks
    are the caller's own, passed in so this module never imports the facade back."""
    spans: list[tuple[int, int, str]] = []
    walked: set[tuple[int, int]] = set()  # the strings of the object read last, and its fields
    fields: dict[str, tuple[int, int]] = {}
    # Objects nested in one another are each walked, and a brace can be far back: both bounded for crafted input.
    budget = reach = 8 * len(text)
    floor = 0  # the name before this one, which can sit in a comment string: only the limit once *reach* is spent
    for name in _NAME_RE.finditer(text):
        before = name.start() - 1
        quoted = before >= 0 and text[before] in "\"'"
        depth, after = 0, name.end()
        if quoted:
            while before > depth and text[before - 1 - depth] == "\\":
                depth += 1
            close = _OPEN_RE.match(text, after)
            if not close or close.group(2) != text[before] or len(close.group(1)) != depth:
                continue
            after = close.end()
        if colon := _COLON_RE.match(text, after):
            splits = _split_literal_spans(text, colon.end(), depth if quoted else None)
            spans += splits or [(start, end, "") for start, end in _value_spans(text, colon.end(), depth if quoted else None)]
        elif (quoted and budget > 0 and (key := _PAIR_NAME_RE.search(text[max(0, before - depth - 64):before - depth]))
                and key.group(1) == text[before] and len(key.group(2)) == depth):
            if name.span() not in walked:
                start = _object_start(text, 0 if reach > 0 else floor, before - depth, depth, text[before])
                reach -= before - start
                strings, end = _object_strings(text, start, depth, text[before])
                budget -= end - start
                walked = set(strings)
                fields = {text[a:b].lower(): value for (a, b), value in pairwise(strings)
                          if (m := _COLON_RE.match(text, b + depth + 1)) and m.end() == value[0] - depth - 1}
            if any(fields.get(key) == name.span() for key in _PAIR_NAME_KEYS) and "value" in fields:
                value = fields["value"]
                spans.append((value[0], value[1], ""))
        elif sep := _AUTH_SEPARATOR_RE.match(text, after):
            values = _value_spans(text, sep.end(), depth if quoted else None)
            if "," in sep.group():  # a list of header names has this shape too
                values = [(start, end) for start, end in values if (m := _SCHEME_RE.match(text, start, end))
                          and m.group().strip().lower() in _KNOWN_SCHEMES]
            splits = _split_literal_spans(text, sep.end(), depth if quoted else None)
            spans += splits or [(start, end, "") for start, end in values]
        floor = name.end()
    out, pos = [], 0
    for start, end, scheme in sorted(set(spans)):
        if start >= pos and (masked := _masked_split_token(text[start:end], scheme, mask, is_reference, is_opaque)) is not None:
            out += [text[pos:start], masked]
            pos = end
    return "".join(out) + text[pos:] if out else text


def _masked_split_token(value: str, scheme: str, mask, is_reference, is_opaque) -> "str | None":
    """The credential part of a split auth literal, masked; the scheme literal stays written.
    ``***`` is a scheme word an earlier pass already masked (the Python repr pass), so the
    string beside it is the credential itself."""
    masked = _masked(value, mask, is_reference, is_opaque)
    if masked is not None:
        return masked
    # A Basic ``user:password`` pair can be shorter than the generic opaque floor; the scheme
    # word is what lets the single-string rule recognize it, and the pair shape is the proof.
    # ``***`` stands for whichever scheme word the repr pass masked, so it counts for both.
    if scheme.strip().lower() in ("basic", "***") and not _is_marked(value) and _is_basic_pair(value) and not is_reference(value):
        return mask(value)
    return None
