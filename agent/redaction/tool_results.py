"""Mask known key formats in the result of a tool that does not mask its own output.

Terminal, file and code tools run the redactor on what they return. An MCP server's tool, a web or
browser tool and a plugin's tool hand back text no redactor has seen, so ``mask_key_shapes`` gives it the
rules of a source-file read: key prefixes, private keys, auth headers, JWTs and the password of a
connection string or a URL login are masked, while the ``NAME=value`` lines and JSON fields of ordinary data stay.

Two things these results carry as data are kept. Phone numbers: contact, calendar and messaging servers
return them as the answer that was asked for. And a lone base64 JSON object (``eyJ…`` with no second
part): servers hand out page cursors in that form and expect them back unchanged, and it is not a usable
token without the parts after the dot. A JWT with a payload or a signature is still masked whole.

Most of these results are JSON. The redactor's rules are written for plain text: on serialized JSON they miss
a key behind an escaped line break and read past the end of a string. So each string is masked as the text it
stands for, and everything else in the document stays byte for byte as the tool wrote it.
"""

from __future__ import annotations

import itertools
import json
import re

from agent.redact import (
    _CLI_SECRET_ARGV_RE,
    _mask_flag_value,
    _redact_enabled,
    contains_secret_prefix,
    redact_sensitive_text,
)

# ``eyJ…`` that is neither a later part of a dotted token or of a vendor key (``glc_eyJ…``) nor followed by a
# second part. One after ``=`` counts: next links and ``NAME=value`` lines carry cursors that way. So does one
# after ``%3D`` or, in JSON that was cut and no longer parses, after an escaped line break.
_LONE_BASE64_JSON_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.-])|(?<=\\[nrtbf])|(?<=%3[Dd]))"
    r"eyJ[A-Za-z0-9_-]{10,}+(?!={0,2}\.[A-Za-z0-9_=-]{4})")
# Stands in for a kept value while the redactor runs. Plain letters, so a pass that masks whatever follows a
# name (``Authorization: Bearer …``) masks the stand-in too and that value stays masked.
_MARK = "qHELDq"
_MARKED_RE = re.compile(f"{_MARK}(\\d+){_MARK}")
# The word after an escaped line break: the escape's letter stands in front of it, which hides a key prefix.
_ESCAPED_BREAK_WORD_RE = re.compile(r"(\\[nrtbf])([A-Za-z0-9][A-Za-z0-9_./+=~-]{9,}+)")
_JSON_STRING = r'"(?:[^"\\]|\\.)*+"'
_JSON_STRING_RE = re.compile(_JSON_STRING)
_JSON_START_RE = re.compile(r"\s*[{\[]")
# Neighbouring strings of one list; the name of an object's next field is not one of them.
_JSON_STRINGS_RE = re.compile(rf"{_JSON_STRING}(?:\s*,\s*{_JSON_STRING}(?!\s*:))*+")
_KEY_ARMOR_RE = re.compile(r"-----(BEGIN|END)[A-Z ]*PRIVATE KEY(?: BLOCK)?-----")
# A full line of a key's base64: 40 or more characters with a digit and six capitals. Few capitals: a path. Pure
# hex: a digest.
_KEY_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])(?=(?:[a-z0-9+/=]*+[A-Z]){6})(?=[A-Za-z+/=]*+[0-9])(?![0-9A-Fa-f]++(?![G-Zg-z+/=]))"
    r"[A-Za-z0-9+/=]{40,}+")
# What may stand between it and the only armor line of a list that was cut: a header, a blank line or, before END,
# the short last line.
_KEY_HEADER_RE = re.compile(r"(?:(?:Proc-Type|DEK-Info|Version|Comment|Hash|Charset):.*)?")
_KEY_LAST_LINE_RE = re.compile(r"[A-Za-z0-9+/=]{1,39}")
# A flag's neighbour in a list that is a name or a type (an option table), not a value.
_PLAIN_WORDS_RE = re.compile(r'"[a-z]+(?:[_-][a-z]+)*(?:\[\])?"')
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_JSON_DECODER = json.JSONDecoder()


def mask_key_shapes(text: str) -> str:
    """``text`` with known key formats masked, under ``security.redact_secrets``."""
    return _mask(text, _mask_plain)


def _mask(text: str, mask_plain) -> str:
    """The JSON documents ``text`` starts with, masked string by string, and what follows them (a note Hermes
    added, text that is no JSON) with ``mask_plain``."""
    out, pos = [], 0
    while (opening := _JSON_START_RE.match(text, pos)) is not None:
        start = opening.end() - 1
        try:
            _, end = _JSON_DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            break
        out += [text[pos:start], _mask_document(text[start:end])]
        pos = end
    return "".join([*out, mask_plain(text[pos:])])


def _mask_document(document: str) -> str:
    """A valid JSON document with its strings masked. Only a string that changed is written anew, which can spell
    an escape in the rest of that string differently (``\\/`` becomes ``/``)."""
    seen: dict[str, str] = {}

    def mask_string(match: re.Match[str]) -> str:
        raw = match.group()
        if raw not in seen:
            value = json.loads(raw)
            masked = _mask(value, _mask_field)
            # Half of a surrogate pair can only be written as an escape: raw, it is no valid UTF-8.
            ascii_only = raw.isascii() or _SURROGATE_RE.search(masked) is not None
            seen[raw] = raw if masked == value else json.dumps(masked, ensure_ascii=ascii_only)
        return seen[raw]

    # The two rules that look across strings check the setting here; the redactor does it for a single string.
    if "PRIVATE KEY" in document and _redact_enabled():
        document = _JSON_STRINGS_RE.sub(_mask_key_lines, document)
    masked = _JSON_STRING_RE.sub(mask_string, document)
    # An argument list keeps a flag and its value in two strings, so only the document shows the pair.
    return _CLI_SECRET_ARGV_RE.sub(_mask_argument, masked) if '"-' in masked and _redact_enabled() else masked


def _mask_key_lines(match: re.Match[str]) -> str:
    """A list of strings with the body of a private key that is spread over them masked."""
    if "PRIVATE KEY" not in match.group():
        return match.group()
    body = _key_body([json.loads(raw) for raw in _JSON_STRING_RE.findall(match.group())])
    position = itertools.count()
    return _JSON_STRING_RE.sub(
        lambda m: '"[REDACTED PRIVATE KEY]"' if next(position) in body else m.group(), match.group())


def _key_body(lines: list[str]) -> set[int]:
    """The positions of a key's lines: between a BEGIN and an END line or, in a list that was cut and has only one
    of the two, next to it."""
    body: set[int] = set()
    begin: int | None = None
    for at, line in enumerate(lines):
        for kind in _KEY_ARMOR_RE.findall(line):
            if kind == "END":
                body.update(_partial_key_body(lines, at, -1) if begin is None else _whole_key_body(lines, begin, at))
                begin = None
            else:
                if begin is not None:
                    body.update(_partial_key_body(lines, begin, 1))
                begin = at
    if begin is not None:
        body.update(_partial_key_body(lines, begin, 1))
    return body


def _whole_key_body(lines: list[str], begin: int, end: int) -> list[int]:
    """Every line but prose, if one of them holds a key line: two search hits can quote the markers too."""
    between = range(begin + 1, end)
    text = {at for at in between if _KEY_RUN_RE.search(lines[at])}
    return [at for at in between if at in text or " " not in lines[at].strip()] if text else []


def _partial_key_body(lines: list[str], armor: int, step: int) -> range:
    last, at = armor, armor + step
    while 0 <= at < len(lines):
        line = lines[at].strip()
        if _KEY_RUN_RE.fullmatch(line):
            last = at
        elif not (_KEY_HEADER_RE.fullmatch(line) or at == armor - 1 and _KEY_LAST_LINE_RE.fullmatch(line)):
            break
        at += step
    return range(armor + 1, last + 1) if step > 0 else range(last, armor)


def _mask_argument(match: re.Match[str]) -> str:
    value = match.group("value")
    # ``docker login`` in one list and ``-p`` in an object further on are not one command.
    crosses_object = re.search(r"[{}]", _JSON_STRING_RE.sub("", match.group("flag"))) is not None
    if value[0] != '"' or crosses_object or _PLAIN_WORDS_RE.fullmatch(value):
        return match.group()
    return _mask_flag_value(match, lambda _value: '"***"')


def _mask_field(value: str) -> str:
    """One string of a document. The line end keeps ``a=1&token=x`` from being read as a whole form body, which
    is a rule for a text that is nothing else."""
    return _mask_plain(value + "\n").removesuffix("\n") if value else value


def _mask_plain(text: str) -> str:
    kept: list[str] = []

    def hold(match: re.Match[str]) -> str:
        kept.append(match.group())
        return f"{_MARK}{len(kept) - 1}{_MARK}"

    def mask_word(match: re.Match[str]) -> str:
        word = match.group(2)
        return match.group(1) + (_redact(word) if contains_secret_prefix(word) else word)

    # A text that already holds the stand-in is masked whole: a kept value could not be told apart.
    held = _LONE_BASE64_JSON_RE.sub(hold, text) if "eyJ" in text and _MARK not in text else text
    masked = _redact(held)
    if "\\" in masked:
        masked = _ESCAPED_BREAK_WORD_RE.sub(mask_word, masked)
    return _MARKED_RE.sub(lambda match: kept[int(match.group(1))], masked) if kept else masked


def _redact(text: str) -> str:
    return redact_sensitive_text(text, code_file=True, keep_phone_numbers=True)
