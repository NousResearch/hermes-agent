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
    _mask_token,
    _redact_enabled,
    contains_secret_prefix,
    redact_sensitive_text,
)
from agent.redaction.gates import FoldedText
from agent.redaction.vault_unseal import mask_unseal_keys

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
_JSON_START_RE = re.compile(r"\s*[{\[\"]")
# Neighbouring strings of one list; the name of an object's next field is not one of them.
_JSON_STRINGS_RE = re.compile(rf"{_JSON_STRING}(?:\s*,\s*{_JSON_STRING}(?!\s*:))*+")
_KEY_WORD_RE = re.compile("PRIVATE|KEY")  # one of the two is whole when a marker is split over two strings
_KEY_ARMOR_RE = re.compile(r"-----(BEGIN|END)[A-Z ]*PRIVATE KEY(?: BLOCK)?-----")
# A full line of a key's base64: 40 or more characters with a digit and six capitals. Few capitals: a path. Pure
# hex: a digest.
_KEY_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])(?=(?:[a-z0-9+/=]*+[A-Z]){6})(?=[A-Za-z+/=]*+[0-9])(?![0-9A-Fa-f]++(?![G-Zg-z+/=]))"
    r"[A-Za-z0-9+/=]{40,}+")
# One line of a key as a file, a search hit, a quote, a diff or source code shows it: a line number or a quote mark,
# the base64, a closing quote. A key's header and a blank line count, with no base64.
_KEY_LINE_RE = re.compile(
    r"\s*+(?:(?:[\w./-]+[:-])?\d{1,7}(?:[ \t]*+[|:)-]|\s))?(?:[\s>|#*\"'`-]|\+(?![A-Za-z0-9+/]))*+"
    r"(?:(?P<base64>[A-Za-z0-9+/=]*+)(?:\\[nrt])*+[\"'`]?[\s,;+\\]*+"
    r"|\+?(?:Proc-Type|DEK-Info|Version|Comment|Hash|Charset):.*)", re.DOTALL)
_LINE_RE = re.compile(r"[^\r\n]*+(?:\r\n|\r|\n)|[^\r\n]++")
_KEY_LINE_WIDTHS = (64, 70, 76)  # PEM, OpenSSH, PGP
_KEY_LINE_MASK = "[REDACTED PRIVATE KEY]"
# A row of an option table, as opposed to a command: the flag comes first, or right after its short form, an
# empty cell or a number, and its neighbour is a name or a type.
_OPTION_ROW_START_RE = re.compile(r'\[\s*(?:(?:"(?:-[A-Za-z])?"|null|\d+)\s*,\s*)?\Z')
_PLAIN_WORDS_RE = re.compile(r'"[A-Z]?[a-z]+(?:[_-][a-z]+)*(?:\[\])?"')
# The same inside one text: a flag at the start of a line with its aligned help sentence, and a declaration that
# names its parameter (``@click.option("--token", "access_token")``).
_DOCUMENTED_FLAG_RE = re.compile(
    r"(?m:^)[ \t]*+(?:-\w,?[ \t]++)?--[a-z][a-z-]*+(?=[ \t]{2,}[A-Za-z]+ [A-Za-z]+\b)"
    r"|\(\s*+(?:([\"'])-\w\1,\s*+)?([\"'])--[a-z][a-z-]*+(?=\2,\s*\2[a-z]+(?:_[a-z]+){0,2}\2\s*[,)])")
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
        if text[start] == '"' and (pos or text[end:].strip()):
            break  # a text that opens with a quotation, not one JSON string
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
            seen[raw] = raw if masked == value else _spell(masked, raw)
        return seen[raw]

    # The rules that look across strings check the setting here; the redactor does it for a single string.
    if _KEY_WORD_RE.search(document) and _redact_enabled():
        document = _JSON_STRINGS_RE.sub(_mask_key_lines, document)
    # An unseal key is known only by its field's name, which is another string.
    if _redact_enabled():
        document = mask_unseal_keys(document, FoldedText(), _mask_token)
    masked = _JSON_STRING_RE.sub(mask_string, document)
    # An argument list keeps a flag and its value in two strings, so only the document shows the pair.
    return _CLI_SECRET_ARGV_RE.sub(_mask_argument, masked) if '"-' in masked and _redact_enabled() else masked


def _spell(value: str, raw: str) -> str:
    """``value`` as a JSON string in place of ``raw``. Half of a surrogate pair can only be written as an escape:
    raw, it is no valid UTF-8."""
    return json.dumps(value, ensure_ascii=raw.isascii() or _SURROGATE_RE.search(value) is not None)


def _mask_key_lines(match: re.Match[str]) -> str:
    """A list of strings with the body of a private key that is spread over them masked. The strings are read as
    one text: an item can hold one line of the key or several."""
    if not _KEY_WORD_RE.search(match.group()):
        return match.group()
    items = [_LINE_RE.findall(json.loads(raw)) or [""] for raw in _JSON_STRING_RE.findall(match.group())]
    # Where a line can be split over two items: the edges of an item of several lines.
    edges: set[int] = set()
    lines: list[str] = []
    for item in items:
        if len(item) > 1:
            edges |= {len(lines), len(lines) + len(item) - 1}
        lines += item
    body = _key_body(lines, edges)
    rest, position = iter(items), itertools.count()

    def mask_item(string: re.Match[str]) -> str:
        item = next(rest)
        hits = [next(position) in body for _ in item]
        if not any(hits):
            return string.group()
        masked = _KEY_LINE_MASK if all(hits) else "".join(
            _KEY_LINE_MASK + line[len(line.rstrip("\r\n")):] if hit else line for hit, line in zip(hits, item))
        return _spell(masked, string.group())

    return _JSON_STRING_RE.sub(mask_item, match.group())


def _key_body(lines: list[str], edges: set[int]) -> set[int]:
    """The positions of a key's lines: between a BEGIN and an END line or, in a list that was cut and has only one
    of the two, next to it."""
    # The two halves of a split line count as the whole line: a marker, or a line of a key by its width. A word after
    # a full line is no half.
    whole_lines = list(lines)
    for left in {left for at in edges for left in (at - 1, at) if 0 <= left < len(lines) - 1}:
        whole = lines[left] + lines[left + 1]
        if not lines[left].endswith(("\r", "\n")) and (
                len(whole.strip()) in _KEY_LINE_WIDTHS or not _KEY_ARMOR_RE.search(lines[left])
                and not _KEY_ARMOR_RE.search(lines[left + 1]) and _KEY_ARMOR_RE.search(whole)):
            whole_lines[left] = whole_lines[left + 1] = whole
    # The base64 of each line; None for a line that is no part of a key.
    base64 = [found["base64"] or "" if (found := _KEY_LINE_RE.fullmatch(line)) else None for line in whole_lines]
    body: set[int] = set()
    begin: int | None = None
    for at, line in enumerate(whole_lines):
        for kind in _KEY_ARMOR_RE.findall(line):
            body.update(_run_next_to(base64, edges, at, 1 if kind == "BEGIN" else -1))
            if kind == "END" and begin is not None:
                body.update(_whole_key_body(lines, base64, begin, at))
            begin = at if kind == "BEGIN" else None
    return body


def _whole_key_body(lines: list[str], base64: list[str | None], begin: int, end: int) -> list[int]:
    """Everything between the two markers if it reads as one key: with a full line, or with shorter lines of one
    width. Two search hits or source code can quote the markers too: there only a line about as wide as a key's
    counts."""
    between = range(begin + 1, end)
    runs = [run for at in between if (run := base64[at]) is not None]
    if len(runs) == len(between):
        widths = {len(run) for run in [run for run in runs if run][:-1]}
        if any(map(_KEY_RUN_RE.fullmatch, runs)) or (
                len(widths) == 1 and min(widths) >= 16 and _KEY_RUN_RE.search("".join(runs))):
            return list(between)
    return [at for at in between if (wide := _KEY_RUN_RE.search(lines[at])) and len(wide.group()) >= 60]


def _run_next_to(base64: list[str | None], edges: set[int], armor: int, step: int) -> range:
    """The full key lines next to a marker, with the headers, blank lines and split lines between them."""
    last, at, previous = armor, armor + step, ""
    while 0 <= at < len(base64) and (run := base64[at]) is not None:
        if _KEY_RUN_RE.fullmatch(run) or at in edges and last != armor and (len(run) >= 16 or run.endswith("=")):
            last = at
        elif run and at not in edges and at != armor - 1 and not (at == armor - 2 and previous.startswith("=")):
            break  # before END stand the short last line and a PGP checksum (``=AbCd``)
        at, previous = at + step, run
    return range(armor + 1, last + 1) if step > 0 else range(last, armor)


def _mask_argument(match: re.Match[str]) -> str:
    value = match.group("value")
    # ``docker login`` in one list and ``-p`` in an object further on are not one command.
    crosses_object = re.search(r"[{}]", _JSON_STRING_RE.sub("", match.group("flag"))) is not None
    # Only the text just before the flag is looked at, so a long list stays linear.
    option_row = match.group("flag").startswith('"-') and _OPTION_ROW_START_RE.search(
        match.string[max(0, match.start() - 400):match.start()])
    if value[0] != '"' or crosses_object or option_row and _PLAIN_WORDS_RE.fullmatch(value):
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
    if "--" in held and _MARK not in text:
        held = _DOCUMENTED_FLAG_RE.sub(hold, held)
    masked = _redact(held)
    if "\\" in masked:
        masked = _ESCAPED_BREAK_WORD_RE.sub(mask_word, masked)
    return _MARKED_RE.sub(lambda match: kept[int(match.group(1))], masked) if kept else masked


def _redact(text: str) -> str:
    return redact_sensitive_text(text, code_file=True, keep_phone_numbers=True)
