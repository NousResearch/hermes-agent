"""Edit dotenv assignments without interpreting opaque lines or expanding variables."""

import codecs
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum, auto

from hermes_upgrade import RELEASES

from .textio import Ending, dominant_ending, physical_lines

_KEY = r"[A-Za-z_][A-Za-z_0-9]*"
_HEAD = re.compile(rf"([ \t]*(?:export[ \t]+)?)({_KEY})([ \t]*=[ \t]*)")
_QUOTED = re.compile(
    r'''("(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')([ \t]*(?:#[^\r\n]*)?)(?=[\r\n]|\Z)''')
_NEWLINE = re.compile(r"\r\n|[\r\n]")
_ESC = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}


@dataclass(slots=True)
class _Assignment:
    prefix: str
    key: str
    equals: str
    raw: str
    suffix: str
    end: str

    def render(self) -> str:
        return self.prefix + self.key + self.equals + self.raw + self.suffix + self.end

    def value(self) -> str:
        if self.raw.startswith('"'):
            return re.sub(r"\\(.)", lambda m: _ESC.get(m[1], m[0]), self.raw[1:-1])
        if self.raw.startswith("'"):
            return re.sub(r"\\(['\\])", r"\1", self.raw[1:-1])
        return self.raw


def _parse(line: str) -> _Assignment | str:
    body = line.removesuffix("\n").removesuffix("\r")
    m = _HEAD.match(body)
    if not m:
        return line
    rest = body[m.end():]
    if rest.startswith(('"', "'")):
        q = _QUOTED.fullmatch(rest)
        if not q:
            return line
        raw, suffix = q.groups()
    else:
        comment = re.search(r"(?:^|[ \t]+)#", rest)
        raw = rest[:comment.start() if comment else None].rstrip(" \t")
        suffix = rest[len(raw):]
    return _Assignment(m[1], m[2], m[3], raw, suffix, line[len(body):])


def _quote(value: str, previous: str) -> str:
    if previous.startswith("'") and not any(c in value for c in "\r\n"):
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if previous.startswith('"') or re.search(r'''[\s#"']''', value):
        escapes = {v: "\\" + k for k, v in _ESC.items()}
        return '"' + ''.join(escapes.get(c, c) for c in value) + '"'
    return value


def _validate(key: str) -> None:
    if not re.fullmatch(_KEY, key):
        raise ValueError(f"Invalid dotenv key: {key!r}")


@dataclass(slots=True)
class EnvFile:
    _lines: list[str | _Assignment]

    _bom: str = ''
    _newline: Ending = '\n'

    def render(self) -> str:
        return self._bom + ''.join(line if isinstance(line, str) else line.render() for line in self._lines)

    def _matches(self, key: str) -> list[_Assignment]:
        return [s for s in self._lines if isinstance(s, _Assignment) and s.key == key]

    def keys(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.key for s in self._lines if isinstance(s, _Assignment)))

    def get(self, key: str) -> str | None:
        matches = self._matches(key)
        return matches[-1].value() if matches else None

    def set(self, key: str, value: str) -> None:
        _validate(key)
        if matches := self._matches(key):
            last = matches[-1]
            if last.value() != value:
                last.raw = _quote(value, last.raw)
                if last.suffix.startswith('#'):
                    last.suffix = ' ' + last.suffix
            return
        prev = self.render().removeprefix(self._bom)
        end = self._newline
        if prev and not prev.endswith(('\r', '\n')):
            self._lines.append(end)
        self._lines.append(_Assignment('', key, '=', _quote(value, ''), '', end if not prev or
                                       prev.endswith(('\r', '\n')) else ''))

    def remove(self, key: str) -> bool:
        if not self._matches(key):
            return False
        kept: list[str | _Assignment] = []
        for line in self._lines:
            if isinstance(line, str) or line.key != key:
                kept.append(line)
            elif '#' in line.suffix:
                indent = line.prefix[:len(line.prefix) - len(line.prefix.lstrip())]
                kept.append(indent + line.suffix.lstrip() + line.end)
        self._lines = kept
        return True

    def rename(self, old: str, new: str) -> bool:
        _validate(new)
        if old == new or not (matches := self._matches(old)):
            return False
        if self._matches(new):
            return self.remove(old)
        for line in matches:
            line.key = new
        return True

    def comment_out(self, key: str) -> bool:
        if not self._matches(key):
            return False
        self._lines = [''.join('# ' + line for line in physical_lines(s.render()))
                       if isinstance(s, _Assignment) and s.key == key else s for s in self._lines]
        return True


def parse(text: str) -> EnvFile:
    lines: list[str | _Assignment] = []
    bom = text[:1] if text.startswith("\ufeff") else ""
    text = text.removeprefix(bom)
    start = 0
    while start < len(text):
        head = _HEAD.match(text, start)
        quoted = _QUOTED.match(text, head.end()) if head else None
        newline = _NEWLINE.search(text, quoted.end() if quoted else start)
        end = newline.end() if newline else len(text)
        lines.append(_parse(text[start:end]))
        start = end
    return EnvFile(lines, bom, dominant_ending(text))

def decode_input(data: bytes, *, repair: bool) -> tuple[str, bool]:
    """Return physical input text and whether UTF-16 forces a rewrite; never sanitize it.

    Normalize pass: UTF-8-sig with replacement. Repair pass: the same except that
    UTF-32, invalid UTF-16, and leading U+FFFD are refused (UnicodeError).
    """
    if repair:
        if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            raise UnicodeError('Unsupported UTF-32 dotenv')
        if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return data.decode('utf-16'), True
    text = data.decode('utf-8-sig', errors='replace')
    if repair and text.startswith('\ufffd'):
        raise UnicodeError('Unrecognized dotenv encoding')
    return text, False


class EnvUnknown(Enum):
    UNRESOLVED = auto()


UNRESOLVED = EnvUnknown.UNRESOLVED
type Env = Mapping[str, str | EnvUnknown]


@dataclass(frozen=True, slots=True, repr=False)
class Binding:
    """One startup reader binding. Line numbers are one-based and inclusive; never log values."""

    name: str
    raw: str | None  # decoded dotenv value, before interpolation
    resolved: str | EnvUnknown | None  # None denotes a bare binding, not an empty string
    span: tuple[int, int]


# python-dotenv 1.2.4 parser.py:18-32,145-191, variables.py:5-16. Keep this reader separate
# from the editing parser above: the latter cannot infer the grammatical extent of every binding.
_BIND_START = re.compile(r"\s*(?:export[^\S\r\n]+)?")
_BIND_NAME = re.compile(r"'([^']+)'|(?!')[^=#\s]+")
_BIND_SPACE = re.compile(r'[^\S\r\n]*')
_BIND_QUOTED = re.compile(r'''("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')''', re.DOTALL)
_BIND_END = re.compile(r'[^\S\r\n]*(?:#[^\r\n]*)?(?:\r\n|\r|\n|\Z)')
_BIND_ERROR = re.compile(r'[^\r\n]*(?:\r\n|\r|\n|\Z)')
_REF = re.compile(r'\$\{([^}:]*)(?::-([^}]*))?\}')
_DOUBLE_ESCAPE = re.compile(r'\\([abfnrtv\'"\\])')
_SINGLE_ESCAPE = re.compile(r"\\(['\\])")


def _startup_text(data: bytes, *, strip_bom: bool) -> str:
    # Copied from hermes-agent v1.0.2 hermes_cli/dotenv_parser.py:21-38; changes: reuse the
    # startup repair decoder, retain the first release's UTF-8 BOM rule, do not rewrite files.
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return ''
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            text = decode_input(data, repair=True)[0]
        except UnicodeError:
            return ''
    else:
        if strip_bom:
            data = data.removeprefix(codecs.BOM_UTF8)
        try:
            text = data.decode('utf-8')
        except UnicodeError:
            text = data.decode('latin-1')
    return text.replace('\x00', '')


def _read_binding(text: str, pos: int) -> tuple[str | None, str | None, int]:
    pos = _BIND_START.match(text, pos).end()
    name = _BIND_NAME.match(text, pos)
    key, value = None, None
    if name:
        key = name[1] or name[0]
        pos = _BIND_SPACE.match(text, name.end()).end()
        if text.startswith('=', pos):
            pos = _BIND_SPACE.match(text, pos + 1).end()
            if text[pos:pos + 1] in ("'", '"'):
                match = _BIND_QUOTED.match(text, pos)
                if match is None:
                    return None, None, _BIND_ERROR.match(text, pos).end()
                first, pos = match[0][0], match.end()
                pattern = _DOUBLE_ESCAPE if first == '"' else _SINGLE_ESCAPE
                value = pattern.sub(lambda m: codecs.decode(m[0], 'unicode_escape'), match[0][1:-1])
            else:
                end = _NEWLINE.search(text, pos)
                stop = end.start() if end else len(text)
                value = re.split(r'\s+#', text[pos:stop], maxsplit=1)[0].rstrip()
                pos = stop
    end = _BIND_END.match(text, pos)
    return (key, value, end.end()) if end else (None, None, _BIND_ERROR.match(text, pos).end())


def _resolve(value: str, lookup: Mapping[str, str | EnvUnknown | None]) -> str | EnvUnknown:
    parts = []
    start = 0
    for m in _REF.finditer(value):
        replacement = lookup.get(m[1], m[2] if m[2] is not None else UNRESOLVED)
        if replacement is UNRESOLVED:
            return UNRESOLVED
        parts.extend((value[start:m.start()], replacement or ''))
        start = m.end()
    parts.append(value[start:])
    return ''.join(parts)


def bindings(
    data: bytes, target: str, environment: Env | None = None, *, override: bool = True,
) -> Iterator[Binding]:
    """Read a target's ordered dotenv assignments without modifying the input or the process.

    Use a lower-layer mapping for interpolation. Apply each layer's final non-None values only
    after reading the whole layer. Unknown references without defaults produce UNRESOLVED. The
    0.23.4 lookup and 0.23.5 writer changes do not change the startup binding grammar.
    """
    version = RELEASES.index(target)
    text = _startup_text(data, strip_bom=version >= RELEASES.index('0.20.1'))
    preserve = version >= RELEASES.index('1.0.1')
    lower = dict(environment or {})
    earlier: dict[str, str | EnvUnknown | None] = {}
    pos, line = 0, 1
    while pos < len(text):
        # A leading blank line is consumed by python-dotenv as whitespace; the physical name
        # begins at the first non-whitespace byte, not at the start of that blank prefix.
        first = line + len(_NEWLINE.findall(text[pos:_BIND_START.match(text, pos).end()]))
        key, raw, end = _read_binding(text, pos)
        newlines = len(_NEWLINE.findall(text[pos:end]))
        last = line + newlines - int(text[end - 1:end] in ('\r', '\n'))
        pos, line = end, line + newlines
        if key is None:
            continue
        lookup = (lower | earlier) if override else (earlier | lower)
        resolved = _resolve(raw, lookup) if raw is not None else None
        if raw is not None or not preserve:
            earlier[key] = resolved
        yield Binding(key, raw, resolved, (first, last))


def resolved_layer(
    data: bytes, target: str, environment: Env | None = None, *, override: bool = True,
) -> dict[str, str | EnvUnknown | None]:
    """The mapping a target's resolve step returns for one dotenv layer, in its insertion order.

    The startup reader applies each non-None entry in this order and skips None. A bare `KEY` keeps
    an earlier `KEY=value` from 1.0.1 (v1.0.1/v1.0.2 hermes_cli/dotenv_parser.py:84-105,
    `resolved.setdefault(name, None)`); before 1.0.1 it replaces it with None (v1.0.0
    hermes_cli/env_loader.py:491-505, python-dotenv's `resolve_variables`), so the layer then does
    not set that name. A key keeps the dict position of its first binding.
    """
    preserve = RELEASES.index(target) >= RELEASES.index('1.0.1')
    values: dict[str, str | EnvUnknown | None] = {}
    for binding in bindings(data, target, environment, override=override):
        if binding.resolved is None and preserve:
            values.setdefault(binding.name, None)
        else:
            values[binding.name] = binding.resolved
    return values
