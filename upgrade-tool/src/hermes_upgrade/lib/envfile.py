"""Edit dotenv assignments without interpreting opaque lines or expanding variables."""

import re
from dataclasses import dataclass

_KEY = r"[A-Za-z_][A-Za-z_0-9]*"
_HEAD = re.compile(rf"([ \t]*(?:export[ \t]+)?)({_KEY})([ \t]*=[ \t]*)")
_QUOTED = re.compile(r'''("(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')([ \t]*(?:#[^\r\n]*)?)(?=\r?\n|\Z)''')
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

    def render(self) -> str:
        return ''.join(line if isinstance(line, str) else line.render() for line in self._lines)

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
        prev = self.render()
        end = '\r\n' if '\r\n' in prev else '\n'
        if prev and not prev.endswith('\n'):
            self._lines.append(end)
        self._lines.append(_Assignment('', key, '=', _quote(value, ''), '', end if not prev or
                                       prev.endswith('\n') else ''))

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
        self._lines = ['# ' + re.sub(r'\n(?!\Z)', '\n# ', s.render())
                       if isinstance(s, _Assignment) and s.key == key else s for s in self._lines]
        return True


def parse(text: str) -> EnvFile:
    lines: list[str | _Assignment] = []
    start = 0
    while start < len(text):
        head = _HEAD.match(text, start)
        quoted = _QUOTED.match(text, head.end()) if head else None
        newline = text.find('\n', quoted.end() if quoted else start)
        end = len(text) if newline == -1 else newline + 1
        lines.append(_parse(text[start:end]))
        start = end
    return EnvFile(lines)
