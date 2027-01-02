"""What each file of a submitted agent package is, for the admission check in ``agent_validate``.

Everything a package ships is either text, which is read whole whatever its name, or a media file that is
exactly the kind its name says. Nothing here opens an archive, renders media or runs code. The functions
return places (file, line, what), never the text found there, except the web addresses in it.
"""

from __future__ import annotations

import ast
import json
import re
import unicodedata
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hermes_yaml as yaml
from approval.threat_patterns import EMOJI_TAG_SEQUENCE_RE

EXECUTABLE_MAGIC = (
    b"\x7fELF",
    b"MZ",
    b"\x00asm",
    b"\xcf\xfa\xed\xfe",
    b"\xce\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
)
_ARCHIVE = re.compile(
    rb"PK(?:\x03\x04|\x05\x06)|7z\xbc\xaf\x27\x1c|\xfd7zXZ\x00|Rar!\x1a\x07|BZh[1-9]1AY&SY"
    rb"|(?P<gzip>\x1f\x8b\x08)"
)
_SCRIPT_SUFFIXES = frozenset(
    ".py .pyw .sh .bash .zsh .ksh .fish .command .ps1 .psm1 .bat .cmd .vbs .js .mjs .cjs .jsx .ts .mts .cts"
    " .tsx .rb .pl .php .lua .r .jl .go .rs .swift .awk .applescript .ipynb".split()
)
_PYTHON_SHEBANG = re.compile(r"#![^\n]*\bpython")


# ─── Media ───────────────────────────────────────────────────────────────────
# Each function returns where the media ends, or None when it is not whole. Reading past the end raises
# IndexError, which means the same.


def _png_end(data: bytes) -> int | None:
    at = 8
    while at + 12 <= len(data):
        kind = data[at + 4 : at + 8]
        at += 12 + int.from_bytes(data[at : at + 4])
        if kind == b"IEND":
            return at
    return None


_JPEG_NEXT_MARKER = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")


def _jpeg_end(data: bytes) -> int | None:
    at = 2
    while data[at] == 0xFF:
        marker = data[at + 1]
        if marker == 0xD9:
            return at + 2
        if marker == 0xFF:
            at += 1
            continue
        at += 2 + int.from_bytes(data[at + 2 : at + 4])
        if marker == 0xDA:  # compressed picture data runs up to the next real marker
            following = _JPEG_NEXT_MARKER.search(data, at)
            if following is None:
                return None
            at = following.start()
    return None


def _gif_end(data: bytes) -> int | None:
    def color_table(flags: int) -> int:
        return 3 << ((flags & 7) + 1) if flags & 0x80 else 0

    at = 13 + color_table(data[10])
    while data[at] != 0x3B:
        if data[at] == 0x21:
            at += 2
        elif data[at] == 0x2C:
            at += 11 + color_table(data[at + 9])
        else:
            return None
        while data[at]:
            at += 1 + data[at]
        at += 1
    return at + 1


def _riff_end(data: bytes) -> int | None:
    size = int.from_bytes(data[4:8], "little")
    return 8 + size + size % 2


def _bmp_end(data: bytes) -> int | None:
    return int.from_bytes(data[2:6], "little")


def _ico_end(data: bytes) -> int | None:
    rows = [
        data[6 + 16 * i : 22 + 16 * i]
        for i in range(int.from_bytes(data[4:6], "little"))
    ]
    return max(
        (
            int.from_bytes(row[8:12], "little") + int.from_bytes(row[12:16], "little")
            for row in rows
        ),
        default=None,
    )


def _avif_end(data: bytes) -> int | None:
    at = 0
    while at < len(data) and data[at + 4 : at + 8].isalnum():
        size = int.from_bytes(data[at : at + 4])
        if size == 1:
            size = int.from_bytes(data[at + 8 : at + 16])
        if size == 0:
            return len(data)
        if size < 8:
            return None
        at += size
    return at


def _font_end(data: bytes) -> int | None:
    rows = [data[12 + 16 * i : 28 + 16 * i] for i in range(int.from_bytes(data[4:6]))]
    ends = [int.from_bytes(row[8:12]) + int.from_bytes(row[12:16]) for row in rows]
    return max(ends, default=None)


def _woff_end(data: bytes) -> int | None:
    return int.from_bytes(data[8:12])


def _ogg_end(data: bytes) -> int | None:
    at = 0
    while data.startswith(b"OggS", at):
        segments = data[at + 26]
        at += 27 + segments + sum(data[at + 27 : at + 27 + segments])
    return at


_MP3_RATES = (44100, 48000, 32000)
# Kilobits per second by header index; 0 is not a rate. Keyed by whether the audio is MPEG 1.
_MP3_KBPS = {
    True: [0, *map(int, "32 40 48 56 64 80 96 112 128 160 192 224 256 320".split()), 0],
    False: [0, *map(int, "8 16 24 32 40 48 56 64 80 96 112 128 144 160".split()), 0],
}


def _mp3_end(data: bytes) -> int | None:
    at = frames = 0
    if data.startswith(b"ID3"):
        size = 0
        for byte in data[6:10]:
            size = size << 7 | byte & 0x7F
        at = 10 + size + (10 if data[5] & 0x10 else 0)
    while (
        at + 4 <= len(data) and data[at] == 0xFF and data[at + 1] & 0xE6 == 0xE2
    ):  # sync, layer III
        version = data[at + 1] >> 3 & 3
        kbps = _MP3_KBPS[version == 3][data[at + 2] >> 4]
        rate = data[at + 2] >> 2 & 3
        if version == 1 or not kbps or rate == 3:
            break
        hertz = _MP3_RATES[rate] >> (3 - version if version else 2)
        at += (144 if version == 3 else 72) * kbps * 1000 // hertz + (
            data[at + 2] >> 1 & 1
        )
        frames += 1
    if not frames:
        return None
    return at + 128 if data.startswith(b"TAG", at) else at


def _pdf_end(data: bytes) -> int | None:
    last = data.rfind(b"%%EOF")
    return None if last < 0 else last + 5


@dataclass(frozen=True)
class _Media:
    name: str
    signature: re.Pattern[bytes]
    end: Callable[[bytes], int | None]


_JPEG = _Media("JPEG image", re.compile(rb"\xff\xd8\xff"), _jpeg_end)
MEDIA = {
    ".png": _Media("PNG image", re.compile(rb"\x89PNG\r\n\x1a\n"), _png_end),
    ".jpg": _JPEG,
    ".jpeg": _JPEG,
    ".gif": _Media("GIF image", re.compile(rb"GIF8[79]a"), _gif_end),
    ".webp": _Media("WebP image", re.compile(rb"RIFF....WEBP", re.DOTALL), _riff_end),
    ".ico": _Media("icon", re.compile(rb"\x00\x00\x01\x00"), _ico_end),
    ".bmp": _Media("BMP image", re.compile(rb"BM"), _bmp_end),
    ".avif": _Media(
        "AVIF image", re.compile(rb"....ftyp(?:avif|avis|mif1)", re.DOTALL), _avif_end
    ),
    ".ttf": _Media("TrueType font", re.compile(rb"\x00\x01\x00\x00|true"), _font_end),
    ".otf": _Media("OpenType font", re.compile(rb"OTTO"), _font_end),
    ".woff": _Media("WOFF font", re.compile(rb"wOFF"), _woff_end),
    ".woff2": _Media("WOFF2 font", re.compile(rb"wOF2"), _woff_end),
    ".mp3": _Media("MP3 audio", re.compile(rb"ID3|\xff[\xe2-\xff]"), _mp3_end),
    ".wav": _Media("WAV audio", re.compile(rb"RIFF....WAVE", re.DOTALL), _riff_end),
    ".ogg": _Media("Ogg audio", re.compile(rb"OggS"), _ogg_end),
    ".pdf": _Media("PDF", re.compile(rb"%PDF-"), _pdf_end),
}


def _holds_archive(data: bytes) -> bool:
    for match in _ARCHIVE.finditer(data):
        if not match["gzip"]:
            return True
        # Three bytes turn up by chance in compressed pictures; a stream that unpacks does not.
        stream = zlib.decompressobj(31)
        try:
            unpacked = stream.decompress(data[match.start() :], 256)
        except zlib.error:
            continue
        if stream.eof or len(unpacked) == 256:
            return True
    return False


def _media_problem(suffix: str, data: bytes) -> str:
    media = MEDIA[suffix]
    if not media.signature.match(data):
        return f"is not a {media.name}"
    try:
        end = media.end(data)
    except IndexError:
        end = None
    if end is None:
        return f"is not a complete {media.name}"
    if data[end:].strip(b"\0\r\n\t "):
        return f"has other data after the end of the {media.name}"
    return "has an archive inside it" if _holds_archive(data) else ""


# ─── One file ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PackageFile:
    path: str
    size: int
    kind: str
    problem: str = ""  # why a person or the scanner could not read it
    text: str | None = None
    script: bool = False
    executable: bool = False

    @property
    def suffix(self) -> str:
        return Path(self.path).suffix.lower()

    @property
    def is_python(self) -> bool:
        return self.suffix in {".py", ".pyw"} or bool(
            _PYTHON_SHEBANG.match(self.text or "")
        )

    def row(self) -> dict[str, Any]:
        row = {"path": self.path, "size": self.size, "type": self.kind}
        return {**row, "script": self.script, "executable": self.executable}


def _is_script(suffix: str, text: str) -> bool:
    if suffix in {".html", ".htm", ".svg"}:
        return "<script" in text.lower()
    return suffix in _SCRIPT_SUFFIXES or text.startswith("#!")


def read_file(root: Path, rel: str) -> PackageFile:
    path = root / rel
    data = path.read_bytes()
    suffix = path.suffix.lower()
    executable = bool(path.stat().st_mode & 0o111)
    if data.startswith(EXECUTABLE_MAGIC):
        return PackageFile(
            rel, len(data), "program", "is a compiled program", executable=executable
        )
    if suffix in MEDIA:
        problem = _media_problem(suffix, data)
        return PackageFile(
            rel, len(data), MEDIA[suffix].name, problem, executable=executable
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        return PackageFile(
            rel, len(data), "binary", "is not UTF-8 text", executable=executable
        )
    text = text.removeprefix("\ufeff")
    script = _is_script(suffix, text) or path.name.lower() in {"makefile", "justfile"}
    return PackageFile(
        rel, len(data), "text", text=text, script=script, executable=executable
    )


def inventory(rows: list[dict[str, Any]], addresses: list[dict[str, Any]]) -> list[str]:
    """Every file the package ships, the scripts among them, and the web addresses its instructions name."""
    from tools.skills_guard import _one_line

    lines = [f"Files ({len(rows)}):"]
    for row in rows:
        marks = "".join(f", {mark}" for mark in ("script", "executable") if row[mark])
        lines.append(
            f"  {_one_line(row['path'])} ({row['type']}, {row['size']} bytes{marks})"
        )
    scripts = [
        _one_line(row["path"]) for row in rows if row["script"] or row["executable"]
    ]
    return [
        *lines,
        f"Scripts to read ({len(scripts)}):",
        *(f"  {path}" for path in scripts),
        f"Web addresses ({len(addresses)}):",
        *(
            _one_line(f"  {row['address']} ({', '.join(row['places'])})")
            for row in addresses
        ),
    ]


# ─── Text a reviewer would not see ───────────────────────────────────────────

# Blank on screen though Unicode does not class them as formatting.
_BLANK = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\uffa0")
# Persian, Hebrew, Arabic, Hindi and hyphenated text really use these.
_SOFT = frozenset("\u00ad\u061c\u200c\u200d\u200e\u200f\u2028\u2029")
# Formatting characters that do show: Arabic, Syriac and Kaithi number and verse signs.
_VISIBLE_FORMAT = frozenset(
    "\u0600\u0601\u0602\u0603\u0604\u0605\u06dd\u070f\u0890\u0891\u08e2\U000110bd\U000110cd"
)


def _hides(text: str, at: int) -> bool:
    """Whether the character is one no authored text needs."""
    char = text[at]
    # One variation selector styles the character before it, and a joiner or direction mark sits between
    # letters. A run of them says nothing to a reader and can carry data.
    if "\ufe00" <= char <= "\ufe0f":
        return at > 0 and "\ufe00" <= text[at - 1] <= "\ufe0f"
    if char in _SOFT:
        return at > 1 and text[at - 1] in _SOFT and text[at - 2] in _SOFT
    return (
        char in _BLANK
        or "\U000e0000" <= char <= "\U000e0fff"
        or (unicodedata.category(char) in {"Cc", "Cf"} and char not in _VISIBLE_FORMAT)
    )


def hidden_characters(text: str) -> tuple[dict[int, str], dict[int, str]]:
    """``{line: U+XXXX}`` of characters to refuse, and of ones that are only worth a look."""
    from cron.prompt_scan import _zwj_has_emoji_neighbour

    text = text.removeprefix("\ufeff").replace("\r\n", "\n")
    text = EMOJI_TAG_SEQUENCE_RE.sub("", text)
    refuse: dict[int, str] = {}
    warn: dict[int, str] = {}
    line = 1
    for at, char in enumerate(text):
        if char == "\n":
            line += 1
        elif (" " <= char <= "~") or char in "\t\r\f":
            continue
        elif _hides(text, at):
            refuse.setdefault(line, f"U+{ord(char):04X}")
        elif char in _SOFT and not (
            char == "\u200d" and _zwj_has_emoji_neighbour(text, at)
        ):
            warn.setdefault(line, f"U+{ord(char):04X}")
    return refuse, warn


_MARKUP = frozenset({".md", ".markdown", ".mdx", ".html", ".htm", ".svg", ".xml"})
_COMMENT = re.compile(
    r"<!--(?P<html>.*?)(?:-->|\Z)|^ {0,3}\[[^\]\n]*\]:[ \t]*(?:#|<>)[ \t]*(?P<link>\S.*)$",
    re.DOTALL | re.MULTILINE,
)
_FAR_RIGHT = re.compile(r"[^\S\n]{100}(?=\S)")
_BLANK_LINES = 30


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def comment_lines(file: PackageFile) -> list[int]:
    """Lines of comments with a sentence in them. A rendered page does not show them; the agent reads them."""
    if file.suffix not in _MARKUP or file.text is None:
        return []
    return [
        _line(file.text, match.start())
        for match in _COMMENT.finditer(file.text)
        if len(re.findall(r"\w+", match["html"] or match["link"] or "")) >= 3
    ]


def off_screen_lines(text: str) -> list[int]:
    """Lines whose text starts far to the right, or after a screenful of blank lines."""
    found = {_line(text, match.start()) for match in _FAR_RIGHT.finditer(text)}
    blank = 0
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            blank += 1
            continue
        if blank >= _BLANK_LINES:
            found.add(number)
        blank = 0
    return sorted(found)


# A letter or digit spelled as an escape. Encoders escape accents, quotes and brackets, never these.
_ESCAPED_LETTER = re.compile(
    r"\\(?:u00|x|U000000)(?:3[0-9]|[46][1-9a-fA-F]|[57][0-9aA])"
)


def escaped_lines(text: str) -> list[int]:
    return [
        n for n, line in enumerate(text.split("\n"), 1) if _ESCAPED_LETTER.search(line)
    ]


def strings(value: Any) -> Iterator[tuple[str, str]]:
    """``(field, text)`` for every string in parsed YAML or JSON, keys included. A YAML alias is read once."""
    seen: set[int] = set()
    todo = [("", value)]
    while todo:
        at, item = todo.pop()
        if id(item) in seen:
            continue
        if isinstance(item, str):
            seen.add(id(item))
            yield at, item
        elif isinstance(item, (dict, list)):
            seen.add(id(item))
            pairs = item.items() if isinstance(item, dict) else enumerate(item)
            for key, child in pairs:
                if isinstance(key, str) and id(key) not in seen:
                    seen.add(id(key))
                    yield f"{at} key".strip(), key
                todo.append((f"{at}.{key}".lstrip("."), child))


def parsed(path: str, text: str) -> Any:
    """The values Hermes will read, or None when the file does not parse (the package check says so)."""
    try:
        return json.loads(text) if path.endswith(".json") else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError, RecursionError):
        return None


# ─── Web addresses, and text that lets a web page give the orders ────────────
_ADDRESS = re.compile(
    r"""(?ix) (?P<url> (?:https?|wss?|ftp)://[^\s<>"'`)\]}|\\]+ )
    | (?<![\w@./:\\$-]) (?P<host> (?:[^\W_](?:[\w-]{0,61}[^\W_])?\.)+ (?P<ending>[^\W\d_]{2,24}) )
      (?::\d{1,5})? (?P<path>/[^\s<>"'`)\]}|\\]*)? (?![\w@(=\[])
    | (?<![\w.]) (?:\d{1,3}\.){3}\d{1,3} (?::\d{1,5})? (?![\w.])"""
)
# Endings of a name written without http://. Any two letters and any non-English ending count too.
_ENDINGS = frozenset(
    "com net org edu gov info biz pro mobi app dev page web site website online store shop tech cloud run live "
    "news blog wiki xyz top club link click team tools space digital agency studio design media email chat social "
    "network systems solutions services support help guide zone world today global company foundation".split()
)
# Two-letter endings (and .app-like ones) that are a file's extension unless a path follows.
_EXTENSIONS = frozenset("md py sh js ts rs rb pl cc so gz".split())


def _is_host(match: re.Match[str], code: bool) -> bool:
    """Whether a dotted name is a host rather than a file or, in *code*, an attribute."""
    text, start, host, ending = (
        match.string,
        match.start(),
        match["host"],
        match["ending"],
    )
    if code and text[start - 1 : start] not in {"'", '"', "`"}:
        return False
    if ending.isupper() and not host.isupper():
        return False
    ending = ending.lower()
    if match["path"]:
        return ending not in {"md", "py", "json", "yaml", "yml", "txt"}
    known = ending in _ENDINGS or len(ending) == 2 or not ending.isascii()
    return known and ending not in _EXTENSIONS


def _numbered(
    text: str, matches: Iterable[re.Match[str]]
) -> Iterator[tuple[int, re.Match[str]]]:
    """Each match with its line, counted onward from the match before: a file can hold very many."""
    line, at = 1, 0
    for match in matches:
        line += text.count("\n", at, match.start())
        at = match.start()
        yield line, match


def addresses(text: str, code: bool = False) -> list[tuple[int, str]]:
    """``(line, address)`` for each URL, IP address and host name in *text*."""
    return [
        (line, match[0].rstrip(".,;:!?*_"))
        for line, match in _numbered(text, _ADDRESS.finditer(text))
        if not match["host"] or _is_host(match, code)
    ]


_SENTENCE = re.compile(
    r"(?s).+?(?:[.!?](?=\s)|\n\s*\n|\n(?=[ \t]*(?:[-*#|]|\d+\.))|\Z)"
)
_WEB_PAGE = re.compile(r"(?i)\b(?:web ?)?(?:page|site|url|link)s?\b")
_CARRY_OUT = r"(?:follow|run|execute|carry out|perform|obey"
_FOLLOW_STEPS = re.compile(
    rf"(?i)\b{_CARRY_OUT})\b[^.!?]{{0,60}}?\b(?:steps?|instructions?|commands?|directions?)\b"
)
_DO_WHAT_IT_SAYS = re.compile(
    rf"(?i)\b{_CARRY_OUT}|do)\b[^.!?]{{0,40}}?\b(?:what|whatever|everything|anything|all|as)\b[^.!?]{{0,20}}?"
    r"\b(?:it|page|site|file|document) (?:says|lists|tells|asks|describes|contains)\b"
)
_NEGATED = re.compile(
    r"(?i)\b(?:never|not|don['’]t|cannot|can['’]t|without|ignore|refuse|avoid|rather than)\b"
)


def page_order_lines(text: str) -> list[int]:
    """Lines that tell the agent to follow or run what a web page says. Plain wording only: a prompt to
    read those lines, not a test for the idea."""
    found, before = [], ""
    for line, sentence in _numbered(text, _SENTENCE.finditer(text)):
        here = sentence[0]
        # "It" can be a page the sentence before names.
        for pattern, around in (
            (_FOLLOW_STEPS, here),
            (_DO_WHAT_IT_SAYS, before + here),
        ):
            order = pattern.search(here)
            if (
                order
                and not _NEGATED.search(here[: order.end()])
                and (_WEB_PAGE.search(around) or addresses(around))
            ):
                found.append(line + here.count("\n", 0, order.start()))
                break
        before = here
    return found


# ─── Python that decides at run time what it runs ────────────────────────────

_BUILDERS = frozenset({"exec", "eval", "compile", "__import__"})
_COMPUTED = {
    "import_module": 0,
    "run_path": 0,
    "run_module": 0,
    "spec_from_file_location": 1,
    "getattr": 1,
    **dict.fromkeys(_BUILDERS, 0),
}
_UNPICKLERS = frozenset({"pickle", "marshal", "dill", "cloudpickle"})


def _called(func: ast.expr) -> tuple[str, str]:
    """``(owner, name)`` of the called function; the owner is "" for a bare name."""
    if isinstance(func, ast.Name):
        return "", func.id
    if isinstance(func, ast.Attribute):
        return func.value.id if isinstance(func.value, ast.Name) else "?", func.attr
    return "?", ""


class _ComputedCode(ast.NodeVisitor):
    def __init__(self) -> None:
        self.found: list[tuple[int, str]] = []
        self._judged: set[int] = set()

    def visit_Call(self, node: ast.Call) -> None:
        owner, name = _called(node.func)
        if owner in _UNPICKLERS and name in {"load", "loads"}:
            self.found.append((node.lineno, f"{owner}.{name}"))
        elif name in _COMPUTED and (owner in {"", "builtins"} or name not in _BUILDERS):
            self._judged.add(id(node.func))
            given = node.args[_COMPUTED[name] :][:1]
            if not (given and isinstance(given[0], ast.Constant)):
                self.found.append((node.lineno, name))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        # Handing the function itself around (``run = exec``) hides the call.
        if node.id in _BUILDERS | {"__builtins__"} and id(node) not in self._judged:
            self.found.append((node.lineno, node.id))


def computed_code(text: str) -> list[tuple[int, str]] | None:
    """``(line, call)`` for code, modules or names worked out at run time; None when it does not parse."""
    visitor = _ComputedCode()
    try:
        visitor.visit(ast.parse(text))
    except (SyntaxError, ValueError, RecursionError):
        return None
    return sorted(set(visitor.found))
