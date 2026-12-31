"""Result dataclasses and pure text helpers shared by ``tools.builtin.files.operations``
and its search/lint mixins. Leaf module (imports nothing from ``tools`` at module
scope) so nothing cycles. The ``to_dict`` output of every class here IS tool
behavior — key names, order and omission rules are pinned by tests and read by
the model.
"""

import difflib
import hashlib
import os
import posixpath
import re
import stat
import time
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple


@dataclass
class ReadResult:
    """Result from reading a file."""
    content: str = ""
    total_lines: int = 0
    file_size: int = 0
    truncated: bool = False
    truncated_lines: Optional[bool] = None
    hint: Optional[str] = None
    is_binary: bool = False
    is_image: bool = False
    base64_content: Optional[str] = None
    mime_type: Optional[str] = None
    dimensions: Optional[str] = None  # For images: "WIDTHxHEIGHT"
    error: Optional[str] = None
    #: True only when the path is genuinely absent. An error with this False is a read that
    #: FAILED (transport down, no byte transport installed); callers deciding whether a path
    #: is free must not read that as "absent". See patch_parser._apply_add.
    not_found: bool = False
    similar_files: list[str] = field(default_factory=list)
    _snapshot: Optional[tuple] = None
    _tail_offset: Optional[int] = None  # set only for a completed native tail, never a fallback
    # sha256 of the exact on-disk bytes ``read_file_raw`` decoded (BOM included).
    _content_sha256: Optional[str] = None
    # read_file_raw refused the file for exceeding its size cap: it exists, but no content came back.
    _too_large: bool = False
    # The path exists but is no regular file: it may be a folder read_file_tool can list instead.
    _not_regular: bool = False

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_") and v is not None and v != []}


@dataclass
class WriteResult:
    """Result from writing a file."""
    bytes_written: int = 0
    dirs_created: bool = False
    # True when the on-disk sha256 matched the intended content; None when the
    # backend couldn't verify (no sha256sum). A mismatch is a hard error, never a flag.
    verified: Optional[bool] = None
    _content_sha256: Optional[str] = None
    lint: Optional[dict[str, Any]] = None
    # LSP semantic diagnostics, kept separate from ``lint`` (syntax) so the model
    # reads the two as independent signals. None when LSP is off/inapplicable.
    lsp_diagnostics: Optional[str] = None
    error: Optional[str] = None
    warning: Optional[str] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_") and v is not None}


@dataclass
class PatchResult:
    """Result from patching a file."""
    success: bool = False
    diff: str = ""
    files_modified: list[str] = field(default_factory=list)
    files_created: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    lint: Optional[dict[str, Any]] = None
    lsp_diagnostics: Optional[str] = None  # see WriteResult.lsp_diagnostics
    error: Optional[str] = None
    # Success-shaped no-op: the edit was already present, nothing written; ``note`` says why.
    no_change: bool = False
    note: Optional[str] = None
    # One ``(path, read_sha256, written_sha256)`` per file write, in order: the sha256 of the
    # bytes the edit read ("" when it created the file, None when unknown) and of the bytes it
    # wrote (None when unknown). patch_tool carries a task's full-file baseline across them.
    _writes: list[tuple[str, Optional[str], Optional[str]]] = field(default_factory=list)

    # Emission order is part of the output contract.
    _DICT_FIELDS: ClassVar[tuple] = (
        "diff", "files_modified", "files_created", "files_deleted",
        "lint", "lsp_diagnostics", "error",
    )

    def to_dict(self) -> dict:
        result: dict[str, Any] = {"success": self.success}
        if self.no_change:
            result["no_change"] = True
        if self.note:
            result["note"] = self.note
        for key in self._DICT_FIELDS:
            value = getattr(self, key)
            if value:
                result[key] = value
        return result


@dataclass
class SearchMatch:
    """A single search match."""
    path: str
    line_number: int
    content: str
    mtime: float = 0.0  # Modification time for sorting


@dataclass(frozen=True)
class ZeroMatchHint:
    """One zero-match probe sentence and the per-file match counts it is formatted from."""
    template: str
    hits: tuple[tuple[str, int], ...]

    def text(self) -> str:
        paths = [path for path, _count in self.hits]
        extra = len(paths) - 5
        shown = ", ".join(paths[:5]) + (f" (+{extra} more)" if extra > 0 else "")
        return self.template.format(total=sum(count for _path, count in self.hits), n=len(paths), paths=shown)


def _replace_sentence(text: Optional[str], old: str, new: str) -> Optional[str]:
    """``text`` with the space-joined sentence ``old`` replaced by ``new`` (removed when empty)."""
    if text is None or new:
        return text.replace(old, new) if text else text
    return " ".join(piece.strip() for piece in text.split(old) if piece.strip()) or None


@dataclass
class SearchResult:
    """Result from searching."""
    matches: list[SearchMatch] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    total_count: int = 0
    truncated: bool = False
    limit_reason: Optional[str] = None
    warning: Optional[str] = None
    error: Optional[str] = None
    # Unreadable paths behind the "Skipped N unreadable path(s)" sentence in ``warning``,
    # plus the diagnostics dropped past the runner's cap: a multi-root merge recomposes
    # one sentence from this data instead of parsing the text. Never serialized.
    skipped_paths: list[str] = field(default_factory=list)
    skipped_omitted: int = 0
    # Probe hits behind each zero-match hint sentence in ``warning``, so the read-block
    # filter can drop a denied path without parsing the text. Never serialized.
    zero_match_hints: list[ZeroMatchHint] = field(default_factory=list)

    # Below this many matches the verbose array is already compact enough that
    # a path-grouping header would cost more tokens than it saves.
    _DENSIFY_MIN_MATCHES: ClassVar[int] = 5

    def _densify_matches(self) -> Optional[str]:
        """Lossless path-grouped text block: path once, then ``  <line>: <content>``
        rows. Relies on rg/grep emitting a file's hits consecutively. None when
        too few matches to be worth it."""
        if len(self.matches) < self._DENSIFY_MIN_MATCHES:
            return None
        lines: list[str] = []
        current_path: Optional[str] = None
        for m in self.matches:
            if m.path != current_path:
                lines.append(m.path)
                current_path = m.path
            # rstrip only: leading indentation is meaningful code and kept verbatim.
            lines.append(f"  {m.line_number}: {m.content.rstrip()}")
        return "\n".join(lines)

    def drop_hint_paths(self, blocked: Callable[[str], bool]) -> None:
        """Remove ``blocked`` paths from every zero-match hint and recompose its sentence in
        ``warning`` from the remaining hits; a hint left with no hit is removed outright."""
        kept = []
        for hint in self.zero_match_hints:
            hits = tuple((path, count) for path, count in hint.hits if not blocked(path))
            narrowed = ZeroMatchHint(hint.template, hits) if hits else None
            if len(hits) != len(hint.hits):
                self.warning = _replace_sentence(self.warning, hint.text(), narrowed.text() if narrowed else "")
            if narrowed:
                kept.append(narrowed)
        self.zero_match_hints = kept

    def to_dict(self, densify: bool = False) -> dict:
        result: dict[str, object] = {"total_count": self.total_count}
        if self.matches:
            dense = self._densify_matches() if densify else None
            if dense is not None:
                # Self-describing so the model never guesses the block's shape.
                result["matches_format"] = (
                    "path-grouped: each file path on its own line, followed by "
                    "indented '<line>: <content>' rows for matches in that file"
                )
                result["matches_text"] = dense
            else:
                result["matches"] = [
                    {"path": m.path, "line": m.line_number, "content": m.content} for m in self.matches
                ]
        if self.files:
            result["files"] = self.files
        if self.counts:
            result["counts"] = self.counts
        if self.truncated:
            result["truncated"] = True
            result["total_count_is_lower_bound"] = True
        for key in ("limit_reason", "warning", "error"):
            value = getattr(self, key)
            if value:
                result[key] = value
        return result


@dataclass
class LintResult:
    """Result from linting a file."""
    success: bool = True
    skipped: bool = False
    output: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        if self.skipped:
            return {"status": "skipped", "message": self.message}
        result = {"status": "ok" if self.success else "error", "output": self.output}
        if self.message:
            result["message"] = self.message
        return result


@dataclass
class ExecuteResult:
    """Result from executing a shell command."""
    stdout: str = ""
    exit_code: int = 0
    # Set when the backend's own ``builtin cd -- <cwd> || exit 126`` wrapper failed:
    # the command never ran, so the verdict is about the working directory, not
    # the requested path (callers must neither cache it nor blame the path).
    cwd_error: str = ""


# ---------------------------------------------------------------------------
# Pure text helpers (no I/O)
# ---------------------------------------------------------------------------

_OSC_SEQUENCE_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_FENCE_MARKER_RE = re.compile(r"'?\x07?__HERMES_FENCE_[A-Za-z0-9]+__\x07?'?")


_CONFLICT_OPEN = re.compile(r"^\s*\d+\|<<<<<<< ", re.MULTILINE)
_CONFLICT_CLOSE = re.compile(r"^\s*\d+\|>>>>>>> ", re.MULTILINE)


def count_conflict_blocks(formatted_content: str) -> int:
    """Unresolved git merge-conflict blocks in a ``LINE|CONTENT`` read; 0 when the page has no
    balanced ``<<<<<<< `` / ``>>>>>>> `` pair (a lone marker in prose or a test fixture is not a
    conflict). Reported on read so the model resolves the conflict instead of editing around it."""
    opens = len(_CONFLICT_OPEN.findall(formatted_content))
    return min(opens, len(_CONFLICT_CLOSE.findall(formatted_content))) if opens else 0


def _strip_terminal_fence_leaks(text: str) -> str:
    """Strip leaked terminal fence wrappers (OSC sequences, fence markers) from
    command output; drops lines that were nothing but wrapper."""
    if not text:
        return text
    cleaned_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        had_terminal_wrapper = "__HERMES_FENCE_" in line or "\x1b]" in line
        cleaned = _FENCE_MARKER_RE.sub("", _OSC_SEQUENCE_RE.sub("", line)).replace("\x07", "")
        if had_terminal_wrapper and cleaned.strip("'\r\n\t ") == "":
            continue
        cleaned_lines.append(cleaned)
    return "".join(cleaned_lines)


_CONFUSABLE_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'"})  # Finder's curly apostrophes


def filename_match_key(name: str) -> str:
    """Spelling of a file name with its invisible variants collapsed: NFC, every Unicode space
    (``Zs``: macOS puts U+202F before AM/PM in screenshot names) as U+0020, curly single quotes
    as ``'``. Two names with the same key render identically, so a model retyping one can never
    see that it typed the other; read_file and the media resolver both retry on it."""
    import unicodedata
    out = unicodedata.normalize("NFC", name).translate(_CONFUSABLE_QUOTES)
    return "".join(" " if unicodedata.category(ch) == "Zs" else ch for ch in out)


def _detect_line_ending(sample: str) -> Optional[str]:
    """Dominant line ending of ``sample`` (``\\r\\n`` if any CRLF in the first 4KB,
    else ``\\n``), or None for empty/single-line content. Preserves a file's
    endings across write_file/patch: bare-LF tool args would otherwise silently
    normalize CRLF files, and patch would produce mixed endings."""
    head = sample[:4096] if sample else ""
    if "\r\n" in head:
        return "\r\n"
    if "\n" in head:
        return "\n"
    return None


def _normalize_line_endings(text: str, target: str) -> str:
    """Convert every line ending (CRLF, lone CR, LF) in ``text`` to ``target``.
    Idempotent. Collapses to LF first — separate replacements would
    double-convert CRLF → LFLF."""
    lf_normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if target == "\n":
        return lf_normalized
    if target == "\r\n":
        return lf_normalized.replace("\n", "\r\n")
    return text


# Lines as LF delimits them (str.splitlines also breaks on CR, FF, VT and U+2028).
_LF_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_LINE_MATCH_LIMIT = 20_000


def _split_line_ending(line: str) -> tuple[str, str]:
    """``(body, ending)`` where ending is ``\\r\\n``, ``\\n`` or empty. A lone CR is
    content, not an ending: progress-bar logs and old Mac text carry them mid-line."""
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def _keep_untouched_line_endings(original: str, edited: str, fallback: Optional[str],
                                 kept_lines: Optional[Sequence[Optional[int]]] = None) -> str:
    """``edited`` with every line it shares with ``original`` carrying the ending it
    had there. An edit writes the whole file back, so normalizing the whole text
    rewrites lines the edit never touched: one CRLF in an LF file turned every line
    CRLF, and a lone CR became a line break. Changed lines take the ending of the
    line they replace (``fallback`` when there is none), so an edit stays consistent
    with its surroundings in a mixed file. ``kept_lines`` (an explicit pairing, e.g.
    V4A context lines) gives, per edited line, the original line it keeps or None;
    it replaces the matcher, which pairs repeated text by guesswork."""
    old = [_split_line_ending(line) for line in _LF_LINE_RE.findall(original)]
    new = [_split_line_ending(line) for line in _LF_LINE_RE.findall(edited)]
    if kept_lines is not None and len(kept_lines) == len(new) and all(
            i is None or (0 <= i < len(old) and old[i][0].strip() == new[j][0].strip())
            for j, i in enumerate(kept_lines)):
        return _keep_paired_line_endings(old, new, kept_lines, fallback)
    # Most edits touch one region: strip the shared head and tail so the matcher only
    # sees what lies between the first and last change.
    shortest = min(len(old), len(new))
    head = 0
    while head < shortest and old[head][0] == new[head][0]:
        head += 1
    tail = 0
    while tail < shortest - head and old[-1 - tail][0] == new[-1 - tail][0]:
        tail += 1
    old_end, new_end = len(old) - tail, len(new) - tail
    blocks = [("equal", 0, head, 0, head)]
    by_position = ("span", head, old_end, head, new_end)
    if max(old_end, new_end) - head > _LINE_MATCH_LIMIT:
        # Matching is quadratic; past the limit the span is paired by position rather
        # than stalling the edit, so a line between two distant hunks keeps its own ending.
        blocks.append(by_position)
    else:
        old_span = [body for body, _ in old[head:old_end]]
        new_span = [body for body, _ in new[head:new_end]]
        opcodes = difflib.SequenceMatcher(None, old_span, new_span).get_opcodes()
        matched = sum(i2 - i1 for tag, i1, i2, _j1, _j2 in opcodes if tag == "equal")
        in_place = sum(a == b for a, b in zip(old_span, new_span))
        if len(old_span) == len(new_span) and in_place >= matched:
            # Repeated text lets the matcher pair a new line with a line the edit removed
            # (c,b,a -> b,b,c pairs the last c with the first). A line-for-line edit that
            # leaves as many lines in place is read by position instead.
            blocks.append(by_position)
        else:
            blocks += [(tag, i1 + head, i2 + head, j1 + head, j2 + head)
                       for tag, i1, i2, j1, j2 in opcodes]
    blocks.append(("equal", old_end, len(old), new_end, len(new)))

    def ending_near(index: int) -> str:
        for i in (index, index - 1):
            if 0 <= i < len(old) and old[i][1]:
                return old[i][1]
        return fallback or ""

    out: list[str] = []
    for tag, i1, i2, j1, j2 in blocks:
        if tag == "delete":
            continue
        for offset, (body, ending) in enumerate(new[j1:j2]):
            at = i1 + offset
            same_line = tag == "equal" or (tag == "span" and at < i2 and old[at][0] == body)
            # A line that gained or lost its final newline was edited there, even if its text was not.
            if same_line and bool(old[at][1]) == bool(ending):
                ending = old[at][1]
            elif ending:
                near = at if tag == "equal" else min(at, i2 - 1) if tag == "span" else i1
                ending = ending_near(near) or ending
            out.append(body + ending)
    return "".join(out)


def _keep_paired_line_endings(old: list[tuple[str, str]], new: list[tuple[str, str]],
                              kept_lines: Sequence[Optional[int]], fallback: Optional[str]) -> str:
    """``_keep_untouched_line_endings`` with the pairing given: a kept line keeps its
    original bytes (a tolerant match may differ in surrounding whitespace, which a
    context line never asks to change); the n-th other line after it lands on the
    n-th line removed there (the last one when it runs out) and takes that line's
    ending."""
    out: list[str] = []
    after, landed = 0, 0  # original line after the last kept one; other lines since
    # Advance once per context row, not once per added line in the gap.
    anchors = (k for k in kept_lines if k is not None)
    gap_end = next(anchors, len(old))
    for (body, ending), i in zip(new, kept_lines):
        if i is not None:
            gap_end = next(anchors, len(old))
            after, landed, body = i + 1, 0, old[i][0]
        if i is not None and bool(old[i][1]) == bool(ending):
            ending = old[i][1]
        elif ending:
            near = i if i is not None else min(after + landed, max(after, gap_end - 1))
            ending = next((old[k][1] for k in (near, near - 1) if 0 <= k < len(old) and old[k][1]),
                          fallback or ending)
        landed += i is None
        out.append(body + ending)
    return "".join(out)


def _ending_of_line_at(text: str, index: int) -> Optional[str]:
    """Ending of the line holding ``text[index]``, else of the last terminated line
    before it; None when ``text`` has no line break."""
    newline = text.find("\n", index)
    if newline == -1:
        newline = text.rfind("\n", 0, index)
    if newline == -1:
        return None
    return "\r\n" if newline and text[newline - 1] == "\r" else "\n"


def _with_local_line_endings(content: str, start: int, end: int, replacement: str,
                             kept_lines: Optional[Sequence[Optional[int]]] = None) -> str:
    """``replacement`` as it should be spliced over ``content[start:end]``: lines it keeps
    from that region keep their ending, new lines take the ending of the line they
    replace, else of the line the match sits on. Only the region is consulted, so the
    rest of the file is written back byte for byte however far apart the edits are."""
    if end > start and content[end - 1:end + 1] == "\r\n":
        # A span ending between CR and LF owns half a CRLF: judge the whole ending.
        return _with_local_line_endings(content, start, end + 1, replacement + "\n", kept_lines)[:-1]
    if kept_lines is None and "\n" not in replacement:
        return replacement
    region = content[start:end]
    newline = -1 if region.endswith("\n") else content.find("\n", end)
    if newline != -1:
        # The match stops before its last line's ending, which stays in the file: pair
        # that line with the ending it really has (the replacement's last line, left
        # unterminated, still gets none).
        region += "\r\n" if newline > end and content[newline - 1] == "\r" else "\n"
    return _keep_untouched_line_endings(
        region, replacement, _ending_of_line_at(content, max(start, end - 1)), kept_lines)


# UTF-8 BOM (EF BB BF == U+FEFF), prepended by some Windows editors. Stripped on
# read so the model never sees a phantom first character (and patch's first-line
# match works), restored on write when the on-disk file had one.
_UTF8_BOM = "\ufeff"


def _strip_bom(text: str) -> tuple[str, bool]:
    """Return (text-without-leading-BOM, had_bom). Only a leading BOM is
    stripped; mid-content U+FEFF is legitimate data."""
    if _has_bom(text):
        return text[len(_UTF8_BOM):], True
    return text, False


def _has_bom(text: Optional[str]) -> bool:
    """True if ``text`` begins with a UTF-8 BOM."""
    return bool(text) and text.startswith(_UTF8_BOM)


# UTF-16 files Windows tools write (PowerShell 5 ``>``, Notepad "Unicode", .reg). The mark
# names the encoding for certain, so an edit writes the file back in it.
_UTF16_BOMS = ((b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be"))


def _utf16_bom_encoding(head: bytes) -> Optional[str]:
    """``utf-16-le``/``utf-16-be`` when ``head`` starts with that BOM, else None.
    ``FF FE 00 00`` is a UTF-32-LE mark and is not UTF-16."""
    if head[:4] == b"\xff\xfe\x00\x00":
        return None
    return next((enc for bom, enc in _UTF16_BOMS if head.startswith(bom)), None)


def _decode_utf16_bom(data: bytes) -> Optional[tuple[str, str]]:
    """``(text without the BOM, encoding)`` for a BOM-marked UTF-16 file that decodes
    cleanly, else None (callers keep their UTF-8 behaviour)."""
    enc = _utf16_bom_encoding(data)
    if enc is None:
        return None
    try:
        return data[2:].decode(enc), enc
    except UnicodeDecodeError:
        return None


# ---------------------------------------------------------------------------
# Pagination clamps
# ---------------------------------------------------------------------------

DEFAULT_READ_OFFSET = 1
DEFAULT_READ_LIMIT = 2000
DEFAULT_SEARCH_OFFSET = 0
DEFAULT_SEARCH_LIMIT = 50


def _coerce_int(value: Any, default: int) -> int:
    """Best-effort integer coercion for tool pagination inputs."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def past_eof_note(offset: int, total_lines: int) -> str:
    """Recovery hint for an ``offset`` past the last line, shared by every read path."""
    return (f"Note: offset {offset} is beyond the end of the file "
            f"({total_lines} lines total). Retry with offset <= {total_lines}.")


def normalize_read_pagination(offset: Any = DEFAULT_READ_OFFSET,
                              limit: Any = DEFAULT_READ_LIMIT) -> tuple[int, int]:
    """Clamp read_file pagination so invalid values can never reach a sed range
    like ``0,-1p`` (schemas declare bounds, but not every caller enforces them).
    The ``limit`` ceiling is ``tool_output.max_lines`` from config.yaml."""
    from tools.results import get_max_lines
    normalized_offset = max(1, _coerce_int(offset, DEFAULT_READ_OFFSET))
    normalized_limit = max(1, min(_coerce_int(limit, DEFAULT_READ_LIMIT), get_max_lines()))
    return normalized_offset, normalized_limit


def normalize_search_pagination(offset: Any = DEFAULT_SEARCH_OFFSET,
                                limit: Any = DEFAULT_SEARCH_LIMIT) -> tuple[int, int]:
    """Return safe search pagination bounds for shell head/tail pipelines."""
    return max(0, _coerce_int(offset, DEFAULT_SEARCH_OFFSET)), max(1, _coerce_int(limit, DEFAULT_SEARCH_LIMIT))


# --- read_file views for shell one-liners (tail -n N, ls -la, a cell's parse-ready page) ---

# A listing is a context payload like any read: past this many entries it points to a glob search.
DIR_LISTING_MAX_ENTRIES = 500
_GUTTER = re.compile(r"^\d+\|", re.MULTILINE)
_KINDS = ((stat.S_ISDIR, "dir"), (stat.S_ISLNK, "link"), (stat.S_ISREG, "file"))


def tail_request(offset: Any, limit: int) -> tuple[int | None, int]:
    """``(N, min(N, limit))`` when ``offset`` asks for the last N lines (a negative integer),
    else ``(None, limit)``: the offset places the window, ``limit`` still bounds the page."""
    try:
        value = int(offset)
    except (TypeError, ValueError):
        return None, limit
    return (-value, min(-value, limit)) if value < 0 else (None, limit)


def tail_start(total_lines: int, lines: int | None, offset: int) -> int:
    """First line of the last ``lines`` of a ``total_lines`` file (``offset`` when not a tail read)."""
    return offset if lines is None else max(1, (total_lines or 0) - lines + 1)


def cell_read_fields(content: str, programmatic: bool, *, offset: int, limit: int,
                     total_lines: int) -> dict[str, Any]:
    """Give cells unguttered text and the next whole-line page, never a cursor past EOF."""
    if not programmatic:
        return {}
    fields: dict[str, Any] = {"text": _GUTTER.sub("", content or "")}
    if offset + limit <= total_lines:
        fields["next_offset"] = offset + limit
    return fields


def entry_kind(mode: int) -> str:
    return next((name for test, name in _KINDS if test(mode)), "other")


def _dir_entry(entry: os.DirEntry) -> dict | None:
    try:
        st = entry.stat(follow_symlinks=False)
    except FileNotFoundError:  # removed between scandir and stat
        return None
    kind = entry_kind(st.st_mode)
    # Every kind carries its lstat size, as ``ls -la`` shows it: a "-" for a directory sent the
    # model back to ``stat`` in the live eval when it was asked for every entry's size.
    item = {"name": entry.name, "type": kind, "size": st.st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))}
    if kind == "link":
        item["target"] = os.readlink(entry.path)
    return item


def _dir_row(item: dict) -> str:
    size = str(item["size"])
    name = item["name"] + ("/" if item["type"] == "dir" else "")
    link = f" -> {item['target']}" if item["type"] == "link" else ""
    display = name + link
    if not display.isprintable():  # a newline in a name must not split one entry over two rows
        display = repr(display)
    return f"{size:>10}  {item['mtime']}  {display}"


def format_directory_listing(
    path: str, items: list[dict], *, structured: bool, max_chars: int | None = None
) -> dict:
    """Format pre-collected directory entries using the shared ``read_file`` listing schema:
    dirs first, then by name, capped at ``DIR_LISTING_MAX_ENTRIES`` and optional ``max_chars``."""
    sorted_items = sorted(items, key=lambda e: (e["type"] != "dir", e["name"]))
    shown = sorted_items[:DIR_LISTING_MAX_ENTRIES]
    dirs = sum(1 for e in sorted_items if e["type"] == "dir")
    header = f"{path}: {len(sorted_items)} entries ({dirs} dirs, {len(sorted_items) - dirs} other). size  mtime  name"
    rows, used = [header], len(header)
    for item in shown:
        row = _dir_row(item)
        used += 1 + len(row)
        if max_chars is not None and used > max_chars:
            shown = shown[:len(rows) - 1]
            break
        rows.append(row)
    result: dict[str, Any] = {
        "path": path,
        "is_directory": True,
        "total_entries": len(sorted_items),
        "content": "\n".join(rows),
    }
    if len(sorted_items) > len(shown):
        result["truncated"] = True
        result["hint"] = (f"Showing {len(shown)} of {len(sorted_items)} entries. Use search_files with "
                          "target='files' and a glob to narrow it.")
    if structured:
        result["entries"] = shown
    return result


def skip_dense_prefix(chunk: bytes, remaining: int) -> int:
    """Return the line count only when this entire chunk precedes the requested page."""
    if remaining <= 0 or chunk.count(b"\n", 0, 4096) < 8:
        return 0
    count = chunk.count(b"\n")
    return count if count < remaining else 0


def page_chunks(fh, size: int, tail: int | None, sample: bytes):
    """Yield (prefix, bytes); never cross the tail start or read past the captured tail size."""
    # A short sample followed by an append is valid: compare only the bytes we observed.
    prefix = tail_start_byte(fh, size, tail) if tail is not None else 0
    fh.seek(0)
    while tail is None or size > 0:
        want = 1 << 20 if tail is None else min(1 << 20, prefix or size)
        chunk = fh.read(want)
        if not chunk:
            if tail is not None:
                raise EOFError("file truncated during tail read")
            break
        if tail is not None and sample:
            if not chunk.startswith(sample[:len(chunk)]):
                raise EOFError("file prefix replaced during tail read")
            sample = sample[len(chunk):]
        yield bool(prefix), chunk
        size -= len(chunk)
        if prefix:
            prefix -= len(chunk)
            if not prefix and not chunk.endswith(b"\n"):
                raise EOFError("tail boundary moved during read")


@dataclass(frozen=True)
class _ScannedPage:
    data: bytes
    offset: int
    end_line: int
    newline_count: int
    ends_with_newline: bool
    digest: bytes


def scan_page(fh: BinaryIO, file_size: int, tail: int | None, sample: bytes,
              offset: int, limit: int, clamp: int, *, normalize_crlf: bool) -> _ScannedPage:
    """Count LF records and hash raw bytes while retaining only the requested page."""
    end_line = offset + limit - 1

    page: list[bytes] = []
    total_lines = 0
    lineno = 1              # the line currently being scanned
    kept = bytearray()      # first ``clamp`` bytes of that line
    have_partial = False    # that line has bytes but no newline yet
    clipped = False         # prior chunk dropped bytes from this line
    last_byte = b""
    digest = hashlib.sha256()
    for prefix, chunk in page_chunks(fh, file_size, tail, sample):
        digest.update(chunk)
        last_byte = chunk[-1:]
        if prefix:
            total_lines += chunk.count(b"\n")
            lineno = total_lines + 1
            offset, end_line = lineno, lineno + limit - 1
            continue
        pos, n = 0, len(chunk)
        if cnt := skip_dense_prefix(chunk, offset - lineno):
            total_lines += cnt
            lineno += cnt
            have_partial = not chunk.endswith(b"\n")
            continue
        while pos < n:
            if lineno > end_line:
                # Count the unread suffix in bulk, including the chunk
                # where the page ends. The digest still covers every byte.
                total_lines += chunk.count(b"\n", pos)
                break
            nl = chunk.find(b"\n", pos)
            in_page = offset <= lineno
            if nl < 0:
                if in_page:
                    keep_end = min(n, pos + clamp - len(kept))
                    kept += chunk[pos:keep_end]
                    clipped |= keep_end != n
                have_partial = True
                break
            if in_page:
                # LF is the record boundary. Remove only a CR at a physical
                # CRLF, including when the pair straddles the chunk boundary.
                end = nl - 1 if normalize_crlf and nl > pos and chunk[nl - 1] == 13 else nl
                kept += chunk[pos:min(end, pos + clamp - len(kept))]
                if normalize_crlf and nl == pos and not clipped and kept.endswith(b"\r"):
                    kept.pop()
                page.append(bytes(kept) + b"\n")
            kept = bytearray()
            have_partial = clipped = False
            total_lines += 1
            lineno += 1
            pos = nl + 1
    if have_partial and offset <= lineno <= end_line:
        # ``sed`` prints a final line that lacks a newline; ``cut`` adds one.
        page.append(bytes(kept) + b"\n")

    return _ScannedPage(b"".join(page), offset, end_line, total_lines, last_byte == b"\n", digest.digest())


def tail_start_byte(fh, size: int, lines: int) -> int:
    """Byte where the last ``lines`` lines of the first ``size`` bytes of ``fh`` begin, scanning backwards."""
    pos, left = size, lines
    while pos:
        step = min(1 << 20, pos)
        pos -= step
        fh.seek(pos)
        block = fh.read(step)
        end = len(block)
        if pos + step == size and block.endswith(b"\n"):
            end -= 1  # terminates the last line, does not precede it
        found = block.count(b"\n", 0, end)
        if found < left:
            left -= found
            continue
        for _ in range(left):
            end = block.rfind(b"\n", 0, end)
        return pos + end + 1
    return 0


def directory_listing(path: str, *, structured: bool, max_chars: int | None = None) -> dict:
    """``ls -la`` for one directory: dirs first, then by name, capped at ``DIR_LISTING_MAX_ENTRIES``
    and, when given, at ``max_chars`` in whole rows (the model's read budget).
    ``structured`` (a cell's read) adds the same shown entries as a list of dicts."""
    with os.scandir(path) as it:
        items = [e for e in map(_dir_entry, it) if e is not None]
    return format_directory_listing(path, items, structured=structured, max_chars=max_chars)


def tail_offset(file_ops, path: str, lines: int | None, offset: int) -> int:
    """Start line for a read: ``offset``, or for a tail read the first of the file's last ``lines``
    (one count probe; a failed probe gives line 1 and the read reports the failure as usual)."""
    return offset if lines is None else tail_start(file_ops.read_file(path, 1, 1).total_lines, lines, offset)


def settle_tail(file_ops, path: str, lines: int | None, offset: int, limit: int, result):
    """``(offset, result)`` for a tail read whose file changed between the count and the read
    (rotated or appended): the page's own ``total_lines`` names the right start, re-read once there,
    so a nonempty log never comes back as an empty or stale tail."""
    if lines is None or result.error:
        return offset, result
    settled = tail_start(result.total_lines, lines, offset)
    if settled == offset:
        return offset, result
    retry = file_ops.read_file(path, settled, limit)
    # A second change during the retry is reported, never returned as a stale tail.
    if not retry.error and not retry.is_binary and tail_start(retry.total_lines, lines, settled) != settled:
        raise ValueError("File changed during tail read; retry with the same negative offset.")
    return settled, retry


def similar_names(names: list, filename: str, dir_path: str) -> list:
    """Up to 5 entries of ``names`` (one directory's listing) that look like ``filename``, best first."""
    basename_no_ext = os.path.splitext(filename)[0].lower()
    ext = os.path.splitext(filename)[1].lower()
    lower_name = filename.lower()
    # The listing came from a shell: a POSIX folder (SSH/Docker from a Windows host) keeps its "/".
    join = posixpath.join if dir_path.startswith("/") else os.path.join
    scored: list = []  # (score, filepath) — higher is better
    for f in names:
        if not f:
            continue
        lf = f.lower()
        score = 0
        if lf == lower_name:
            score = 100
        elif os.path.splitext(f)[0].lower() == basename_no_ext:  # config.yml vs config.yaml
            score = 90
        elif lf.startswith(lower_name) or lower_name.startswith(lf):
            score = 70
        elif lower_name in lf:
            score = 60
        elif lf in lower_name and len(lf) > 2:
            score = 40
        elif ext and os.path.splitext(f)[1].lower() == ext:
            common = set(lower_name) & set(lf)
            if len(common) >= max(len(lower_name), len(lf)) * 0.4:
                score = 30
        # Near-miss spelling (AGENT.md -> AGENTS.md) the substring checks miss.
        if score == 0 and difflib.SequenceMatcher(None, lower_name, lf).ratio() >= 0.8:
            score = 50
        if score > 0:
            scored.append((score, join(dir_path, f)))
    scored.sort(key=lambda x: -x[0])
    return [fp for _, fp in scored[:5]]
