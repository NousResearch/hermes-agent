"""Glyph-grammar transcript and bottom-anchored chrome for the classic CLI (``display.cli_layout``).

Every row this module prints into scrollback is width-independent (a column-0 glyph, no boxes, no
full-width rules), so resizing the terminal cannot re-wrap and garble what is already printed.
Width-dependent chrome (the composer's top rule and the footer) lives only in prompt_toolkit's live
region, which is redrawn on every resize. ``display.cli_layout: classic`` restores the boxed look.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime

from agent.i18n import t
from typing import TYPE_CHECKING
from wcwidth import wcswidth

if TYPE_CHECKING:
    from agent.markdown_tables import Fence

logger = logging.getLogger(__name__)

_SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_RST, _BOLD, _DIM = "\x1b[0m", "\x1b[1m", "\x1b[2m"
_RED = "\x1b[38;2;239;83;80m"


def is_modern(cli) -> bool:
    return bool(getattr(cli, "_modern_layout", False))


def layout_from_config(display: dict) -> bool:
    """True for the glyph layout (default); ``classic`` keeps the boxed transcript."""
    return str((display or {}).get("cli_layout", "modern") or "modern").strip().lower() != "classic"


def busy_input_mode_from_config(display: dict) -> str:
    """``display.busy_input_mode``; unset interrupts in both layouts (Tab still queues in this one)."""
    return str((display or {}).get("busy_input_mode") or "interrupt").strip().lower()


def answer_wrap_from_config(display: dict) -> bool:
    """``display.answer_wrap: word`` (the default) word-wraps prose rows to the terminal width;
    ``terminal`` prints each row whole and lets the terminal soft-wrap it.

    A terminal wraps at the last cell, so it breaks mid-word; wrapping here puts the break on a
    space instead. The cost: an inserted break is a real newline, so prose copied out of the
    scrollback comes back hard-wrapped (code, tables and URLs are never wrapped).
    ``terminal`` trades the mid-word breaks back for whole-line copy."""
    return str((display or {}).get("answer_wrap", "word") or "word").strip().lower() != "terminal"


# Markdown that must never be re-broken: a fence line, an indented code line, a table row.
_CODE_ROW_RE = re.compile(r"^(?:\t| {4,})")
_LIST_MARKER_RE = re.compile(r"^(?:[-*+]|\d{1,3}[.)])\s+")
# The prefix a wrapped row keeps on every continuation: leading whitespace, plus any "> " quote markers.
_ROW_PREFIX_RE = re.compile(r"^(?:\s*>\s?)*\s*")
# CSI/OSC escapes: measured text drops them (wcswidth returns -1 on control bytes), output keeps them.
# OSC covers both terminators (BEL and ST = ESC \), so an OSC-8 hyperlink measures its link text only.
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;:?]*[ -/]*[@-~]|\x1b\](?:[^\x07\x1b]|\x1b(?!\\))*(?:\x07|\x1b\\)")


def _cells(text: str) -> int:
    """Display width of ``text`` with escapes removed; falls back to len() when wcwidth cannot measure."""
    visible = _ANSI_ESCAPE_RE.sub("", text)
    width = wcswidth(visible)
    return len(visible) if width < 0 else width


def _is_table_row(row: str) -> bool:
    """A markdown table row: the stream's own permissive test, plus the two-column form the stream
    detector misses (``a | b`` has one pipe, no leading pipe). Wrapping one corrupts the table."""
    from agent.markdown_tables import looks_like_table_row
    return looks_like_table_row(row) or " | " in row


def wrap_prose(row: str, width: int) -> list[str]:
    """Word-wrap one printed prose row to ``width`` display cells.

    A token wider than the row (a URL, a path, a hash) is never split, so that row overflows and
    the terminal finishes the job — the same rule rich and pi's renderer use. Fence lines, code
    (tab or 4-space indent), and table rows come back untouched: re-breaking them corrupts what
    they encode, and they are the rows a user copies. A row that already fits is returned
    unchanged, whitespace and all. A list item keeps its marker on the first row and hangs its
    continuations under the text; a quoted row keeps its ``>`` markers; each row is measured
    against its own prefix so a continuation can never overflow."""
    if width <= 0 or not row or _next_fence(row, None)[0]:
        return [row]
    if _is_table_row(row):
        return [row]
    # Inline escapes (model-emitted colour) cannot be split across rows without re-opening the
    # style on every continuation: leave such a row to the terminal, as the default mode does.
    if _ANSI_ESCAPE_RE.search(row):
        return [row]
    prefix_match = _ROW_PREFIX_RE.match(row)
    prefix = prefix_match.group(0) if prefix_match else ""
    body = row[len(prefix):]
    if not body:
        return [row]
    if _cells(row) <= width:
        return [row]
    marker = _LIST_MARKER_RE.match(body)
    hang = prefix + " " * marker.end() if marker else prefix
    first_budget, cont_budget = width - _cells(prefix), width - _cells(hang)
    if first_budget <= 0 or cont_budget <= 0:
        return [row]
    # Keep the original separators (a run of spaces inside inline code is content, not noise).
    words = re.findall(r"\S+", body)
    if not words:
        return [row]
    seps = re.findall(r"\s+", body)
    rows: list[str] = []
    current, on_first_row = words[0], True
    for index, word in enumerate(words[1:]):
        candidate = current + (seps[index] if index < len(seps) else " ") + word
        if _cells(candidate) <= (first_budget if on_first_row else cont_budget):
            current = candidate
        else:
            rows.append(current)
            current, on_first_row = word, False
    rows.append(current)
    return [prefix + rows[0]] + [hang + cont for cont in rows[1:]]


def _next_fence(source: str, fence: Fence | None) -> tuple[bool, Fence | None]:
    """Whether source row ``source`` is code (a fence line, inside a fence, or indented), and the
    fenced-block state after it (``markdown_fence_step``)."""
    from agent.markdown_tables import markdown_fence_step
    is_delimiter, fence = markdown_fence_step(source, fence)
    return is_delimiter or fence is not None or bool(_CODE_ROW_RE.match(source)), fence


# A fence that opens a whole markdown document: a README or SKILL.md written out to be copied.
_DOCUMENT_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})[ \t]*(?:markdown|md)(?!\S)[^`]*$", re.IGNORECASE)


def _nested_document_end(lines: list[str], opened: int, marker: str) -> int | None:
    """The row that really closes the markdown document opened at row ``opened`` when its own code
    blocks use the same fence, or None to keep the plain reading (the first bare fence closes).

    A labeled fence can only open and the next bare one closes it, so a bare fence left over after
    such a pair is the document's own. Two bare fences before the next labeled one are an unlabeled
    block inside the document; any other count could be read two ways."""
    from agent.markdown_tables import markdown_fence_step
    fences: list[tuple[int, bool, bool]] = []  # row, labeled, same length as the document's
    for row in range(opened + 1, len(lines)):
        inner = markdown_fence_step(lines[row], None)[1]
        if inner and inner[0].startswith(marker):
            fences.append((row, not markdown_fence_step(lines[row], (marker, False))[0], inner[0] == marker))
    at = 0
    while at < len(fences):
        row, labeled, same = fences[at]
        if not same or not (at or labeled):
            return None
        if labeled:
            if at + 1 < len(fences) and fences[at + 1][1:] != (False, True):
                return None
            at += 2
            continue
        following = next((i for i in range(at, len(fences)) if fences[i][1]), None)
        bare_run = (len(fences) if following is None else following) - at
        if bare_run == 1:
            return row
        if following is None or bare_run % 2:
            return None
        at = following
    return None


def keep_nested_documents_whole(text: str) -> str:
    """``text`` with a longer outer fence on each markdown document whose own code blocks use the
    document's fence, so every later reader closes it where it ends. Anything else comes back as is."""
    lines, fence, end = text.split("\n"), None, -1
    for row, line in enumerate(lines):
        if row <= end:
            continue
        opened = _DOCUMENT_FENCE_RE.match(line) if fence is None else None
        close = _nested_document_end(lines, row, opened.group(1)) if opened else None
        if close is None:
            fence = _next_fence(line, fence)[1]
            continue
        for edge in (row, close):
            lines[edge] = re.sub(r"`{3,}|~{3,}", lambda m: m[0] + m[0][0], lines[edge], count=1)
        end = close
    return "\n".join(lines)


# The block a streamed row leaves open, and how many blocks deep a markdown document is, counting
# itself (0 for any other block).
StreamFence = tuple["Fence", int]


def next_stream_fence(source: str, fence: StreamFence | None) -> tuple[bool, StreamFence | None]:
    """``_next_fence`` for the stream. Rows print before the rest of the answer exists, so a markdown
    document is followed by depth instead of ``keep_nested_documents_whole``: a labeled fence like its
    own opens a block inside it, and the next bare one closes that block, not the document."""
    block, depth = fence or (None, 0)
    is_code, after = _next_fence(source, block)
    if block is None:
        depth = int(bool(_DOCUMENT_FENCE_RE.match(source)))
    elif after is None and depth > 1:
        after, depth = block, depth - 1
    elif depth and after and (inner := _next_fence(source, None)[1]) and inner[0] == block[0]:
        depth += 1
    return is_code, (after, depth) if after else None


def wrap_stream_row(printed_row: str, width: int, *, source_row: str | None = None,
                    fence: StreamFence | None = None) -> tuple[list[str], StreamFence | None]:
    """Rows for one streamed answer line, plus the fenced-block state after it.

    ``source_row`` is the row before markdown stripping (``final_response_markdown: strip`` removes
    the fence markers, and code must still be recognised as code)."""
    is_code, fence = next_stream_fence(printed_row if source_row is None else source_row, fence)
    return ([printed_row] if is_code else wrap_prose(printed_row, width)), fence


def _strip_markdown(text: str, width: int) -> str:
    """Late import of the markdown stripper (its own home pulls the ``cli`` facade in at call time).

    A named seam so tests can substitute a stripper without importing the whole CLI."""
    from hermes_cli.cli_render import _strip_markdown_syntax
    return _strip_markdown_syntax(text, realign_width=width)


def wrap_answer_rows(text: str, width: int, *, strip: bool = False) -> list[str]:
    """Rows for a whole non-streamed answer, wrapped with the same prose/code/fence rules.

    Rows are classified as code or prose on the SOURCE text, before ``final_response_markdown:
    strip`` deletes the fence markers and collapses blank lines (which would misalign a row-by-row
    pairing). Each run of code or prose is then stripped on its own, so an emphasis span that
    crosses a newline inside a paragraph still loses both markers; blank rows pass through. Stripping
    also re-pads the tables, here where a table-shaped row inside a code block is still known as code."""
    rows: list[str] = []
    run: list[str] = []
    run_is_code, fence = False, None

    def flush() -> None:
        shown = _strip_markdown("\n".join(run), width).split("\n") if strip and run else run
        rows.extend(shown if run_is_code else [r for row in shown for r in wrap_prose(row, width)])
        run.clear()

    text = text or ""
    for source, marked in zip(text.split("\n"), keep_nested_documents_whole(text).split("\n")):
        is_code, fence = _next_fence(marked, fence)
        if is_code != run_is_code or (not is_code and not source.strip()):
            flush()
            run_is_code = is_code
        if not is_code and not source.strip():
            rows.append(source)
            continue
        run.append(marked if strip else source)
    flush()
    return rows


def _skin_hex(key: str, fallback: str) -> str:
    from hermes_cli.skin_engine import get_active_skin
    return get_active_skin().get_color(key, fallback) or fallback


def _fg(hex_color: str, bold: bool = False) -> str:
    try:
        r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        return f"\x1b[{'1;' if bold else ''}38;2;{r};{g};{b}m"
    except (ValueError, IndexError):
        return _BOLD if bold else ""


def _brand_glyph() -> tuple[str, str]:
    """(glyph, name) from the skin's response label, e.g. ``" ☤ Hermes "`` → ("☤", "Hermes")."""
    from hermes_cli.skin_engine import get_active_skin
    label = get_active_skin().get_branding("response_label", " ☤ Hermes ")
    parts = label.split(None, 1)
    return (parts[0], parts[1].strip()) if len(parts) == 2 else ("☤", label.strip() or "Hermes")


def prompt_glyph() -> str:
    from hermes_cli.skin_engine import get_active_skin
    return get_active_skin().get_branding("prompt_symbol", "❯").strip() or "❯"


# ── transcript rows (printed into scrollback) ───────────────────────────────────────────────

# Fixed width, not the terminal's: a 40-cell rule never re-wraps on resize (classic's user rule).
_SEPARATOR_WIDTH = 40


# Every block (user message, reasoning, answer) is framed the same way: blank line, bar, content,
# bar, blank line. A closing bar leaves the blank line owed; whatever prints next (a tool row, the
# turn footer) pays it, and an opening bar pays it with its own leading blank line.
_GAP_PENDING = False


def separator(accent: bool) -> str:
    """An opening bar: accent for user messages and answers, dim for reasoning. Every caller prints
    a blank line ahead of it, so it also settles a gap the previous block owes."""
    global _GAP_PENDING
    _GAP_PENDING = False
    color = _fg(_skin_hex("ui_accent", "#FFBF00")) if accent else _DIM
    return f"{color}{'─' * _SEPARATOR_WIDTH}{_RST}"


def closing_separator(accent: bool) -> str:
    """The bar that closes a block; the blank line after it is owed to whatever prints next."""
    global _GAP_PENDING
    bar = separator(accent)
    _GAP_PENDING = True
    return bar


def _take_gap() -> str:
    global _GAP_PENDING
    gap, _GAP_PENDING = ("\n" if _GAP_PENDING else ""), False
    return gap


def user_echo_markup(text: str, accent_hex: str, ts_suffix: str = "") -> str:
    """Rich markup for a submitted single-line user message: ``❯ text``."""
    from rich.markup import escape
    return f"[bold {accent_hex}]{escape(prompt_glyph())}[/] [bold]{escape(text)}[/]{ts_suffix}"


def answer_label(timestamp: str = "") -> str:
    """The rows that open an answer: the accent bar, then the skin's brand glyph + name."""
    glyph, name = _brand_glyph()
    stamp = f" {_DIM}{timestamp}{_RST}" if timestamp else ""
    return f"\n{separator(True)}\n{_fg(_skin_hex('ui_accent', '#FFBF00'), bold=True)}{glyph} {name}{_RST}{stamp}"


def thought_line(seconds: float | None) -> str:
    """``∴ Thought for 3s`` (dim italic), closing a reasoning block. No title: the reasoning is
    printed right above, so any excerpt of it would repeat what the user just read."""
    took = t("cli.modern.thought_for", seconds=f"{max(seconds or 0.0, 0.0):.0f}") if seconds else t("cli.modern.thought")
    return f"\x1b[2;3m∴ {took}{_RST}"


_REASONING_PREVIEW_LINES = 10  # classic's post-hoc reasoning box shows this many unless /reasoning full


def reasoning_text_line(line: str) -> str:
    """One streamed reasoning line: dim, no frame (the dim bar above opens the block)."""
    return f"{_DIM}{line}{_RST}"


def thought_rows(seconds: float | None, text: str, full: bool) -> list[str]:
    """A reasoning block printed after the fact (no live stream): dim bar, its text (first 10
    lines unless ``full``, as classic), then the ``∴ Thought for 3s`` summary."""
    lines = (text or "").strip().splitlines()
    shown = lines if full or len(lines) <= _REASONING_PREVIEW_LINES else lines[:_REASONING_PREVIEW_LINES]
    rows = ["", separator(False), *(reasoning_text_line(line) for line in shown)]
    if len(shown) < len(lines):
        rows.append(f"{_DIM}  {t('cli.chat.reasoning_more_lines', count=len(lines) - len(shown))}{_RST}")
    return [*rows, thought_line(seconds), closing_separator(False)]


def completed_tool_line(cli, function_name: str, args: dict | None, duration: float, result=None,
                        is_error: bool = False) -> str:
    """The scrollback line for a finished tool call in the active layout."""
    if is_modern(cli):
        return _take_gap() + tool_row(function_name, args, duration, result, is_error)
    from agent.display import get_cute_tool_message
    return f"  {get_cute_tool_message(function_name, args, duration, result=result)}"


def tool_row(function_name: str, args: dict | None, duration: float, result=None, is_error: bool = False) -> str:
    """``📖 Read calc.py  0.2s`` / ``✗ $ pytest -q  0.4s [exit 1]`` — one row per completed call, led by
    the tool's emoji (the classic ``┊`` row's), or a red ``✗`` when that entry failed. A tool in
    ``NEUTRAL_FAILURE_TOOLS`` keeps its emoji and shows the reason dim."""
    from agent.display import get_tool_row_parts, is_neutral_failure
    rows = get_tool_row_parts(function_name, args or {}, result, is_error=bool(is_error))
    neutral = is_neutral_failure(function_name, result)
    out = []
    for index, (emoji, verb, detail, suffix) in enumerate(rows):
        verb = (verb or function_name).strip()
        mark = f"{_RED}✗{_RST}" if suffix is not None and not neutral else (emoji or "●")
        line = f"{mark} {_BOLD}{verb[:1].upper()}{verb[1:]}{_RST}"
        if detail:
            line += f" {detail}"
        if index == len(rows) - 1 and duration >= 0.1:
            line += f"  {_DIM}{duration:.1f}s{_RST}"
        if suffix:
            line += f"{_DIM if neutral else _RED}{suffix}{_RST}"
        out.append(line)
    return "\n".join(out)


_ACTIVE = False  # one CLI per process; read by printers that get no CLI handle (gateway inline diffs)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_DIFF_FILE_RE = re.compile(r"^a/(.+?) → b/(.+)$")


def set_active(enabled: bool) -> None:
    global _ACTIVE
    _ACTIVE = bool(enabled)


def _display_path(path: str) -> str:
    path = path[1:] if path.startswith("//") else path
    cwd = os.getenv("TERMINAL_CWD") or os.getcwd()
    try:
        rel = os.path.relpath(path, cwd) if os.path.isabs(path) else path
    except ValueError:
        return path
    return path if rel.startswith("..") else rel


def gutter_print(print_fn):
    """Wrap a line printer so a diff hangs under its tool row behind a dim ``│``: the ``review
    diff`` header is dropped and ``a/<abs> → b/<abs>`` collapses to one cwd-relative path."""
    header = _ANSI_RE.sub("", t("display.diff.review_header")).strip()

    def _print(text):
        for line in str(text).split("\n"):
            plain = _ANSI_RE.sub("", line).strip()
            if plain == header:
                continue
            match = _DIFF_FILE_RE.match(plain)
            if match:
                old, new = _display_path(match.group(1)), _display_path(match.group(2))
                line = f"{_BOLD}{new if old == new else f'{old} → {new}'}{_RST}"
            print_fn(f"{_DIM}│{_RST} {line}" if plain else f"{_DIM}│{_RST}")
    return _print


def diff_printer(print_fn):
    """``print_fn`` with the gutter when the glyph layout is active in this process."""
    return gutter_print(print_fn) if _ACTIVE else print_fn


def turn_footer(summary: str) -> str:
    """``─ 12.4s · read 3 files · edited 1 file +4 -0 · 7:02 AM`` closing each turn."""
    body = summary.lstrip("⋯ ").strip()
    clock = datetime.now().strftime("%-I:%M %p") if os.name != "nt" else datetime.now().strftime("%I:%M %p")
    return _take_gap() + (f"{_DIM}─ {body} · {clock}{_RST}" if body else f"{_DIM}─ {clock}{_RST}")


# ── live region (prompt_toolkit fragments, redrawn every frame) ─────────────────────────────

def _cwd_label() -> str:
    cwd = os.getenv("TERMINAL_CWD") or os.getcwd()
    home = os.path.expanduser("~")
    short = "~" + cwd[len(home):] if cwd == home or cwd.startswith(home + os.sep) else cwd
    from hermes_cli.status_bar_git import current_git_branch
    branch = current_git_branch(cwd)
    return f"{short} ({branch})" if branch else short


def activity_text(cli) -> str:
    """What the agent is doing: the classic spinner's text (kaomoji face or tool emoji included)."""
    if getattr(cli, "_command_running", False):
        return str(getattr(cli, "_command_status", "") or "")
    text = str(getattr(cli, "_spinner_text", "") or "").strip()
    return text or (t("cli.modern.working") if getattr(cli, "_agent_running", False) else "")


def _turn_elapsed(cli) -> str:
    started = getattr(cli, "_prompt_start_time", None)
    if started is None:
        return ""
    from cli import format_duration_compact
    return format_duration_compact(max(0.0, time.time() - float(started)))


def rule_style() -> str:
    """Composer rules are quiet chrome: the skin's session border, not the accent."""
    return f"fg:{_skin_hex('session_border', '#8B8682')}"


def _no_bg(frags: list) -> list:
    """The footer sits on the terminal background, not the classic status bar's fill."""
    return [(f"{style} bg:default".strip(), text) for style, text in frags]


def _fit(cli, frags: list, width: int) -> list:
    used = sum(cli._status_bar_display_width(text) for _, text in frags)
    if used <= width:
        return frags
    plain = "".join(text for _, text in frags)
    return [(rule_style(), cli._trim_status_bar_text(plain, width))]


def top_rule_fragments(cli) -> list:
    """``── ⠹ Running tests · 14s ─────────── calc helpers ─``: live status left, session title right."""
    width = max(10, cli._get_tui_terminal_width())
    rule, accent = rule_style(), f"fg:{_skin_hex('ui_accent', '#FFBF00')} bold"
    busy = getattr(cli, "_agent_running", False) or getattr(cli, "_command_running", False)
    left: list = []
    if busy:
        frame = _SPIN[int(time.monotonic() * 10) % len(_SPIN)]
        left = [(rule, "── "), (accent, frame + " "), ("", activity_text(cli))]
        # Classic's spinner suffix: turn time and the streamed-token count (``↓ 547 tok``).
        for extra in (_turn_elapsed(cli), cli._spinner_token_flow()):
            if extra:
                left.append(("class:status-bar-dim bg:default", f" · {extra}"))
        left.append((rule, " "))
    title = cli._get_status_bar_session_title()
    right = [(rule, " "), (f"fg:{_skin_hex('ui_label', '#DAA520')}", title), (rule, " ─")] if title else []
    used = sum(cli._status_bar_display_width(text) for _, text in left + right)
    if used >= width:
        right, used = [], sum(cli._status_bar_display_width(text) for _, text in left)
    return _fit(cli, left + [(rule, "─" * max(0, width - used))] + right, width)


def hint_pairs(cli) -> list[tuple[str, str]]:
    """Keys that do something right now, for the footer's right half."""
    if any(getattr(cli, attr, None) for attr in (
            "_approval_state", "_clarify_state", "_sudo_state", "_secret_state", "_connection_state",
            "_slash_confirm_state", "_model_picker_state", "_command_palette_state")):
        return []
    if getattr(cli, "_agent_running", False):
        enter = {"steer": "steer", "queue": "queue"}.get(getattr(cli, "busy_input_mode", ""), "interrupt")
        pairs = [("enter", t(f"cli.modern.hint_{enter}"))]
        if enter != "queue":
            pairs.append(("tab", t("cli.modern.hint_queue")))
        return pairs + [("ctrl+c", t("cli.modern.hint_stop"))]
    return [("/", t("cli.modern.hint_commands")), ("@", t("cli.modern.hint_files")), ("!", t("cli.modern.hint_shell"))]


def status_line_fragments(cli) -> list:
    """Footer under the composer: model · context gauge · cwd (branch) left, live key hints right.
    An explicit ``display.status_bar.fields`` list keeps the user's chosen segments on the left."""
    return _render_safely(_status_line_fragments, cli)


def _render_safely(render, cli) -> list:
    """Boundary for prompt_toolkit render callbacks: a bad frame degrades to a bare line."""
    try:
        return render(cli)
    except Exception:  # health: allow BLE001 -- a render callback must never take down the app frame
        logger.debug("%s failed", render.__name__, exc_info=True)
        return [("", f" {getattr(cli, 'model', '') or 'Hermes'}")]


def _status_line_fragments(cli) -> list:
    """The classic bar's segments (same fields, same width tiers, same ``display.status_bar.fields``
    filter), then cwd (branch) and the live key hints when there is room."""
    width = max(10, cli._get_tui_terminal_width())
    dim, strong = "class:status-bar-dim", "class:status-bar-strong"
    snapshot = cli._get_status_bar_snapshot()
    field_set = cli._get_status_bar_field_set()

    def _on(name):
        return field_set is None or name in field_set

    left: list = []
    for seg in cli._status_bar_segments(snapshot, width, field_set, cli._is_session_yolo_active(), styled=True):
        if left:
            left.append((dim, " · "))
        left.extend(seg)
    stash = cli._prompt_stash.indicator() if _on("stash") and hasattr(cli, "_prompt_stash") else ""
    if stash:  # a parked draft is never silently forgotten
        left += [(dim, " · "), (strong, stash)]
    battery = snapshot.get("battery_label") or ""  # only set while /statusbar battery is on
    if battery and _on("battery"):
        left[0:0] = [("", " "), (cli._battery_status_style(snapshot.get("battery_category", "dim")), battery),
                     (dim, " ·")]
    vim = cli._vim_mode_label()
    if vim:
        left += [(dim, " · "), (strong, vim)]
    right: list = []
    for key, text in hint_pairs(cli) if width >= 76 else []:
        if right:
            right.append((dim, " · "))
        right += [(strong, key), (dim, f" {text}")]
    used_left = sum(cli._status_bar_display_width(text) for _, text in left)
    used_right = sum(cli._status_bar_display_width(text) for _, text in right)
    room = width - used_left - used_right - 6
    if field_set is None and room >= 12:  # cwd takes whatever the hints leave, trimmed from the left
        cwd = _cwd_label()
        cwd = cwd if len(cwd) <= room else "…" + cwd[-(room - 1):]
        left += [(dim, " · "), (dim, cwd)]
        used_left += 3 + cli._status_bar_display_width(cwd)
    if right and used_left + used_right + 2 > width:
        right, used_right = [], 0
    pad = [("", " " * max(1, width - used_left - used_right - 1))] if right else []
    return _no_bg(_fit(cli, left + pad + right + ([("", " ")] if right else []), width))


def modern_input_rules(cli, kb):
    """The composer's rules for this layout (the top one carries live status), plus Tab-to-queue."""
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.layout import FormattedTextControl, Window

    top = Window(FormattedTextControl(lambda: _render_safely(top_rule_fragments, cli)),
                 height=lambda: cli._tui_input_rule_height("top"), wrap_lines=False)
    bottom = Window(char="─", height=lambda: cli._tui_input_rule_height("bottom"), style=rule_style)

    def _can_queue() -> bool:
        from prompt_toolkit.application import get_app
        from cli import _looks_like_slash_command
        from hermes_cli.cli_subagent_monitor import modal_prompt_active
        buf = get_app().current_buffer
        text = buf.text.strip()
        return bool(getattr(cli, "_agent_running", False) and text and buf.complete_state is None
                    and not _looks_like_slash_command(text) and not text.startswith("!")
                    and not modal_prompt_active(cli))

    @kb.add("tab", filter=Condition(_can_queue), eager=True)
    def _queue_while_busy(event):
        # Not _tui_handle_enter: its paste/continuation rules would turn this key into a newline.
        buf = event.app.current_buffer
        text, images = buf.text.strip(), list(cli._attached_images)
        cli._attached_images.clear()
        cli._tui_enter_while_busy(text, images, (text, images) if images else text, mode="queue")
        cli._inline_pastes(buf)
        buf.reset(append_to_history=True)
        event.app.invalidate()

    return top, bottom
