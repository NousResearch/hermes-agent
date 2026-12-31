"""Keyboard diff browser for the classic CLI: ``/diff pick``.

``/diff`` prints the working-tree diff; ``/diff pick`` opens the same diff in an overlay instead: a
file list (↑↓ pick, ↵ open), then the file's lines with a cursor (↑↓ move, ``v`` starts a range,
space saves the line or range). ``d`` closes the browser and puts every saved range, quoted with
its ``path:line`` location, into the composer as ONE draft; nothing is sent until the user submits
it. ``q``, Esc on the file list and Ctrl+C cancel: the saved ranges are dropped and the composer is
untouched. Without an interactive prompt (``hermes -q``, a piped run, the TUI's slash worker)
``/diff pick`` prints the plain diff, so scripted output never carries keyboard controls.

Parsing and the browser state are plain objects (``parse_unified_diff``, ``DiffBrowser``); the
mixin only wires them into the prompt_toolkit layout and keys, as ``cli_backtrack`` does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from agent.i18n import t
from hermes_cli.cli_backtrack_browse import pager_geometry
from hermes_cli.cli_panel import _Panel
from hermes_cli.cli_render import _clip_cells, _wrap_panel_text

_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_BORDER = "class:clarify-border"
_STYLES = {"add": "fg:ansigreen", "del": "fg:ansired", "ctx": "", "hunk": "class:clarify-hint", "meta": "class:clarify-hint"}
_SELECTABLE = frozenset(("add", "del", "ctx"))
_MARK = {"add": "+", "del": "-", "ctx": " "}


@dataclass(frozen=True)
class DiffLine:
    kind: str  # add | del | ctx | hunk | meta
    text: str  # without the +/-/space marker for add/del/ctx
    old: Optional[int] = None
    new: Optional[int] = None


@dataclass
class DiffFile:
    path: str
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def counts(self) -> tuple[int, int]:
        return (sum(1 for ln in self.lines if ln.kind == "add"), sum(1 for ln in self.lines if ln.kind == "del"))


def _strip_side(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"'):
        raw = raw[1:-1]
    return raw[2:] if raw[:2] in ("a/", "b/") else raw


def _header_path(header: str) -> str:
    """``diff --git a/x b/x`` -> ``x`` (the b side; the a side when b is missing)."""
    body = header[len("diff --git "):]
    half = body.rfind(" b/")
    return _strip_side(body[half + 1:] if half >= 0 else body)


def parse_unified_diff(text: str) -> list[DiffFile]:
    """Files of a ``git diff`` text, each with typed lines carrying old/new line numbers.
    Lines before the first ``diff --git`` header (a truncation note) are dropped."""
    files: list[DiffFile] = []
    current: Optional[DiffFile] = None
    old = new = 0
    in_hunk = False
    for raw in (text or "").splitlines():
        if raw.startswith("diff --git "):
            current, in_hunk = DiffFile(_header_path(raw)), False
            files.append(current)
            continue
        if current is None:
            continue
        match = _HUNK.match(raw)
        if match:
            old, new, in_hunk = int(match.group(1)), int(match.group(2)), True
            current.lines.append(DiffLine("hunk", raw))
        elif in_hunk and raw.startswith("+"):
            current.lines.append(DiffLine("add", raw[1:], None, new))
            new += 1
        elif in_hunk and raw.startswith("-"):
            current.lines.append(DiffLine("del", raw[1:], old, None))
            old += 1
        elif in_hunk and raw.startswith(" "):
            current.lines.append(DiffLine("ctx", raw[1:], old, new))
            old, new = old + 1, new + 1
        elif raw.startswith("+++ ") and raw[4:].strip() != "/dev/null":
            current.path = _strip_side(raw[4:])
        elif raw.startswith(("Binary files", "\\ No newline")):
            current.lines.append(DiffLine("meta", raw))
    return files


def _span(numbers: list[int]) -> str:
    return str(numbers[0]) if numbers[0] == numbers[-1] else f"{numbers[0]}-{numbers[-1]}"


def range_location(path: str, lines: list[DiffLine]) -> str:
    """``path:12``, ``path:12-14``; a range of removed lines only says so; a range spanning both
    sides names the old and the new line numbers."""
    olds = [ln.old for ln in lines if ln.old is not None]
    news = [ln.new for ln in lines if ln.new is not None]
    if news and not any(ln.kind == "del" for ln in lines):
        return t("cli.diff_browse.location_new", path=path, lines=_span(news))
    if olds and not news:
        return t("cli.diff_browse.location_removed", path=path, lines=_span(olds))
    return t("cli.diff_browse.location_both", path=path, old=_span(olds), new=_span(news))


@dataclass(frozen=True)
class SavedRange:
    file_index: int
    start: int
    end: int  # inclusive line indexes into DiffFile.lines


class DiffBrowser:
    """State of one ``/diff pick`` browse. ``mode`` is ``files`` (list) or ``lines`` (one file)."""

    def __init__(self, files: list[DiffFile], label: str):
        self.files, self.label = files, label
        self.mode = "files"
        self.file_cursor = 0
        self.line_cursor = 0
        self.anchor: Optional[int] = None
        self.saved: list[SavedRange] = []
        self._offset = 0
        self._page = 10

    # ---- navigation ------------------------------------------------------------------------
    @property
    def file(self) -> DiffFile:
        return self.files[self.file_cursor]

    def _selectable(self) -> list[int]:
        return [i for i, ln in enumerate(self.file.lines) if ln.kind in _SELECTABLE]

    def move(self, delta: int) -> None:
        if self.mode == "files":
            self.file_cursor = max(0, min(len(self.files) - 1, self.file_cursor + delta))
            return
        stops = self._selectable()
        if not stops:
            return
        here = min(range(len(stops)), key=lambda k: abs(stops[k] - self.line_cursor))
        self.line_cursor = stops[max(0, min(len(stops) - 1, here + delta))]

    def page(self, pages: int) -> None:
        self.move(pages * max(1, self._page - 1))

    def open_file(self, index: Optional[int] = None) -> None:
        if index is not None:
            self.file_cursor = max(0, min(len(self.files) - 1, index))
        self.mode, self.anchor, self._offset = "lines", None, 0
        stops = self._selectable()
        self.line_cursor = stops[0] if stops else 0

    def back(self) -> None:
        self.mode, self.anchor = "files", None

    def toggle_anchor(self) -> None:
        if self.mode == "lines" and self._selectable():
            self.anchor = None if self.anchor is not None else self.line_cursor

    def selection(self) -> tuple[int, int]:
        start = self.line_cursor if self.anchor is None else min(self.anchor, self.line_cursor)
        end = self.line_cursor if self.anchor is None else max(self.anchor, self.line_cursor)
        return start, end

    def toggle_save(self) -> None:
        """Save the cursor line (or the open range); saving an already saved range un-saves it."""
        if self.mode != "lines" or not self._selectable():
            return
        start, end = self.selection()
        picked = SavedRange(self.file_cursor, start, end)
        if picked in self.saved:
            self.saved.remove(picked)
        else:
            self.saved.append(picked)
        self.anchor = None

    def _saved_lines(self) -> set[int]:
        return {i for r in self.saved if r.file_index == self.file_cursor for i in range(r.start, r.end + 1)}

    # ---- draft -----------------------------------------------------------------------------
    def compose_draft(self) -> str:
        """One message quoting every saved range in file order, ending on a blank line so what the
        user types next starts a paragraph of its own instead of continuing the last quote.
        Empty when nothing is saved."""
        blocks = []
        for picked in sorted(self.saved, key=lambda r: (r.file_index, r.start)):
            diff_file = self.files[picked.file_index]
            lines = [ln for ln in diff_file.lines[picked.start:picked.end + 1] if ln.kind in _SELECTABLE]
            quoted = "\n".join(f"> {_MARK[ln.kind]}{ln.text}" for ln in lines)
            blocks.append(f"{range_location(diff_file.path, lines)}\n{quoted}\n")
        return "\n".join(blocks) + "\n" if blocks else ""

    # ---- render ----------------------------------------------------------------------------
    def _file_rows(self, inner: int) -> list[tuple[str, str]]:
        rows = []
        for index, diff_file in enumerate(self.files):
            added, removed = diff_file.counts
            marks = sum(1 for r in self.saved if r.file_index == index)
            tail = f"  +{added} -{removed}" + (f"  ● {marks}" if marks else "")
            text = _clip_cells(diff_file.path, max(8, inner - len(tail) - 2)) + tail
            rows.append(("reverse bold" if index == self.file_cursor else "", text))
        return rows

    def _line_rows(self, inner: int) -> list[tuple[str, str]]:
        start, end = self.selection()
        saved = self._saved_lines()
        rows = []
        for index, ln in enumerate(self.file.lines):
            if ln.kind in _SELECTABLE:
                gutter = f"{'' if ln.old is None else ln.old:>5}{'' if ln.new is None else ln.new:>5} "
                text = f"{'●' if index in saved else ' '}{gutter}{_MARK[ln.kind]}{ln.text}"
            else:
                text = ln.text
            style = _STYLES[ln.kind]
            if ln.kind in _SELECTABLE and start <= index <= end:
                style = f"{style} reverse" + (" bold" if index == self.line_cursor else "")
            rows.append((style, _clip_cells(text.expandtabs(4), inner)))
        return rows

    def render(self, reserved_below: int) -> list:
        inner, _ = pager_geometry(reserved_below)
        if self.mode == "files":
            hint = t("cli.diff_browse.files_hint", count=len(self.saved))
            title = t("cli.diff_browse.files_title", label=self.label, count=len(self.files))
        else:
            hint = t("cli.diff_browse.lines_hint", count=len(self.saved))
            title = f"{self.file.path} ({self.file_cursor + 1}/{len(self.files)})"
        hint_rows = _wrap_panel_text(hint, inner)
        inner, visible = pager_geometry(reserved_below, len(hint_rows))
        rows = self._file_rows(inner) if self.mode == "files" else self._line_rows(inner)
        focus = self.file_cursor if self.mode == "files" else self.line_cursor
        if focus < self._offset:
            self._offset = focus
        elif focus >= self._offset + visible:
            self._offset = focus - visible + 1
        self._offset = max(0, min(self._offset, max(0, len(rows) - visible)))
        self._page = visible
        panel = _Panel(_BORDER, inner + 2, _clip_cells(title, inner - 2), "class:clarify-title")
        for style, text in rows[self._offset:self._offset + visible]:
            panel.row(style, text)
        for row in hint_rows:
            panel.row("class:clarify-hint", row)
        return panel.close()


def open_diff_browser(cli, diff_text: str, label: str) -> bool:
    """Open the browser over ``diff_text``. False (nothing opened) without an interactive prompt or
    without a file to show: the caller prints the plain diff instead."""
    if getattr(cli, "_app", None) is None:
        return False
    files = [f for f in parse_unified_diff(diff_text) if f.lines]
    if not files:
        return False
    cli._diff_browser = DiffBrowser(files, label)
    cli._invalidate(min_interval=0.0)
    return True


def _append_to_composer(app, draft: str) -> None:
    """Put the draft into the composer, after anything already typed there; never submits."""
    buf = app.current_buffer
    text = f"{buf.text.rstrip()}\n\n{draft}" if buf.text.strip() else draft
    buf.text = text
    buf.cursor_position = len(text)


class CLIDiffBrowseMixin:
    """Wires ``DiffBrowser`` into the classic CLI's layout and keys (bound before CLITuiMixin)."""

    _diff_browser: Optional[DiffBrowser] = None
    _diff_browse_widget = None

    def _close_diff_browser(self, event=None, *, keep: bool = False) -> None:
        from cli import _cprint
        browser, self._diff_browser = self._diff_browser, None
        if browser is not None and keep and browser.saved and event is not None:
            # The draft is the user's to edit, not a paste: keep it in full instead of collapsing it
            # into a ``[Pasted text #N]`` placeholder.
            self._skip_paste_collapse = True
            _append_to_composer(event.app, browser.compose_draft())
            _cprint(f"  {t('cli.diff_browse.drafted', count=len(browser.saved))}")
        elif browser is not None and browser.saved:
            _cprint(f"  {t('cli.diff_browse.cancelled', count=len(browser.saved))}")
        self._invalidate(min_interval=0.0)  # ty: ignore[missing-attribute]

    def _diff_browse_fragments(self):
        from hermes_cli.cli_tui_mixin import _PANEL_RESERVED_BELOW
        return self._diff_browser.render(_PANEL_RESERVED_BELOW) if self._diff_browser else []

    def _diff_browse_act(self, action) -> None:
        if self._diff_browser is not None:
            action(self._diff_browser)
            self._invalidate(min_interval=0.0)  # ty: ignore[missing-attribute]

    def _diff_browse_enter(self, browser: DiffBrowser) -> None:
        if browser.mode == "files":
            browser.open_file()
        else:
            browser.toggle_save()

    def _diff_browse_escape(self, event) -> None:
        browser = self._diff_browser
        if browser is not None and browser.mode == "lines":
            return self._diff_browse_act(DiffBrowser.back)
        return self._close_diff_browser(event)

    def _diff_browse_step_file(self, browser: DiffBrowser, delta: int) -> None:
        browser.open_file(browser.file_cursor + delta)

    def _get_extra_tui_widgets(self) -> list:
        extra = super()._get_extra_tui_widgets()  # ty: ignore[missing-attribute]
        return [self._diff_browse_widget, *extra] if self._diff_browse_widget is not None else extra

    def _tui_build_layout(self, kb):
        overlay = self._tui_overlay_widget  # ty: ignore[missing-attribute]
        self._diff_browse_widget = overlay(self._diff_browse_fragments, "_diff_browser")
        return super()._tui_build_layout(kb)  # ty: ignore[missing-attribute]

    def _tui_handle_ctrl_c(self, event):
        if self._diff_browser is not None:
            return self._close_diff_browser(event)
        return super()._tui_handle_ctrl_c(event)  # ty: ignore[missing-attribute]

    def _tui_build_key_bindings(self):
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.keys import Keys
        kb = super()._tui_build_key_bindings()  # ty: ignore[missing-attribute]
        browsing = Condition(lambda: self._diff_browser is not None)
        act = self._diff_browse_act
        # Every other key is swallowed: typing must never leak into the composer behind the panel.
        kb.add(Keys.Any, filter=browsing)(lambda event: None)
        kb.add(Keys.BracketedPaste, filter=browsing, eager=True)(lambda event: None)
        for keys, handler in (
                (("up",), lambda event: act(lambda b: b.move(-1))), (("k",), lambda event: act(lambda b: b.move(-1))),
                (("down",), lambda event: act(lambda b: b.move(1))), (("j",), lambda event: act(lambda b: b.move(1))),
                (("pageup",), lambda event: act(lambda b: b.page(-1))),
                (("pagedown",), lambda event: act(lambda b: b.page(1))),
                (("right",), lambda event: act(lambda b: b.open_file() if b.mode == "files" else None)),
                (("l",), lambda event: act(lambda b: b.open_file() if b.mode == "files" else None)),
                (("left",), lambda event: act(DiffBrowser.back)), (("h",), lambda event: act(DiffBrowser.back)),
                (("n",), lambda event: act(lambda b: self._diff_browse_step_file(b, 1))),
                (("p",), lambda event: act(lambda b: self._diff_browse_step_file(b, -1))),
                (("v",), lambda event: act(DiffBrowser.toggle_anchor)),
                ((" ",), lambda event: act(DiffBrowser.toggle_save)),
                (("d",), lambda event: self._close_diff_browser(event, keep=True)),
                (("q",), lambda event: self._close_diff_browser(event)),
                (("c-d",), lambda event: self._close_diff_browser(event))):  # never exit from the browser
            kb.add(*keys, filter=browsing)(handler)
        kb.add("enter", filter=browsing, eager=True)(lambda event: act(self._diff_browse_enter))
        kb.add("escape", filter=browsing, eager=True)(self._diff_browse_escape)
        return kb
