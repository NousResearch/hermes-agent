"""Streaming output, reasoning preview, tool progress callbacks, and busy-command spinner for the interactive CLI

Mixin split out of ``cli.py``; bound onto ``HermesCLI`` via the MRO. cli.py-internal
symbols are imported LAZILY inside each method (``from cli import ...``) — the mixin
never imports ``cli`` at module load time (import cycle).
"""

from __future__ import annotations

import functools
import json
import re
import shutil
import textwrap
import threading
import time
import weakref

from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from rich.markup import escape as _escape

from agent.i18n import t
from agent.think_scrubber import THINK_CLOSE_TAGS, THINK_OPEN_TAGS

# Model-generated reasoning tags: suppressed during streaming (they'd display as raw XML;
# the agent strips them from final_response too) unless show_reasoning routes them to the box.
_OPEN_TAGS = THINK_OPEN_TAGS
_CLOSE_TAGS = THINK_CLOSE_TAGS
_MAX_CLOSE_TAG_LEN = max(len(t) for t in _CLOSE_TAGS)

# Ordered (prefix, catalog key) rows for _slow_command_status — first match wins; the key is
# resolved through t() at call time so the active language applies.
_SLOW_COMMAND_STATUS = (
    ("/skills search", "cli.stream.busy_skills_search"), ("/skills browse", "cli.stream.busy_skills_browse"),
    ("/skills inspect", "cli.stream.busy_skills_inspect"), ("/skills install", "cli.stream.busy_skills_install"),
    ("/skills", "cli.stream.busy_skills"), ("/browser", "cli.stream.busy_browser"))
_SLOW_COMMAND_STATUS_EXACT = {
    "/reload mcp": "cli.stream.busy_reload_mcp",
    "/reload skills": "cli.stream.busy_reload_skills"}


def _thinking_prefix() -> str:
    """``  [thinking] `` — the reasoning-preview label; also measured for wrap width."""
    return f"  {t('cli.stream.thinking_label')} "


def _terminal_columns(default: int = 80) -> int:
    try:
        return shutil.get_terminal_size().columns
    except Exception:
        return default


def _pop_call_entry(entries_by_name: dict, name, call_id):
    """Remove and return what ``tool.started`` stored under ``name`` for ``call_id``, else the oldest
    entry stored without one (a runtime that projects no call id); None when none matches. Parallel
    same-name calls need not complete oldest first, and a completion whose start was never projected
    must not take another call's entry."""
    entries = entries_by_name.get(name)
    if not entries:
        return None
    index = next((i for i, (entry_id, _value) in enumerate(entries) if not call_id or entry_id == call_id), None)
    if index is None:
        index = next((i for i, (entry_id, _value) in enumerate(entries) if not entry_id), None)
    if index is None:
        return None
    _entry_id, value = entries.pop(index)
    if not entries:
        del entries_by_name[name]
    return value


class _StreamOutput:
    """The one owner of who may paint the reply stream, and change its shared state, right now.

    Every display callback an agent worker calls runs under ``lock`` (re-entrant: ``_stream_delta(None)``
    and ``_on_tool_gen_start`` flush inside it), and not at all on a thread in ``sealed``: the worker of
    an interrupted turn the CLI settled without it. Sealing never waits for that worker, which may be
    stuck: while it holds the lock mid-paint, the settlement's flush is ``owed`` and runs at its
    outermost release, so the rest of that paint lands in the box above the one footer, and no later
    turn's reset can come between. ``mutex`` makes seal-try-owe and check-owed-release atomic, so no
    release slips between a failed try and the owed flag.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.mutex = threading.Lock()
        self.sealed = weakref.WeakSet()
        self.owed = None  # the settlement flush the lock holder runs before it lets go
        self.depth = 0  # the holder's nesting; written only while holding ``lock``

    @contextmanager
    def held(self):
        self.lock.acquire()
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if self.depth:
                self.lock.release()
            else:
                self._release()

    def admits(self) -> bool:
        return threading.current_thread() not in self.sealed

    def seal(self, thread: threading.Thread, flush) -> None:
        """Nothing *thread* paints from now on reaches the screen; *flush* closes its box now, or when
        the paint *thread* is in the middle of ends."""
        with self.mutex:
            self.sealed.add(thread)
            self.owed = flush
            if not self.lock.acquire(blocking=False):
                return
        self._release()

    def _release(self) -> None:
        """The outermost release: run any owed flush first, still holding the lock."""
        try:
            while True:
                with self.mutex:
                    owed, self.owed = self.owed, None
                    if owed is None:
                        self.lock.release()
                        return
                self.depth += 1
                try:
                    owed()
                finally:
                    self.depth -= 1
        except BaseException:
            self.lock.release()
            raise


def _stream_output(cli) -> _StreamOutput:
    output = cli.__dict__.get("_stream_output")
    return output if output is not None else cli.__dict__.setdefault("_stream_output", _StreamOutput())


def worker_output(paint):
    """A display callback an agent worker calls: runs under the CLI's ``_StreamOutput`` lock, and not
    at all on a worker thread the CLI already sealed (``_seal_stream_writer``)."""
    @functools.wraps(paint)
    def gated(cli, *args, **kwargs) -> None:
        output = _stream_output(cli)
        with output.held():
            if output.admits():
                paint(cli, *args, **kwargs)
    return gated


class CLIStreamMixin:
    """Streaming output, reasoning preview, tool progress callbacks, and busy-command spinner for the interactive CLI"""

    @worker_output
    def _on_thinking(self, text: str) -> None:
        """Called by agent when thinking starts/stops. Updates TUI spinner."""
        if getattr(getattr(self, "agent", None), "_mute_notification_reply", False):
            return
        from gateway.warning_notifications import DiagnosticText, render_notification
        def show():
            if not text:
                self._flush_reasoning_preview(force=True)
            # The end of a model call never blanks the reply's unfinished line: it stays on the
            # spinner until that line prints (else a short reply flashed or never showed at all).
            if text or getattr(self, "_spinner_text", "") != getattr(self, "_stream_preview", None):
                self._spinner_text = text or ""
            self._tool_start_time = 0.0  # clear tool timer when switching to thinking
            self._invalidate()
        render_notification(show, platform="cli", diagnostic=isinstance(text, DiagnosticText),
                            user_config=getattr(getattr(self, "agent", None), "_notification_config", None))

    def _on_notice(self, notice) -> None:
        """Queue an out-of-band AgentNotice for rendering at the next clean boundary.

        Notices fire mid-turn (cold-start seed, per-turn _capture_credits); printing immediately
        races the stream and buries the line behind the prompt. Flushed by _flush_credit_notices()
        after run_conversation returns. Fail-soft.
        """
        try:
            text = getattr(notice, "text", "") or ""
            if getattr(getattr(self, "agent", None), "_mute_notification_reply", False):
                return
            if not text:
                return
            level = getattr(notice, "level", "info") or "info"
            from gateway.warning_notifications import is_diagnostic_notice, render_notification
            def queue_notice():
                if not hasattr(self, "_pending_credit_notices"):
                    self._pending_credit_notices = []
                self._pending_credit_notices.append((level, text))
            render_notification(queue_notice, platform="cli", diagnostic=is_diagnostic_notice(notice),
                                user_config=getattr(getattr(self, "agent", None), "_notification_config", None))
        except Exception:
            pass

    @worker_output
    def _flush_credit_notices(self) -> None:
        """Print queued credit notices as level-colored lines at turn end (after
        run_conversation) where _cprint paints cleanly above the prompt."""
        from cli import _DIM, _RST, _cprint
        try:
            pending = getattr(self, "_pending_credit_notices", None)
            if not pending:
                return
            self._pending_credit_notices = []
            colors = {"error": "\033[31m", "warn": "\033[33m", "success": "\033[32m", "info": _DIM}
            for level, text in pending:
                _cprint(f"  {colors.get(level, _DIM)}{text}{_RST}")
        except Exception:
            pass

    def _on_notice_clear(self, key: str, scope: str | None = None) -> None:
        """No-op for the REPL (lines are printed, no persistent slot to wipe); kept so the
        agent's clear callback is bound symmetrically with the show callback."""
        return

    def _current_reasoning_callback(self):
        """Return the active reasoning display callback for the current mode."""
        if self.show_reasoning and self.streaming_enabled:
            return self._stream_reasoning_delta
        if self.verbose and not self.show_reasoning:
            return self._on_reasoning
        return None

    def _emit_reasoning_preview(self, reasoning_text: str) -> None:
        """Render a buffered reasoning preview as a single [thinking] block."""
        from cli import _DIM, _RST, _cprint
        preview_text = reasoning_text.strip()
        if not preview_text:
            return
        wrap_width = max(30, _terminal_columns() - len(_thinking_prefix()) - 2)
        paragraphs = []
        for paragraph in re.split(r"\n\s*\n+", preview_text.replace("\r\n", "\n")):
            compact = " ".join(line.strip() for line in paragraph.splitlines() if line.strip())
            if compact:
                paragraphs.append(textwrap.fill(compact, width=wrap_width))
        preview_text = "\n".join(paragraphs)
        if not preview_text:
            return
        if self.verbose:
            _cprint(f"{_DIM}{_thinking_prefix()}{preview_text}{_RST}")
            return
        lines = preview_text.splitlines()
        if len(lines) > 5:
            preview = "\n".join(lines[:5]) + f"\n  {t('cli.stream.thinking_more_lines', count=len(lines) - 5)}"
        else:
            preview = preview_text
        _cprint(f"{_DIM}{_thinking_prefix()}{preview}{_RST}")

    def _flush_reasoning_preview(self, *, force: bool = False) -> None:
        """Flush buffered reasoning text at natural boundaries.

        Some providers stream reasoning in tiny word/punctuation chunks; buffering keeps the
        preview path from printing one `[thinking]` line per token.
        """
        buf = getattr(self, "_reasoning_preview_buf", "")
        if not buf:
            return
        target_width = max(40, _terminal_columns() - len(_thinking_prefix()) - 4)
        flush_text = ""
        if force:
            flush_text, buf = buf, ""
        else:
            line_break = buf.rfind("\n")
            min_newline_flush = max(16, target_width // 3)
            if line_break != -1 and (
                line_break >= min_newline_flush
                or buf.endswith(("\n\n", ".\n", "!\n", "?\n", ":\n"))):
                flush_text, buf = buf[: line_break + 1], buf[line_break + 1 :]
            elif len(buf) >= target_width:
                search_start = max(20, target_width // 2)
                search_end = min(
                    len(buf), max(target_width + (target_width // 3), target_width + 8))
                cut = max(
                    buf.rfind(b, search_start, search_end)
                    for b in (" ", "\t", ".", "!", "?", ",", ";", ":"))
                if cut != -1:
                    flush_text, buf = buf[: cut + 1], buf[cut + 1 :]

        self._reasoning_preview_buf = buf.lstrip() if flush_text else buf
        if flush_text:
            self._emit_reasoning_preview(flush_text)

    def _format_submitted_user_message_preview(self, user_input: str) -> str:
        """Format the submitted user-message scrollback preview."""
        from cli import _accent_hex, datetime
        ts_suffix = (
            f" [dim]{datetime.now().strftime(getattr(self, 'timestamp_format', '%H:%M'))}[/]"
            if getattr(self, "show_timestamps", False) else "")
        lines = user_input.split("\n")
        from hermes_cli.cli_modern_layout import is_modern, prompt_glyph
        mark = _escape(prompt_glyph()) if is_modern(self) else "●"
        if len(lines) <= 1:
            return f"[bold {_accent_hex()}]{mark}[/] [bold]{_escape(user_input)}[/]{ts_suffix}"

        first_lines = max(1, int(getattr(self, "user_message_preview_first_lines", 2)))
        last_lines = max(0, int(getattr(self, "user_message_preview_last_lines", 2)))
        head = lines[:first_lines]
        tail_count = min(last_lines, max(0, len(lines) - len(head)))
        tail = lines[-tail_count:] if tail_count else []
        hidden_middle_count = len(lines) - len(head) - len(tail)
        if hidden_middle_count < 0:
            hidden_middle_count = 0
            tail = []

        preview_lines = [f"[bold {_accent_hex()}]{mark}[/] [bold]{_escape(head[0])}[/]{ts_suffix}"]
        preview_lines.extend(f"[bold]{_escape(line)}[/]" for line in head[1:])
        if hidden_middle_count > 0:
            key = "cli.stream.preview_more_lines_one" if hidden_middle_count == 1 else "cli.stream.preview_more_lines_other"
            preview_lines.append(f"[dim]{_escape(t(key, count=hidden_middle_count))}[/]")
        preview_lines.extend(f"[bold]{_escape(line)}[/]" for line in tail)
        return "\n".join(preview_lines)

    def _expand_paste_references(self, text: str | None) -> str:
        """Expand [Pasted text #N -> file] placeholders into file contents."""
        from cli import logger
        if not isinstance(text, str) or "[Pasted text #" not in text:
            return text or ""
        paste_ref_re = re.compile(r'\[Pasted text #\d+: \d+ lines \u2192 (.+?)\]')

        def _expand_ref(match):
            path = Path(match.group(1))
            # try/except rather than path.exists(): the paste file may be deleted between
            # check and read (TOCTOU), silently dropping the input.
            try:
                # See #17666.
                return path.read_text(encoding="utf-8-sig")
            except OSError:
                logger.warning("Paste file gone or unreadable, returning placeholder: %s", path)
                return match.group(0)

        return paste_ref_re.sub(_expand_ref, text)

    def _print_user_message_preview(self, user_input: str) -> None:
        """Render a user message using the normal chat scrollback style."""
        from cli import ChatConsole, _accent_hex, _cprint
        from agent.completion_notices.rendering import TimelineNotification
        if isinstance(user_input, TimelineNotification):
            from gateway.warning_notifications import render_notification
            render_notification(lambda: ChatConsole().print(f"[dim]◈ {_escape(user_input.display_text)}[/dim]"),
                                platform="cli", diagnostic=user_input.notification_category == "diagnostic")
            return
        modern = getattr(self, "_modern_layout", False)
        if modern:
            from hermes_cli.cli_modern_layout import separator
            _cprint("\n" + separator(True))
        else:
            ChatConsole().print(f"[{_accent_hex()}]{'─' * 40}[/]")
        text = str(user_input or "")
        if "\n" in text:
            # soft_wrap in the glyph layout: the terminal wraps a long prompt, so a resize re-flows it.
            ChatConsole().print(self._format_submitted_user_message_preview(text), soft_wrap=modern)
        elif modern:
            from hermes_cli.cli_modern_layout import user_echo_markup
            ChatConsole().print(user_echo_markup(text, _accent_hex()), soft_wrap=True)
        else:
            ChatConsole().print(f"[bold {_accent_hex()}]●[/] [bold]{_escape(text)}[/]")
        if modern:
            from hermes_cli.cli_modern_layout import closing_separator
            _cprint(closing_separator(True))

    @worker_output
    def _stream_reasoning_delta(self, text: str) -> None:
        """Stream reasoning tokens into a dim box above the response.

        Opened on the first token, closed when content arrives (_emit_stream_text). Once the
        response box is open further reasoning is suppressed — a late thinking block (e.g. after
        an interrupt) would otherwise draw a reasoning box inside the response box.
        """
        from cli import _DIM, _RST, _cprint
        if not text:
            return
        self._reasoning_shown_this_turn = True
        if getattr(self, "_stream_box_opened", False):
            return
        if getattr(self, "_modern_layout", False):
            from hermes_cli.cli_modern_layout import reasoning_text_line, separator
            if not getattr(self, "_reasoning_box_opened", False):
                self._reasoning_box_opened, self._reasoning_started_at = True, time.monotonic()
                self._reasoning_buf = ""
                _cprint("\n" + separator(False))
            self._reasoning_buf = getattr(self, "_reasoning_buf", "") + text
            # Live, as classic: complete lines now, long partial lines force-flushed.
            while "\n" in self._reasoning_buf:
                line, self._reasoning_buf = self._reasoning_buf.split("\n", 1)
                _cprint(reasoning_text_line(line))
            if len(self._reasoning_buf) > 80:
                _cprint(reasoning_text_line(self._reasoning_buf))
                self._reasoning_buf = ""
            return
        if not getattr(self, "_reasoning_box_opened", False):
            self._reasoning_box_opened = True
            w = self._scrollback_box_width()
            r_label = f" {t('cli.chat.reasoning_label')} "
            r_fill = w - 2 - len(r_label)
            _cprint(f"\n{_DIM}┌─{r_label}{'─' * max(r_fill - 1, 0)}┐{_RST}")

        self._reasoning_buf = getattr(self, "_reasoning_buf", "") + text
        # Emit complete lines; force-flush long partial lines so reasoning is visible in
        # real-time even without newlines.
        while "\n" in self._reasoning_buf:
            line, self._reasoning_buf = self._reasoning_buf.split("\n", 1)
            _cprint(f"{_DIM}{line}{_RST}")
        if len(self._reasoning_buf) > 80:
            _cprint(f"{_DIM}{self._reasoning_buf}{_RST}")
            self._reasoning_buf = ""

    @worker_output
    def _worker_status_print(self, *args, **kwargs) -> None:
        """``agent._print_fn``: the agent's own status lines, which a sealed worker no longer paints. Other
        surfaces' turns (``paint_viewer_turn``) and process notices call ``_agent_status_print`` itself."""
        self._agent_status_print(*args, **kwargs)

    def _agent_status_print(self, *args, **kwargs) -> None:
        """Status lines for the interactive CLI (subagent completion ``✓ [set n · i/N]``,
        background-process notices, spinner ``print_above`` text) arrive from other threads at any moment. While
        a response or reasoning box is being streamed they are HELD and released at the box footer, so a line
        never lands between two paragraphs of the reply. Outside a box they print immediately."""
        from cli import _cprint
        text = kwargs.get("sep", " ").join(str(a) for a in args)
        if getattr(self, "_stream_box_live", False) or getattr(self, "_reasoning_box_opened", False):
            self._held_status_lines = getattr(self, "_held_status_lines", []) + [text]
            return
        _cprint(text)

    def _release_held_status_lines(self) -> None:
        """Print status lines held while a box was open (called right after a box footer)."""
        from cli import _cprint
        held, self._held_status_lines = getattr(self, "_held_status_lines", []), []
        for line in held:
            _cprint(line)

    def _close_reasoning_box(self) -> None:
        """Close the live reasoning box if it's open (renders the buffered reasoning tail)."""
        from cli import _DIM, _RST, _cprint
        if not getattr(self, "_reasoning_box_opened", False):
            return
        if getattr(self, "_modern_layout", False):
            from hermes_cli.cli_modern_layout import closing_separator, reasoning_text_line, thought_line
            if getattr(self, "_reasoning_buf", ""):
                _cprint(reasoning_text_line(self._reasoning_buf))
            started = getattr(self, "_reasoning_started_at", 0.0)
            _cprint(thought_line(time.monotonic() - started if started else None))
            _cprint(closing_separator(False))
            self._reasoning_buf, self._reasoning_box_opened = "", False
            if not getattr(self, "_stream_box_live", False):
                self._release_held_status_lines()
            return
        buf = getattr(self, "_reasoning_buf", "")
        if buf:
            _cprint(f"{_DIM}{buf}{_RST}")
            self._reasoning_buf = ""
        w = self._scrollback_box_width()
        _cprint(f"{_DIM}└{'─' * (w - 2)}┘{_RST}")
        self._reasoning_box_opened = False
        if not getattr(self, "_stream_box_live", False):
            self._release_held_status_lines()

    @property
    def _streamed_text_this_turn(self) -> str:
        return self._turn_stream.getvalue()

    @_streamed_text_this_turn.setter
    def _streamed_text_this_turn(self, value: str) -> None:
        self._turn_stream = StringIO()
        self._turn_stream.write(value)

    @worker_output
    def _stream_delta(self, text) -> None:
        """Line-buffered streaming callback for real-time token rendering.

        Emits complete lines via _cprint (reliable under prompt_toolkit's patch_stdout);
        reasoning tags are suppressed, or routed to the reasoning box when show_reasoning is on.
        ``None`` = intermediate turn boundary (tools about to run): flush boxes and reset state.
        """
        if text is None:
            self._flush_stream()
            self._reset_stream_state()
            return
        if not text:
            return
        self._stream_started = True
        self._stream_prefilt = getattr(self, "_stream_prefilt", "") + text

        # Open tags only count at a "block boundary" (stream start / after a newline plus
        # optional whitespace) so prose that *mentions* a tag — "(/think not producing
        # <think> tags)" — is not swallowed. _stream_last_was_newline tracks the boundary.
        if not hasattr(self, "_stream_last_was_newline"):
            self._stream_last_was_newline = True

        if not getattr(self, "_in_reasoning_block", False):
            # Lowercased view catches mixed-case variants (<Think>, <THINKING>, …).
            prefilt_lower = self._stream_prefilt.lower()
            for tag in _OPEN_TAGS:
                tag_lower = tag.lower()
                search_start = 0
                while True:
                    idx = prefilt_lower.find(tag_lower, search_start)
                    if idx == -1:
                        break
                    preceding = self._stream_prefilt[:idx]
                    # Boundary: only whitespace since the last newline — or, with no newline
                    # buffered yet, since the last emit (which must have ended a line).
                    is_block_boundary = preceding[preceding.rfind("\n") + 1:].strip() == "" and (
                        "\n" in preceding or getattr(self, "_stream_last_was_newline", True))
                    if is_block_boundary:
                        if preceding:
                            self._emit_stream_text(preceding)
                            self._stream_last_was_newline = preceding.endswith("\n")
                        self._in_reasoning_block = True
                        self._stream_prefilt = self._stream_prefilt[idx + len(tag):]
                        break
                    search_start = idx + 1
                if getattr(self, "_in_reasoning_block", False):
                    break

            if not getattr(self, "_in_reasoning_block", False):
                # Hold back a possible partial open tag at the end (case-insensitive).
                safe = self._stream_prefilt
                for tag in _OPEN_TAGS:
                    tag_lower = tag.lower()
                    for i in range(1, len(tag)):
                        if prefilt_lower.endswith(tag_lower[:i]):
                            safe = self._stream_prefilt[:-i]
                            break
                if safe:
                    self._emit_stream_text(safe)
                    self._stream_last_was_newline = safe.endswith("\n")
                    self._stream_prefilt = self._stream_prefilt[len(safe):]
                return

        # Inside a reasoning block — look for a close tag; keep accumulating because close tags
        # can arrive split across tokens ("</REASONING_SCRATCH" + "PAD>...").
        if getattr(self, "_in_reasoning_block", False):
            prefilt_lower = self._stream_prefilt.lower()
            for tag in _CLOSE_TAGS:
                idx = prefilt_lower.find(tag.lower())
                if idx != -1:
                    self._in_reasoning_block = False
                    if self.show_reasoning:
                        inner = self._stream_prefilt[:idx]
                        if inner:
                            self._stream_reasoning_delta(inner)
                    after = self._stream_prefilt[idx + len(tag):]
                    self._stream_prefilt = ""
                    if after:  # re-filter: the remainder could contain another open tag
                        self._stream_delta(after)
                    return
            # Stream reasoning live when show_reasoning is on; keep only a possible partial
            # close-tag tail.
            if len(self._stream_prefilt) > _MAX_CLOSE_TAG_LEN:
                if self.show_reasoning:
                    self._stream_reasoning_delta(self._stream_prefilt[:-_MAX_CLOSE_TAG_LEN])
                self._stream_prefilt = self._stream_prefilt[-_MAX_CLOSE_TAG_LEN:]
            return

    def _emit_stream_line(self, printed_line: str, *, source_row: str | None = None) -> None:
        """Print one response line with the skin's true-color text escape (if any).

        ``source_row`` is the same row before markdown stripping: with ``final_response_markdown:
        strip`` the fence markers are gone from what prints, and only the source can still say
        whether a row is code."""
        from cli import _RST, _STREAM_PAD, _cprint
        _tc = getattr(self, "_stream_text_ansi", "")
        rows = [printed_line]
        # display.answer_wrap: "word" (default) breaks prose onto word boundaries itself instead of
        # letting the terminal cut at the last cell, in both layouts. Code fences, indented code
        # and table rows are left whole, and a resize no longer re-flows these rows.
        if getattr(self, "_answer_wrap_word", False):
            from cli import _terminal_width_for_streaming
            from hermes_cli.cli_modern_layout import wrap_stream_row
            rows, self._wrap_in_fence = wrap_stream_row(
                printed_line, _terminal_width_for_streaming(), source_row=source_row,
                fence=getattr(self, "_wrap_in_fence", None))
        for row in rows:
            _cprint(f"{_STREAM_PAD}{_tc}{row}{_RST}" if _tc else f"{_STREAM_PAD}{row}")

    def _flush_stream_table_buf(self) -> None:
        """Emit the held table block re-aligned as a whole. Cell-level markdown is stripped FIRST
        so the realigner pads to the final visible width, not the marker-decorated width."""
        from cli import (
            _strip_markdown_syntax, _terminal_width_for_streaming, realign_markdown_tables)
        buf = self._stream_table_buf
        self._stream_table_buf = []
        self._in_stream_table = False
        if not buf:
            return
        joined = "\n".join(buf)
        if self.final_response_markdown == "strip":
            joined = _strip_markdown_syntax(joined)
        block = realign_markdown_tables(joined, _terminal_width_for_streaming())
        for ln in block.split("\n"):
            self._emit_stream_line(ln)

    def _emit_stream_text(self, text: str) -> None:
        """Emit filtered text to the streaming display."""
        from agent.markdown_tables import is_table_divider, looks_like_table_row
        from cli import (
            HermesCLI, _ACCENT, _RST, _STREAM_PARTIAL_PREVIEW_LEN, _cprint, _strip_markdown_syntax, datetime)
        if not text:
            return
        # Close a still-open reasoning box on the first content token so the answer streams
        # token-by-token; _close_reasoning_box renders the reasoning tail first, so ordering holds.
        self._close_reasoning_box()

        # Open the response box header on the very first visible text
        if not self._stream_box_opened:
            text = text.lstrip("\n")
            if not text:
                return
            self._stream_box_opened = True
            self._stream_box_live = True  # header drawn; cleared at the footer
            try:
                from hermes_cli.skin_engine import get_active_skin
                _skin = get_active_skin()
                label = _skin.get_branding("response_label", "☤ Hermes")
                _text_hex = _skin.get_color("banner_text", "#FFF8DC")
            except Exception:
                label = "☤ Hermes"
                _text_hex = "#FFF8DC"
            try:  # true-color escape so streamed text matches the Rich Panel appearance
                _r, _g, _b = (int(_text_hex[i:i + 2], 16) for i in (1, 3, 5))
                self._stream_text_ansi = f"\033[38;2;{_r};{_g};{_b}m"
            except (ValueError, IndexError):
                self._stream_text_ansi = ""
            if self.show_timestamps:
                label = f"{label} {datetime.now().strftime(getattr(self, 'timestamp_format', '%H:%M'))}"
            if getattr(self, "_modern_layout", False):
                from hermes_cli.cli_modern_layout import answer_label
                _cprint(answer_label(datetime.now().strftime(getattr(self, 'timestamp_format', '%H:%M'))
                                     if self.show_timestamps else ""))
            else:
                w = self._scrollback_box_width()
                fill = w - 2 - HermesCLI._status_bar_display_width(label)
                _cprint(f"\n{_ACCENT}╭─{label}{'─' * max(fill - 1, 0)}╮{_RST}")

        # Turn-level record of what actually reached the screen; survives _reset_stream_state at
        # tool-call boundaries so an interrupted reply isn't re-rendered as a Panel (#65666).
        # Append without copying the entire reply for each token. Only the
        # interruption check needs to materialize the accumulated text.
        if not hasattr(self, "_turn_stream"):
            self._turn_stream = StringIO()
        self._turn_stream.write(text)
        self._stream_buf += text
        while "\n" in self._stream_buf:
            line, self._stream_buf = self._stream_buf.split("\n", 1)
            # The preview mirrored this line; drop it before anything prints (printing above the
            # prompt repaints the spinner, so no separate invalidate).
            blanked = self._drop_stream_preview()
            # Table rows are held and re-padded as a block once it ends (already-printed rows
            # can't be re-aligned), so a table appears in one batch when the block closes.
            if self._in_stream_table:
                if looks_like_table_row(line) or is_table_divider(line):
                    self._stream_table_buf.append(line)
                    continue
                self._flush_stream_table_buf()
            elif looks_like_table_row(line):
                self._stream_table_buf.append(line)
                self._in_stream_table = True
                # Nothing prints while a table buffers: repaint once if a preview was just blanked.
                if blanked:
                    self._invalidate(min_interval=0.0)  # ty: ignore[missing-attribute]
                continue
            source = line
            if self.final_response_markdown == "strip":
                line = _strip_markdown_syntax(line)
            self._emit_stream_line(line, source_row=source)

        # Partial lines are emitted ONLY at real newlines, so a completed row is word-wrapped whole
        # (display.answer_wrap: word, see _emit_stream_line) or, with "terminal", left for the
        # terminal to soft-wrap. For TTFT perception, mirror the unfinished line's tail into the
        # status-bar spinner. Repaints are bounded: a segment's first preview and a table's start
        # (above) skip the 0.25 s throttle; every other preview update keeps it.
        if not (
            self._stream_buf.strip()
            and not self._in_stream_table
            and not self._stream_buf.lstrip().startswith("|")):
            return
        preview = self._stream_buf[-int(_STREAM_PARTIAL_PREVIEW_LEN):]
        # The window split a word only when neither side of its left edge is whitespace (any
        # str.isspace() character: tab, U+3000 too); then drop up to the first such boundary.
        cut = next((i for i, ch in enumerate(preview) if ch.isspace()), -1)
        split_word = len(self._stream_buf) > len(preview) and not self._stream_buf[-len(preview) - 1].isspace()
        if split_word and 0 < cut < len(preview) - 1:
            preview = preview[cut + 1:]  # drop the word the window cut in half
        first = not getattr(self, "_stream_preview_painted", False)
        self._spinner_text = self._stream_preview = f"… {preview.lstrip()}"
        self._stream_preview_painted = True
        self._invalidate(min_interval=0.0 if first else 0.25)  # ty: ignore[missing-attribute]

    def _drop_stream_preview(self) -> bool:
        """Forget the partial-line preview, and blank the spinner only if it still shows that text.
        No repaint: callers drop it right before printing, which repaints. True if it blanked."""
        owned = getattr(self, "_stream_preview", None)
        self._stream_preview = None
        if owned and getattr(self, "_spinner_text", None) == owned:
            self._spinner_text = ""
            return True
        return False

    @worker_output
    def _flush_stream(self) -> None:
        """Emit any remaining partial line from the stream buffer and close the box."""
        self._close_stream_box()

    def _close_stream_box(self) -> None:
        """``_flush_stream``'s body; the caller holds the stream output lock."""
        from agent.markdown_tables import is_table_divider, looks_like_table_row
        from cli import _ACCENT, _RST, _cprint, _strip_markdown_syntax
        # Still inside a "reasoning block" at end-of-stream = false positive (the model
        # mentioned a tag in prose and never closed it): recover the buffer as regular text.
        if getattr(self, "_in_reasoning_block", False) and getattr(self, "_stream_prefilt", ""):
            self._in_reasoning_block = False
            self._emit_stream_text(self._stream_prefilt)
            self._stream_prefilt = ""
        self._close_reasoning_box()  # in case no content tokens arrived
        self._drop_stream_preview()  # before the rest prints (that repaint clears it)
        # A trailing partial table row joins the table buffer so the whole block is re-aligned
        # together (else the final row prints under-padded).
        if (
            self._stream_buf
            and getattr(self, "_in_stream_table", False)
            and (looks_like_table_row(self._stream_buf) or is_table_divider(self._stream_buf))):
            self._stream_table_buf.append(self._stream_buf)
            self._stream_buf = ""
        if getattr(self, "_stream_table_buf", None):
            self._flush_stream_table_buf()
        if self._stream_buf:
            source = self._stream_buf
            line = _strip_markdown_syntax(source) if self.final_response_markdown == "strip" else source  # ty: ignore[missing-attribute]
            self._emit_stream_line(line, source_row=source)
            self._stream_buf = ""
        if self._stream_box_opened and getattr(self, "_stream_box_live", False):
            if getattr(self, "_modern_layout", False):
                from hermes_cli.cli_modern_layout import closing_separator
                _cprint(closing_separator(True))
            else:
                w = self._scrollback_box_width()  # ty: ignore[missing-attribute]
                _cprint(f"{_ACCENT}╰{'─' * (w - 2)}╯{_RST}")
        self._stream_box_live = False
        self._release_held_status_lines()

    def _seal_stream_writer(self, thread: threading.Thread) -> None:
        """The CLI settles the interrupted turn *thread* runs without it: close that turn's box (now, or
        when the paint the worker is in the middle of ends) and paint nothing it delivers later, in
        this turn's box or a later one's. Its queued credit notices wait for the next clean boundary."""
        _stream_output(self).seal(thread, self._close_stream_box)

    @worker_output
    def _print_inline_diff(self, diff: str) -> None:
        """The gateway's ``tool.complete.inline_diff`` (``GatewayAgent.inline_diff_callback``)."""
        from cli import _cprint
        from hermes_cli.cli_modern_layout import diff_printer
        emit = diff_printer(_cprint)
        for line in diff.rstrip("\n").splitlines():
            emit(line)

    @worker_output
    def _reply_before_card(self, unstreamed: str) -> None:
        """A job card is about to open under this turn's reply, or a streamed reply's ``message.complete``
        arrived: print the streamed reply's unfinished last line and close its box (the settlement's own
        flush then has nothing left to print), or print the *unstreamed* text's reply box
        (``display.streaming: false``, job card only)."""
        self._flush_stream()
        if unstreamed:
            from hermes_cli.cli_chat_turn_mixin import print_reply_box
            print_reply_box(self, unstreamed)

    @worker_output
    def _reset_stream_state(self) -> None:
        """Reset streaming state before each agent invocation."""
        self._stream_buf = ""
        self._stream_started = False
        self._stream_box_opened = False
        self._stream_text_ansi = ""
        self._stream_prefilt = ""
        self._in_reasoning_block = False
        self._stream_last_was_newline = True
        self._reasoning_box_opened = False
        self._reasoning_buf = ""
        self._reasoning_preview_buf = ""
        # A batch cancelled/errored before any tool.started would otherwise mute the next turn's line.
        self.__dict__.pop("_tool_gen_announced", None)
        self._stream_table_buf = []
        self._in_stream_table = False
        self._stream_box_live = False
        self._stream_preview = None  # the spinner text this segment's partial-line preview set
        self._stream_preview_painted = False  # a segment's first preview skips the repaint throttle
        self._wrap_in_fence = None  # display.answer_wrap: the open ``` fence of this answer, if any

    def _slow_command_status(self, command: str) -> str:
        """Return a user-facing status message for slower slash commands."""
        cmd_lower = command.lower().strip()
        exact = _SLOW_COMMAND_STATUS_EXACT.get(cmd_lower)
        if exact:
            return t(exact)
        for prefix, key in _SLOW_COMMAND_STATUS:
            if cmd_lower.startswith(prefix):
                return t(key)
        return t("cli.stream.processing_command")

    def _command_spinner_frame(self) -> str:
        """Return the current spinner frame for slow slash commands."""
        from cli import _COMMAND_SPINNER_FRAMES
        return _COMMAND_SPINNER_FRAMES[int(time.monotonic() * 10) % len(_COMMAND_SPINNER_FRAMES)]

    @contextmanager
    def _busy_command(self, status: str, *, blocks_input: bool = True):
        """Expose a temporary busy state in the TUI while a slash command runs.

        Most sync slash commands reserve the composer (their completion changes session state);
        manual compression is safe to draft through (queued input runs against compacted history).
        """
        from cli import _cprint
        previous_blocks_input = getattr(self, "_command_blocks_input", False)
        self._command_running = True
        self._command_blocks_input = blocks_input
        self._command_status = status
        self._invalidate(min_interval=0.0)
        try:
            _cprint(f"⏳ {status}")
            yield
        finally:
            self._command_running = False
            self._command_blocks_input = previous_blocks_input
            self._command_status = ""
            self._invalidate(min_interval=0.0)

    def _preprocess_images_with_vision(self, text: str, images: list, *, announce: bool = True) -> str:
        """Describe attached images via the auxiliary vision model and prepend the descriptions
        to the user's text (works with non-vision models; same approach as the gateway). The
        local path is included so the agent can re-examine via ``vision_analyze``."""
        from cli import _DIM, _RST, _cprint
        import asyncio as _asyncio
        from gateway.warning_notifications import render_notification
        from tools.vision_tools import vision_analyze_tool
        analysis_prompt = (
            "Describe everything visible in this image in thorough detail. "
            "Include any text, code, data, objects, people, layout, colors, "
            "and any other notable visual information.")
        enriched_parts = []
        for img_path in images:
            if not img_path.exists():
                continue
            size_kb = img_path.stat().st_size // 1024
            if announce:
                _cprint(f"  {_DIM}{t('cli.stream.vision_analyzing', name=img_path.name, size_kb=size_kb)}{_RST}")
            try:
                result_json = _asyncio.run(
                    vision_analyze_tool(image_url=str(img_path), user_prompt=analysis_prompt))
                result = json.loads(result_json)
                if result.get("success"):
                    description = result.get("analysis", "")
                    enriched_parts.append(
                        f"[The user attached an image. Here's what it contains:\n{description}]\n"
                        f"[If you need a closer look, use vision_analyze with "
                        f"image_url: {img_path}]")
                    if announce:
                        _cprint(f"  {_DIM}{t('cli.stream.vision_analyzed')}{_RST}")
                else:
                    enriched_parts.append(
                        f"[The user attached an image but it couldn't be analyzed. "
                        f"You can try examining it with vision_analyze using "
                        f"image_url: {img_path}]")
                    if announce:
                        render_notification(lambda: _cprint(f"  {_DIM}{t('cli.stream.vision_failed')}{_RST}"),
                                            platform="cli", user_config=getattr(getattr(self, "agent", None), "_notification_config", None))
            except Exception as e:
                enriched_parts.append(
                    f"[The user attached an image but analysis failed ({e}). "
                    f"You can try examining it with vision_analyze using "
                    f"image_url: {img_path}]")
                if announce:
                    render_notification(lambda: _cprint(f"  {_DIM}{t('cli.stream.vision_error')}{_RST}"),
                                        platform="cli", user_config=getattr(getattr(self, "agent", None), "_notification_config", None))

        # Vision descriptions first, then the user's original text
        user_text = text if isinstance(text, str) and text else ""
        if enriched_parts:
            prefix = "\n\n".join(enriched_parts)
            return f"{prefix}\n\n{user_text}" if user_text else prefix
        return user_text or "What do you see in this image?"

    def _console_print(self, *args, **kwargs):
        """Print through the active command-safe console (prompt_toolkit-safe Rich once the
        TUI is live, else the plain console)."""
        from cli import ChatConsole
        console = ChatConsole() if getattr(self, "_app", None) else self.console
        console.print(*args, **kwargs)

    @worker_output
    def _on_tool_gen_start(self, tool_name: str) -> None:
        """Model began generating tool-call arguments: close open boxes once, then print a status
        line so a large payload (e.g. 45 KB write_file) doesn't look like a frozen screen.

        Fires once per tool CALL, so a batch of parallel calls to the same tool printed the same
        line N times (#10478); repeats within one generation batch are coalesced. The set is
        cleared when a tool actually starts (``tool.started``), i.e. on the next batch."""
        from cli import _cprint
        if getattr(self, '_stream_box_opened', False):
            self._flush_stream()
            self._stream_box_opened = False
        self._close_reasoning_box()
        announced = self.__dict__.setdefault("_tool_gen_announced", set())
        if tool_name in announced:
            return
        announced.add(tool_name)
        from agent.display import bridge_generating_phrase, get_tool_emoji
        what = bridge_generating_phrase(tool_name) or tool_name
        if getattr(self, "_modern_layout", False):  # the composer rule shows it; scrollback stays quiet
            self._spinner_text = f"{get_tool_emoji(tool_name, default='⚡')} {t('cli.modern.preparing', what=what)}"
            self._invalidate()
            return
        _cprint(f"  ┊ {t('cli.stream.tool_preparing', emoji=get_tool_emoji(tool_name, default='⚡'), what=what)}")

    @worker_output
    def _on_tool_progress(self, event_type: str, function_name: str | None = None, preview: str | None = None, function_args: dict | None = None, **kwargs):
        """Tool lifecycle events (tool.started / tool.completed / reasoning.* / moa.*).

        Drives the TUI spinner (tool.started stamps the elapsed timer); in "all"/"new"/"verbose"
        progress modes tool.completed also commits a stacked scrollback line (tool history).
        """
        from cli import CLI_CONFIG, _DIM, _RST, _cprint, _hermes_home
        # MoA reference outputs (display-only events from the MoA facade): render each answer
        # as a labelled thinking-style block BEFORE the aggregator acts.
        if event_type == "moa.reference":
            label = function_name or t("cli.stream.reference_noun")
            text = preview or ""
            idx = kwargs.get("moa_index")
            count = kwargs.get("moa_count")
            header = (t("cli.stream.reference_header_indexed", index=idx, count=count, label=label) if idx and count
                      else t("cli.stream.reference_header", label=label))
            try:
                self._flush_reasoning_preview(force=True)
            except Exception:
                pass
            _cprint(f"  {_DIM}┊ ◇ {header}{_RST}")
            try:
                self._emit_reasoning_preview(text)
            except Exception:
                if text.strip():
                    _cprint(f"  {_DIM}{text.strip()}{_RST}")
            self._invalidate()
            return
        if event_type == "moa.aggregating":
            agg = function_name or ""
            self._spinner_text = t("cli.stream.aggregating_detail", detail=agg) if agg else t("cli.stream.aggregating")
            self._invalidate()
            return

        # Feed the pet: tools mean "running"; a failed tool latches the turn to end on a sulk.
        if event_type == "tool.started":
            self._pet_reasoning = False
            self.__dict__.pop("_tool_gen_announced", None)
            self._voice_realtime_narrate_tool(function_name)  # ty: ignore[missing-attribute]
        elif event_type == "tool.completed" and kwargs.get("is_error"):
            self._pet_turn_error = True
        elif event_type and event_type.startswith("reasoning"):
            self._pet_reasoning = True

        call_id = kwargs.get("tool_call_id")
        if event_type == "tool.completed":
            self._tool_start_time = 0.0
            _pop_call_entry(self.__dict__.get("_running_tool_labels", {}), function_name, call_id)
            self._turn_summary_record(
                function_name, kwargs.get("result"), kwargs.get("is_error", False))
            # Focus view: count the hidden scrollback line for the post-turn recovery report.
            if getattr(self, "_focus_view_enabled", False):
                try:
                    self._note_focus_hidden_line(function_name or "")
                except Exception:
                    pass
            # "verbose" must commit the same line as "all": non-streaming calls (MoA aggregator,
            # ACP subprocess providers) never emit the "preparing" line, so nothing else builds history.
            if function_name and self.tool_progress_mode in {"new", "all", "verbose"}:
                duration = kwargs.get("duration", 0.0)
                stored_args = _pop_call_entry(self._pending_tool_info, function_name, call_id) or {}
                # "new" mode: skip consecutive repeats of the same tool
                if self.tool_progress_mode == "new" and function_name == self._last_scrollback_tool:
                    self._print_tool_image(function_name, stored_args, kwargs.get("result"), kwargs.get("is_error"))
                    self._invalidate()
                    return
                self._last_scrollback_tool = function_name
                try:
                    from hermes_cli.cli_modern_layout import completed_tool_line
                    _cprint(completed_tool_line(self, function_name, stored_args, duration, kwargs.get("result"),
                                                kwargs.get("is_error", False)))
                except Exception:
                    pass
                self._print_tool_image(function_name, stored_args, kwargs.get("result"), kwargs.get("is_error"))
                # One-time /verbose hint on the first long tool in the noisiest mode; latched
                # on self and persisted to config.yaml.
                try:
                    if (
                        not getattr(self, "_long_tool_hint_fired", False)
                        and self.tool_progress_mode == "all"
                        and duration >= 30.0):
                        from agent.onboarding import (
                            TOOL_PROGRESS_FLAG, is_seen, mark_seen, tool_progress_hint_cli)
                        if not is_seen(CLI_CONFIG, TOOL_PROGRESS_FLAG):
                            self._long_tool_hint_fired = True
                            _cprint(f"  {_DIM}{tool_progress_hint_cli()}{_RST}")
                            mark_seen(_hermes_home / "config.yaml", TOOL_PROGRESS_FLAG)
                            CLI_CONFIG.setdefault("onboarding", {}).setdefault("seen", {})[TOOL_PROGRESS_FLAG] = True
                except Exception:
                    pass
            self._invalidate()
            return
        if event_type != "tool.started":
            return self._show_tool_progress(event_type, function_name, preview, kwargs.get("percent"))
        if function_name and not function_name.startswith("_"):
            from agent.display import get_tool_preview_max_len, tool_row_emoji
            label = preview or function_name
            _pl = get_tool_preview_max_len()
            if _pl > 0 and len(label) > _pl:
                label = label[:_pl - 3] + "..."
            self._spinner_text = f"{tool_row_emoji(function_name, function_args)} {label}"
            self.__dict__.setdefault("_running_tool_labels", {}).setdefault(function_name, []).append(
                (call_id, self._spinner_text))
            self._tool_start_time = time.monotonic()
            # Store args for stacked scrollback line on completion
            self._pending_tool_info.setdefault(function_name, []).append(
                (call_id, function_args if function_args is not None else {}))
            self._invalidate()

    def _show_tool_progress(self, event_type, function_name, message, percent) -> None:
        """Live MCP progress rides the spinner line: ``<tool label> · 42% · message``. The CLI has one
        spinner, so progress shows only while exactly one call of that tool runs and nothing else does:
        with parallel calls the label could belong to another call."""
        labels = self.__dict__.get("_running_tool_labels", {})
        running = labels.get(function_name) or []
        if event_type == "tool.progress" and len(running) == 1 and sum(map(len, labels.values())) == 1:
            parts = [running[0][1]] + ([f"{percent}%"] if percent is not None else []) + ([message] if message else [])
            self._spinner_text = " · ".join(parts)
            self._invalidate()

    def _on_tool_start(self, tool_call_id: str, function_name: str, function_args: dict):
        """Capture local before-state for write-capable tools."""
        from cli import logger
        try:
            from agent.display import capture_local_edit_snapshot
            # The turn's task id names its terminal backend; without one, no host snapshot.
            task_id = getattr(getattr(self, "agent", None), "_current_task_id", None)
            snapshot = capture_local_edit_snapshot(function_name, function_args, task_id=task_id)
            if snapshot is not None:
                self._pending_edit_snapshots[tool_call_id] = snapshot
        except Exception:
            logger.debug("Edit snapshot capture failed for %s", function_name, exc_info=True)

    def _print_tool_image(self, function_name, args, result, is_error) -> None:
        """Show the local image a finished tool produced or looked at (``display.inline_images``)."""
        from agent.terminal_image import tool_image_path
        from hermes_cli.cli_inline_images import print_inline_images
        if path := tool_image_path(function_name, args, result, is_error=bool(is_error)):
            print_inline_images(self, [path])

    @worker_output
    def _on_tool_complete(self, tool_call_id: str, function_name: str, function_args: dict, function_result: str):
        """Render file edits with inline diff after write-capable tools complete."""
        from cli import _cprint, logger
        # A background delegate_task re-enters as a fresh turn when done; say so once so the
        # idle prompt doesn't read as "nothing happened".
        if function_name == "delegate_task":
            try:
                parsed = json.loads(function_result) if isinstance(function_result, str) else (function_result or {})
            except Exception:
                parsed = {}
            if isinstance(parsed, dict) and parsed.get("status") == "dispatched" and parsed.get("mode") == "background":
                n = parsed.get("count") or 1
                key = "cli.stream.background_running_one" if n == 1 else "cli.stream.background_running_other"
                try:
                    _cprint(f"\033[2m{t(key, count=n)}\033[0m")
                except Exception:
                    pass
        snapshot = self._pending_edit_snapshots.pop(tool_call_id, None)
        try:
            from agent.display import render_edit_diff_with_delta
            from hermes_cli.cli_modern_layout import diff_printer
            render_edit_diff_with_delta(
                function_name, function_result, function_args=function_args, snapshot=snapshot,
                print_fn=diff_printer(_cprint))
        except Exception:
            logger.debug("Edit diff preview failed for %s", function_name, exc_info=True)
