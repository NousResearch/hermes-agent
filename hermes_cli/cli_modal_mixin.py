"""Modal overlays for the interactive CLI: clarify, approval, sudo/secret capture, command palette,
slash-confirm, external editor.

Mixin split out of ``cli.py``; bound onto ``HermesCLI`` via the MRO. cli.py-internal symbols are
imported LAZILY inside each method — the mixin never imports ``cli`` at module load time (cycle).
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time as _time
import webbrowser

from agent.i18n import t
from approval.slash_confirm import gate_on, persist_opt_out, typed_choice
from hermes_cli.callbacks import prompt_for_secret
from hermes_cli.cli_approval_kinds import BatchJob, approval_card, batch_answer
from hermes_cli.cli_approval_panel import LONG_COMMAND, fit_approval_panel, print_full_approval_text
from typing import Any, Optional

_TIMED_OUT = object()  # sentinel returned by _poll_modal_queue when the deadline passes
_SETTLED = object()  # ... and when its ``settled`` says the prompt was closed without this terminal
# Approving keys are ignored this long after an approval panel is first drawn (see _approval_key_too_early).
_APPROVAL_KEY_GRACE_S = 0.5


def approval_drawn(state: dict) -> None:
    """Start the grace window at the panel's first draw: a resize can hold the redraw longer than the
    whole window, so counting from the request would let a stray key approve an unseen command."""
    if state.get("shown_at", 0.0) is None:
        state["shown_at"] = _time.monotonic()


def _raise_if_unanswered(result) -> None:
    """A vault panel that timed out was never answered: not the user's decline (ESC / empty Enter is)."""
    if result is _TIMED_OUT:
        # health: allow PLC0415 -- the vault store costs ~30 ms; only a timed-out vault panel needs it
        from agent.vault_backends.unlock import VaultPromptUnavailable
        raise VaultPromptUnavailable

# Approval result -> catalog key of the outcome label shown in the persisted prompt summary.
# Resolved at call time (``_approval_outcome_label``) so the active language applies.
_APPROVAL_OUTCOME_KEYS = {
    "once": "cli.approval.outcome_once",
    "session": "cli.approval.outcome_session",
    "always": "cli.approval.outcome_always",
    "deny": "cli.approval.outcome_deny"}


def _approval_outcome_label(result) -> str:
    key = _APPROVAL_OUTCOME_KEYS.get(result)
    return t(key) if key else str(result)


# Typed answers accepted by the slash-confirm modal, mapped onto the canonical choice values.
_CONFIRM_ALIASES = {
    "1": "once", "once": "once", "approve": "once", "yes": "once", "y": "once", "ok": "once",
    "2": "always", "always": "always", "remember": "always",
    "3": "cancel", "cancel": "cancel", "nevermind": "cancel", "no": "cancel", "n": "cancel"}

class ClarifyLine:
    """The one owner of the clarify panel. A turn and a plugin command running beside it (``ctx.ask_choice``)
    can ask at once; they show one at a time, in the order they asked, each keyed by the asking thread so a
    gateway withdrawal (``request.cancel``) reaches the question it settles, shown or still waiting.
    Withdrawal is state on the asker's ticket, checked and acted on under the line's lock wherever the
    question stands: waiting (``enter`` returns None), handed the panel but not yet showing it (``show``
    refuses), or showing (``withdraw`` returns the panel state to close)."""

    def __init__(self):
        self._turns = threading.Condition()
        self._line: list[dict] = []

    def enter(self) -> Optional[dict]:
        """Block until every earlier asker is done; the caller's ticket, or None when withdrawn while waiting."""
        ticket = {"owner": threading.get_ident(), "withdrawn": False, "state": None}
        with self._turns:
            self._line.append(ticket)
            self._turns.wait_for(lambda: ticket["withdrawn"] or self._line[0] is ticket)
            if ticket["withdrawn"]:
                self._line.remove(ticket)
                self._turns.notify_all()
                return None
        return ticket

    def show(self, ticket: dict, state: dict, install) -> bool:
        """Run ``install`` (puts ``state`` on screen) unless the ticket was withdrawn; False when it was."""
        with self._turns:
            if ticket["withdrawn"]:
                return False
            ticket["state"] = state
            install()
            return True

    def leave(self, ticket: dict) -> None:
        with self._turns:
            self._line.remove(ticket)
            self._turns.notify_all()

    def withdraw(self, owner) -> Optional[dict]:
        """Withdraw ``owner``'s question; the panel state it is showing (the caller closes it), else None."""
        with self._turns:
            for ticket in self._line:
                if ticket["owner"] == owner:
                    ticket["withdrawn"] = True
                    self._turns.notify_all()
                    return ticket["state"]
        return None


def _approval_gate_on(key: str) -> bool:
    """``approvals.<key>`` of the config (default on); any load failure keeps the prompt enabled.

    Never ``load_cli_config()`` here: that is the launch-time load, and it points ``TERMINAL_CWD`` back at
    the launch directory, out of a ``-w`` worktree or a resumed session's folder.
    """
    from hermes_cli.config import load_config
    try:
        return gate_on(load_config(), key)
    except Exception:
        return True


def _gated_confirm(self, command, key, *, title, detail, choices, unchanged):
    """Shared once/always/cancel confirm behind ``approvals.<key>`` (destructive slash, /reload mcp).

    Returns ``"once"`` without prompting when the gate is off; ``None`` on cancel / no input /
    unrecognized answer (already reported to the user). The caller saves an "always" opt-out when its
    action allows: the destructive confirm before it runs, /reload mcp once the reload has run.
    """
    if not _approval_gate_on(key):
        return "once"
    raw = self._prompt_text_input_modal(title=title, detail=detail, choices=choices)
    if raw is None:
        print(t("cli.modal.cancelled_no_input", command=command))
        return None
    choice = self._normalize_slash_confirm_choice(raw, choices)
    if choice is None:
        print(t("cli.modal.unrecognized_choice", raw=raw, command=command))
        return None
    if choice == "cancel":
        print(t("cli.modal.cancelled", command=command, unchanged=unchanged))
        return None
    return choice


def connection_display_action(target: dict) -> str:
    action = str(target.get("action") or "")
    return "update" if action == "install" and target.get("update") else action


def connection_launch_lines(target: dict, *, wrap_width: int = 72) -> list[str]:
    if str(target.get("action") or "") == "remove":
        return []
    launch = target.get("launch")
    if not isinstance(launch, dict) or not launch.get("target"):
        return []
    from cli import _wrap_panel_text_keep_ws  # health: allow PLC0415 -- cli.py imports CLIModalMixin (cycle)

    key = "cli.connect.launch_runs" if launch.get("kind") == "stdio" else "cli.connect.launch_connects_to"
    raw = [t(key, target=launch["target"])]
    if launch.get("previous_target"):
        raw.append(t("cli.connect.launch_previously", target=launch["previous_target"]))
    if launch.get("cwd"):
        raw.append(t("cli.connect.launch_working_dir", cwd=launch["cwd"]))
    if launch.get("env"):
        raw.append(t("cli.connect.launch_env", vars=", ".join(str(k) for k in launch["env"])))
    return [wrapped for line in raw for wrapped in _wrap_panel_text_keep_ws(line, wrap_width)]


def connection_primary_label(target: dict, *, fallback_key: str = "cli.connect.button_connect") -> str:
    keys = {
        "install": "cli.connect.button_install",
        "update": "cli.connect.button_update",
        "enable": "cli.connect.button_enable",
        "disable": "cli.connect.button_disable",
        "remove": "cli.connect.button_remove",
        "authorize": "cli.connect.button_authorize",
    }
    return t(keys.get(connection_display_action(target), fallback_key))


def connection_title(target: dict) -> str:
    name = target.get("name", "")
    action = connection_display_action(target)
    if action in {"update", "disable", "remove"}:
        return f"{connection_primary_label(target)} {name}"
    return t("cli.connect.set_up", name=name)


def connection_field_lines(state: dict, target: dict) -> list[str]:
    draft = state.get("drafts", {}).get(target.get("name", ""), {})
    lines = []
    for field in state.get("fields") or ():
        marker = "*" if field.get("required") else ""
        value = t("cli.connect.secret_set") if field.get("type") == "secret" and draft.get(field.get("name")) else draft.get(field.get("name"), "")
        lines.append(f"{field.get('prompt') or field.get('name')}{marker}: {value}")
    return lines


def _connection_connected_rows(target: dict) -> list[str]:
    rows = [t("cli.connect.connected")]
    if target.get("alias"):
        from tools.tool_labels import app_title  # health: allow PLC0415 -- lazy UI helper

        rows.append(t("cli.connect.named_account", name=app_title(target.get("name", "")), alias=target["alias"]))
    return rows


CONNECTION_MAX_LAUNCH_ROWS = 4


def connection_page_launch(state: Optional[dict], delta: int) -> bool:
    if not state:
        return False
    total = len(connection_launch_lines(state.get("target") or {}))
    if total <= CONNECTION_MAX_LAUNCH_ROWS:
        return False
    max_start = total - CONNECTION_MAX_LAUNCH_ROWS
    current = min(max(0, int(state.get("launch_offset", 0))), max_start)
    nxt = min(max(0, current + delta), max_start)
    state["launch_offset"] = nxt
    return nxt != current


def connection_render_layout(state: Optional[dict]) -> tuple[list[str], int]:
    """Return ``(lines, field_offset)`` where ``field_offset`` is the index into ``lines[1:]``
    at which interactive field rows begin."""
    if not state:
        return [], 0
    target = state["target"]
    phase = str(state.get("phase") or "")
    buttons = f"{connection_primary_label(target)}    {t('cli.connect.button_cancel')}"
    lines = [connection_title(target)]
    if phase not in {"authorized", "connected"}:
        launch_rows = connection_launch_lines(target)
        if len(launch_rows) > CONNECTION_MAX_LAUNCH_ROWS:
            max_start = len(launch_rows) - CONNECTION_MAX_LAUNCH_ROWS
            start = min(max(0, int(state.get("launch_offset", 0))), max_start)
            visible = launch_rows[start : start + CONNECTION_MAX_LAUNCH_ROWS]
            lines.extend(visible)
            lines.append(f"({start + 1}-{start + len(visible)}/{len(launch_rows)} · PgUp/PgDn)")
        else:
            lines.extend(launch_rows)
    if target.get("instructions"):
        lines.append(str(target["instructions"]))
    field_offset = sum(1 for line in lines[1:] if line)

    def _failed_rows() -> list[str]:
        nonlocal field_offset
        detail = str(target.get("detail") or t("cli.connect.failed"))
        if detail:
            field_offset += 1
        return [detail, *connection_field_lines(state, target), buttons]

    phase_rows = {
        "form": lambda: [*connection_field_lines(state, target), buttons],
        "url": lambda: [str(target.get("connect_url") or ""), str(target.get("detail") or ""), t("cli.connect.press_enter_open")],
        "failed": _failed_rows,
        "authorized": lambda: [t("cli.connect.authorized_no_tools"), t("cli.connect.button_continue")],
        "connected": lambda: _connection_connected_rows(target),
    }
    builder = phase_rows.get(phase)
    lines.extend(builder() if builder else [str(target.get("detail") or t("cli.connect.waiting"))])
    return [line for line in lines if line], field_offset


class CLIModalMixin:
    """Modal overlays for the interactive CLI: clarify, approval, sudo/secret capture, command
    palette, slash-confirm, external editor."""

    _connection_state = None

    def _open_external_editor(self, buffer=None) -> bool:
        """Open the active input buffer in an external editor."""
        from cli import _DIM, _RST, _cprint
        app = getattr(self, "_app", None)
        if not app:
            _cprint(f"{_DIM}{t('cli.editor.only_interactive')}{_RST}")
            return False
        if self._command_running:
            _cprint(f"{_DIM}{t('cli.editor.wait_for_command')}{_RST}")
            return False
        if (self._sudo_state or self._secret_state or self._approval_state
                or getattr(self, "_slash_confirm_state", None) or self._clarify_state
                or self._connection_state):
            _cprint(f"{_DIM}{t('cli.editor.finish_active_prompt')}{_RST}")
            return False
        target_buffer = buffer or getattr(app, "current_buffer", None)
        if target_buffer is None:
            _cprint(f"{_DIM}{t('cli.editor.no_input_buffer')}{_RST}")
            return False
        try:
            # Inline pastes so the editor sees real content; set the skip flag unconditionally so
            # the editor-close text-change doesn't re-collapse it.
            self._inline_pastes(target_buffer)
            self._skip_paste_collapse = True
            # Submission here is driven by the custom `enter` keybinding, NOT the buffer's
            # accept_handler, so validate_and_handle can't route through it; chain a done-callback
            # that re-uses the real submit pipeline (TUI Ctrl+G parity: save == send).
            task = target_buffer.open_in_editor(validate_and_handle=False)
            if task is not None and hasattr(task, "add_done_callback"):
                task.add_done_callback(lambda _t, b=target_buffer: self._submit_editor_buffer(b))
            return True
        except Exception as exc:
            _cprint(f"{_DIM}{t('cli.editor.open_failed', error=exc)}{_RST}")
            return False

    def _submit_editor_buffer(self, buffer) -> None:
        """Submit the draft an external editor left in ``buffer`` (Ctrl+G done-callback), mirroring
        the `enter` keybinding: empty save ignored, bang/slash dispatched, else queued. Runs on the
        prompt_toolkit loop, so it must stay cheap/non-blocking."""
        from cli import _DIM, _RST, _cprint, _looks_like_slash_command
        try:
            text = (getattr(buffer, "text", "") or "").strip()
        except Exception:
            return
        if not text:
            return

        app = getattr(self, "_app", None)

        def _done() -> None:
            self._reset_input_buffer(buffer)
            if app is not None:
                app.invalidate()

        # Ctrl+G bypasses Enter. Preserve deferred prompts (including a leading
        # /yolo) for the same composer-only check when the queue drains.
        from hermes_cli.yolo_inline import ComposerPrompt, extract_inline_yolo, inline_yolo_enabled
        config = getattr(self, "config", None)
        if "/yolo" in text.lower() and inline_yolo_enabled(config) and extract_inline_yolo(text)[0]:
            text = ComposerPrompt(self._apply_inline_yolo(text, require_busy=True))  # ty: ignore[missing-attribute]
        # `!<command>` shell mode is checked before slash dispatch, matching the Enter path.
        try:
            if self.handle_bang_shell(text):
                _done()
                return
        except Exception as exc:
            _cprint(f"  {_DIM}{t('cli.editor.shell_command_failed', error=exc)}{_RST}")
            _done()
            return

        if not isinstance(text, ComposerPrompt) and _looks_like_slash_command(text):
            try:
                if not self.process_command(text):
                    self._should_exit = True
                    if app is not None and app.is_running:
                        app.exit()
            except Exception as exc:
                _cprint(f"  {_DIM}{t('cli.editor.command_failed', error=exc)}{_RST}")
            finally:
                _done()
            return

        if self._agent_running:
            # Agent busy → honour the configured busy-input behaviour (interrupt/steer remain
            # reachable via the normal Enter path).
            if self.busy_input_mode == "interrupt":
                self._interrupt_queue.put(text)
            else:
                self._pending_input.put(text)
            preview = text[:80] + ("..." if len(text) > 80 else "")
            _cprint(f"  {t('cli.editor.queued_next_turn', preview=preview)}")
        else:
            self._pending_input.put(text)
        _done()

    def _inline_pastes(self, buffer) -> None:
        """Replace collapsed ``[Pasted text #N -> file]`` placeholders in ``buffer`` with real text.

        History recall and the external editor need the content (the file may be gone or on another
        machine); inlining before ``reset(append_to_history=True)`` also lets prompt_toolkit persist
        it. Sets ``_skip_paste_collapse`` so the ensuing text-change doesn't re-collapse it.
        """
        from cli import logger
        try:
            existing = getattr(buffer, "text", "")
            expanded = self._expand_paste_references(existing)
            if expanded != existing and hasattr(buffer, "text"):
                self._skip_paste_collapse = True
                buffer.text = expanded
                if hasattr(buffer, "cursor_position"):
                    buffer.cursor_position = len(expanded)
        except Exception:
            logger.debug("Failed to inline paste placeholders", exc_info=True)

    def _reset_input_buffer(self, buffer) -> None:
        """Clear an input buffer after a programmatic submit (best-effort)."""
        try:
            buffer.reset(append_to_history=True)
        except Exception:
            try:
                buffer.text = ""
            except Exception:
                pass

    def _prefill_input_buffer(self, text: str) -> None:
        """Place ``text`` in the active prompt_toolkit buffer, editable."""
        from cli import logger
        app = getattr(self, "_app", None)
        if app is None:
            return
        try:
            buf = app.current_buffer
            buf.text = text
            if hasattr(buf, "cursor_position"):
                buf.cursor_position = len(text)
            app.invalidate()
        except Exception as e:
            logger.debug("undo: prefill buffer failed: %s", e)

    def _prompt_text_input(self, prompt_text: str) -> str | None:
        """Prompt for free-text input safely inside or outside prompt_toolkit.

        ``run_in_terminal`` only works on the main-thread loop; on the ``process_loop`` daemon
        thread a bare ``input()`` would block forever on loop-owned stdin, so with an app running
        off-main we cancel cleanly (None) — mirroring ``_stdin_fallback`` in the modal prompt.

        Mirrors the thread-aware guard in ``_run_curses_picker``: ``run_in_terminal`` returns a coroutine
        that must be awaited by the prompt_toolkit event loop, which only exists on the main thread. Slash
        commands are dispatched from the ``process_loop`` daemon thread (see issue #23185), so calling
        ``run_in_terminal`` from there orphans the coroutine — ``_ask`` never runs, and user keystrokes leak
        into the composer instead. Fall back to a direct ``input()`` when we're off the main thread.
        """
        result = [None]

        def _ask():
            try:
                result[0] = input(prompt_text).strip() or None
            except (KeyboardInterrupt, EOFError):
                pass

        in_main_thread = threading.current_thread() is threading.main_thread()
        # Slash-worker guard (#23185 / billing auto-reload hang): when a prompt_toolkit app is running but
        # we're on a non-main thread (the process_loop / TUI slash-worker daemon thread), stdin is owned by
        # the event loop / JSON-RPC pipe. A bare input() there blocks forever until the worker's 45s timeout
        # fires. We cannot safely prompt off the main thread, so cancel cleanly (None) instead of hanging —
        # mirrors the _stdin_fallback discipline in _prompt_text_input_modal.
        if self._app and not in_main_thread:
            self._invalidate()
            return None

        if self._app and in_main_thread:
            from prompt_toolkit.application import run_in_terminal
            was_visible = self._status_bar_visible
            self._status_bar_visible = False
            self._app.invalidate()
            try:
                run_in_terminal(_ask)
            except Exception:
                # WSL / Warp / some emulators silently drop the scheduled coroutine — fall back to
                # a direct input() so keystrokes don't leak into the agent buffer.
                try:
                    _ask()
                except Exception:
                    pass
            finally:
                self._status_bar_visible = was_visible
                self._app.invalidate()
        else:
            _ask()
        return result[0]

    def _poll_modal_queue(self, response_queue, deadline_attr, *, refresh=1.0, paint=None, settled=None):
        """Block until a value lands on ``response_queue`` or ``self.<deadline_attr>`` passes
        (``None`` deadline = unlimited). Returns the value or ``_TIMED_OUT``, or ``_SETTLED`` once
        ``settled()`` is true (asked every idle tick); its ``"timeout"`` ends the wait as ``_TIMED_OUT``.

        Repaints every ``refresh`` seconds (``0`` = on every idle tick) so countdown hints stay
        live; ``paint`` defaults to ``_paint_now`` — modal prompts must bypass the ``_invalidate``
        throttle/resize guard or the panel can be dropped and time out unseen.
        """
        paint = paint or self._paint_now
        last = _time.monotonic()
        while True:
            try:
                return response_queue.get(timeout=1)
            except queue.Empty:
                if settled is not None and (ended := settled()):
                    return _TIMED_OUT if ended == "timeout" else _SETTLED
                deadline = getattr(self, deadline_attr)
                if deadline is not None and deadline - _time.monotonic() <= 0:
                    return _TIMED_OUT
                now = _time.monotonic()
                if now - last >= refresh:
                    last = now
                    paint()

    def _prompt_text_input_modal(
        self, *, title: str, detail: str, choices: list[tuple[str, str, str]], timeout: float = 120
    ) -> str | None:
        """Slash-command confirmation through the prompt_toolkit composer (raw input() fought
        prompt_toolkit's stdin ownership: prompt above the TUI, Enter read as EOF). All platforms
        drive the modal via ``self._app.loop`` + ``call_soon_threadsafe``; raw ``input()`` is kept
        only for the safe cases (no app, no loop, scheduling failure) — on Windows a non-main-thread
        input() deadlocks against prompt_toolkit, so that case cancels instead.

        **Platform note (Windows — issue #33961):** Earlier code bypassed the modal on ``sys.platform ==
        "win32"`` and fell back to a raw ``input()`` prompt. When the confirm was triggered from the
        ``process_loop`` daemon thread (the normal case) that ``input()`` ran off the main thread and
        deadlocked against prompt_toolkit's stdin ownership — the user saw a frozen cursor and Ctrl-C was
        swallowed (bare ``/reset`` froze; ``/reset now`` worked only because it skips the prompt entirely).
        """
        if not choices:
            return None
        if not getattr(self, "_app", None):
            return self._prompt_text_input(t("cli.modal.choice_prompt"))

        try:
            app_loop = self._app.loop
        except Exception:
            app_loop = None
        in_main_thread = threading.current_thread() is threading.main_thread()

        def _stdin_fallback() -> str | None:
            # On native Windows a raw input() from a non-main thread deadlocks against prompt_toolkit's
            # stdin ownership (#33961). With an app running we cannot safely prompt off the main thread, so
            # cancel cleanly (None) rather than hang the terminal.
            if sys.platform == "win32" and not in_main_thread:
                self._invalidate()
                return None
            return self._prompt_text_input(t("cli.modal.choice_prompt"))

        if not in_main_thread and app_loop is None:
            return _stdin_fallback()

        response_queue = queue.Queue()

        def _setup_modal() -> None:
            self._capture_modal_input_snapshot()
            self._slash_confirm_state = {
                "title": title,
                "detail": detail,
                "choices": choices,
                "selected": 0,
                "response_queue": response_queue}
            self._slash_confirm_deadline = _time.monotonic() + timeout
            self._sync_program_status()  # repaints via the throttled path, not _paint_now
            self._invalidate()

        def _teardown_modal() -> None:
            self._slash_confirm_state = None
            self._slash_confirm_deadline = 0.0
            self._restore_modal_input_snapshot()
            self._sync_program_status()
            self._invalidate()

        def _run_on_app_loop(fn) -> bool:
            if in_main_thread or app_loop is None:
                fn()
                return True
            ready = threading.Event()

            def _wrapped() -> None:
                try:
                    fn()
                finally:
                    ready.set()

            try:
                app_loop.call_soon_threadsafe(_wrapped)
            except Exception:
                return False
            return ready.wait(timeout=5)

        if not _run_on_app_loop(_setup_modal):
            return _stdin_fallback()
        try:
            result = self._poll_modal_queue(
                response_queue, "_slash_confirm_deadline", refresh=5.0, paint=self._invalidate)
            if result is not _TIMED_OUT:
                _run_on_app_loop(_teardown_modal)
                return result
        finally:
            if self._slash_confirm_state is not None:
                _run_on_app_loop(_teardown_modal)
        return None

    def _submit_slash_confirm_response(self, value: str | None) -> None:
        state = self._slash_confirm_state
        if not state:
            return
        state["response_queue"].put(value)
        self._slash_confirm_state = None
        self._slash_confirm_deadline = 0.0
        self._invalidate()

    def _normalize_slash_confirm_choice(
        self, raw: str | None, choices: list[tuple[str, str, str]]) -> str | None:
        return typed_choice(raw, [choice[0] for choice in choices])

    def _build_command_palette_entries(self) -> list:
        """Flat (command, category, desc) rows for the Ctrl+P palette: the COMMAND_REGISTRY behind
        /help filtered to this surface, plus installed skill commands. Selecting inserts the exact
        command string — never a fuzzy resolution."""
        from cli import _session_skill_commands
        from hermes_cli.commands import COMMANDS_BY_CATEGORY

        entries: list[tuple[str, str, str]] = []
        for category, commands in COMMANDS_BY_CATEGORY.items():
            for cmd, desc in commands.items():
                if self._command_available(cmd):
                    entries.append((cmd, category, desc))
        try:
            for cmd, info in sorted(_session_skill_commands(self).items()):
                entries.append((cmd, t("cli.palette.category_skill"), info.get("description", "")))
        except Exception:
            pass
        return entries

    def _open_command_palette(self) -> None:
        """Open the Ctrl+P fuzzy command palette modal (never stacked over another modal)."""
        if getattr(self, "_command_palette_state", None):
            return
        if (self._model_picker_state or self._clarify_state or self._approval_state
                or self._slash_confirm_state or self._sudo_state or self._secret_state
                or self._connection_state):
            return
        self._capture_modal_input_snapshot()
        self._command_palette_state = {
            "entries": self._build_command_palette_entries(),
            "filter": "",
            "selected": 0,
            "_scroll_offset": 0}
        self._invalidate(min_interval=0.0)

    def _close_command_palette(self) -> None:
        self._command_palette_state = None
        self._restore_modal_input_snapshot()
        self._invalidate(min_interval=0.0)

    def _command_palette_visible_entries(self) -> list:
        """Rows matching the active filter, ranked command-name-first (a bare subsequence over
        "cmd category desc" is uselessly permissive — "steer" would match 130+ rows via text):
        0 exact command, 1 command startswith, 2 substring in command, 3 subsequence in command,
        4 substring in description. Non-matches are dropped; ties keep registry order."""
        state = self._command_palette_state or {}
        entries = state.get("entries") or []
        q = (state.get("filter", "") or "").strip().lower()
        if not q:
            return list(entries)

        def _subseq(needle: str, hay: str) -> bool:
            it = iter(hay)
            return all(ch in it for ch in needle)

        qn = q.lstrip("/")
        ranked = []
        for order, row in enumerate(entries):
            cmd, _cat, desc = row
            name = cmd.lower().lstrip("/")
            desc_l = (desc or "").lower()
            if name == qn:
                rank = 0
            elif name.startswith(qn):
                rank = 1
            elif qn in name:
                rank = 2
            elif _subseq(qn, name):
                rank = 3
            elif q in desc_l:
                rank = 4
            else:
                continue
            ranked.append((rank, order, row))
        ranked.sort(key=lambda t: (t[0], t[1]))
        return [row for (_r, _o, row) in ranked]

    def _handle_command_palette_selection(self) -> None:
        """Prefill the selected command into the composer — never auto-run (many take args)."""
        from cli import logger
        state = self._command_palette_state
        if not state:
            return
        rows = self._command_palette_visible_entries()
        raw_selected = state.get("selected", 0)
        selected = raw_selected if isinstance(raw_selected, int) else 0
        if not (0 <= selected < len(rows)):
            self._close_command_palette()
            return
        cmd = rows[selected][0]
        self._close_command_palette()
        try:
            app = getattr(self, "_app", None)
            if app is not None:
                buf = app.current_buffer
                buf.text = cmd + " "
                buf.cursor_position = len(buf.text)
                self._invalidate(min_interval=0.0)
        except Exception:
            logger.debug("command palette prefill failed", exc_info=True)

    @classmethod
    def _split_destructive_skip(cls, cmd_text: Optional[str]) -> tuple[str, bool]:
        """Split inline-skip tokens out of a destructive slash command → ``(remainder, skip)``.

        ``remainder`` is the text minus the leading "/cmd" word and any skip tokens; ``skip`` is
        True iff one was found: "/reset now" -> ("", True); "/reset --yes My title" ->
        ("My title", True); "/new My title" -> ("My title", False).
        """
        tokens = (cmd_text or "").strip().split()
        if not tokens:
            return "", False
        if tokens[0].startswith("/"):
            tokens = tokens[1:]
        kept = [tok for tok in tokens if tok.lower() not in cls._DESTRUCTIVE_SKIP_TOKENS]
        return " ".join(kept), len(kept) != len(tokens)

    def _confirm_destructive_slash(
        self, command: str, detail: str, cmd_original: Optional[str] = None) -> Optional[str]:
        """Confirm a destructive slash command (``/clear``, ``/new``/``/reset``, ``/undo``): returns
        ``"once"``, ``"always"`` (persists the opt-out) or ``None`` (cancelled). Gate off → "once"
        silently; ``now`` / ``--yes`` / ``-y`` in ``cmd_original`` bypasses the modal (callers strip
        the tokens via :meth:`_split_destructive_skip`).

        Inline-skip: if ``cmd_original`` contains ``now``, ``--yes``, or ``-y`` as an argument (e.g.
        ``/reset now``, ``/new --yes My title``), the modal is bypassed and ``"once"`` is returned
        immediately. This is an escape hatch for non-interactive use and for the degraded path where the
        modal can't be marshaled onto the app loop (native Windows itself now drives the modal normally —
        see #33961). Callers are responsible for stripping the skip tokens from any remaining argument
        parsing (see :meth:`_split_destructive_skip`).
        """
        if cmd_original and self._split_destructive_skip(cmd_original)[1]:
            return "once"
        choice = _gated_confirm(
            self, command, "destructive_slash_confirm",
            title=t("cli.modal.destructive_title", command=command),
            detail=detail,
            choices=[
                ("once", t("cli.modal.approve_once"), t("cli.modal.approve_once_detail")),
                ("always", t("cli.modal.always_approve"), t("cli.modal.always_approve_detail")),
                ("cancel", t("cli.modal.cancel"), t("cli.modal.cancel_detail"))],
            unchanged=t("cli.modal.conversation_unchanged"))
        if choice == "always":
            if persist_opt_out("destructive_slash_confirm"):
                print(t("cli.modal.destructive_always_msg"))
                print(t("cli.modal.re_enable_hint", setting="destructive_slash_confirm"))
            else:
                print(t("cli.modal.persist_failed_proceeding"))
        return choice

    def _ring_bell(self, prompt: bool = False, context: str = "", detail: str = "") -> None:
        """Terminal bell (\\a) gated by ``display.bell_on_prompt`` (``prompt=True``, blocking modals)
        or ``display.bell_on_complete`` (end of turn); works over SSH. The same flag also emits the
        OSC 9 / Warp OSC 777 desktop notification; ``context`` is the short notification body."""
        flag = "bell_on_prompt" if prompt else "bell_on_complete"
        if not getattr(self, flag, False) or getattr(self, "_terminal_io_broken", False):
            return
        from hermes_cli.cli_terminal_mixin import _run_on_app_loop, _write_terminal_sequence
        from hermes_cli.terminal_notify import notification_sequence, write_tty
        body = context or (t("cli.modal.bell_input_needed") if prompt else t("cli.modal.bell_turn_complete"))
        try:
            seq = "\a" + notification_sequence(
                body, prompt=prompt, session_id=getattr(self, "session_id", "") or "", detail=detail)
        except Exception:
            return
        app = getattr(self, "_app", None)
        if app is None or not getattr(app, "_is_running", False):
            write_tty(seq)
            return

        # Agent thread. The loop thread may be mid-write of a 12 KB kitty pet frame that the tty
        # drains ~1 KB at a time; a second writer on the same tty (/dev/tty, sys.stdout) splices
        # in, the foreign ESC aborts the APC, and the terminal paints the rest of the payload as
        # base64 at the input cursor. Serialize behind the renderer instead.
        def _emit() -> None:
            try:
                _write_terminal_sequence(app, seq)
            except (OSError, ValueError):
                pass  # dead tty: same fail-quiet as _pet_flush_kitty_frame

        _run_on_app_loop(app, _emit)

    def _clarify_teardown(self) -> None:
        self._clarify_state = None
        self._clarify_freetext = False
        self._clarify_deadline = None
        self._clarify_multi_base = None
        self._paint_now()

    # --- Connection setup --------------------------------------------------
    # The gateway runs the manage_connections operation; this card renders its connection.request /
    # connection.update events (delivered on the agent thread) and answers through the agent's
    # connection.respond / connectors.connect calls, never an in-process operation.
    def _connection_close(self) -> None:
        self._connection_state = None
        self._restore_modal_input_snapshot()
        self._paint_now()

    @staticmethod
    def _connection_fields(target) -> list[dict]:
        return [dict(field) for field in target.get("required_env") or () if isinstance(field, dict)]

    @staticmethod
    def _connection_opening_phase(target) -> str:
        """The phase a target opens in. A pending install or enable waits for the user's Connect
        even with no fields to fill; a pending OAuth authorize is the backend still minting the link,
        while one that replaces saved credentials asks for them."""
        target_state = target.get("state")
        if target_state == "initiated" and target.get("connect_url"):
            return "url"
        if target_state == "failed":
            return "failed"
        if target_state == "pending" and (target.get("action") != "authorize" or target.get("required_env")):
            return "form"
        return "waiting"

    def _connection_show_target(self, payload, index: int) -> None:
        targets = payload.get("targets") or []
        if not targets:
            self._connection_close()
            return
        index = max(0, min(index, len(targets) - 1))
        target = targets[index]
        fields = self._connection_fields(target)
        previous = self._connection_state or {}
        drafts = previous.setdefault("drafts", {})
        target_draft = drafts.setdefault(target.get("name", ""), {})
        for field in fields:
            if "type" not in field:
                field["type"] = "secret" if field.get("secret") else "plain"
            if field.get("type") != "secret" and field.get("name") not in target_draft:
                target_draft[field.get("name")] = str(field.get("default") or "")
        self._connection_state = {
            **previous,
            "payload": payload,
            "target_index": index,
            "target": target,
            "fields": fields,
            "field_index": 0,
            "selected": 0,
            "phase": self._connection_opening_phase(target),
            "drafts": drafts,
        }
        self._connection_sync_input_buffer()
        self._paint_now()

    def _connection_active_field_is_secret(self) -> bool:
        state = self._connection_state
        if not state or state.get("phase") not in {"form", "failed"}:
            return False
        fields = state.get("fields") or []
        index = state.get("field_index", 0)
        return 0 <= index < len(fields) and fields[index].get("type") == "secret"

    def _connection_prefill_text(self) -> str:
        state = self._connection_state
        if not state or self._connection_active_field_is_secret():
            return ""
        fields = state.get("fields") or []
        index = state.get("field_index", 0)
        if not (0 <= index < len(fields)):
            return ""
        field = fields[index]
        target_name = state.get("target", {}).get("name", "")
        return str(state.get("drafts", {}).get(target_name, {}).get(field.get("name"), ""))

    def _connection_sync_input_buffer(self) -> None:
        app = getattr(self, "_app", None)
        if app is None:
            return

        def _apply() -> None:
            try:
                buf = app.current_buffer
                buf.text = self._connection_prefill_text()
                buf.cursor_position = len(buf.text)
            except Exception:
                pass

        loop = getattr(app, "loop", None)
        if loop is not None and threading.current_thread() is not threading.main_thread():
            try:
                loop.call_soon_threadsafe(_apply)
                return
            except Exception:
                pass
        _apply()

    def _connection_callback(self, payload):
        if not isinstance(payload, dict):
            return
        state = self._connection_state
        if state is not None and state["payload"].get("op_id") == payload.get("op_id"):
            # A replay-gap re-open of the card already shown: apply it as an update so the active
            # target, field and unsent input survive; an identical snapshot changes nothing.
            if int(payload.get("seq") or 0) > int(state["payload"].get("seq") or 0):
                self._connection_on_change(payload)
            return
        if state is None:
            self._capture_modal_input_snapshot()
        targets = payload.get("targets") or []
        # Open on the first app that still needs the user, not one already connected or skipped.
        index = next((i for i, item in enumerate(targets) if item.get("state") not in {"connected", "skipped"}), 0)
        self._connection_show_target(payload, index)
        state = self._connection_state
        if state is not None and state["phase"] != "waiting":
            self._ring_bell(prompt=True, context=t("cli.connect.bell_context"))

    def _connection_send(self, call, *args) -> None:
        """One card answer to the gateway, off the UI thread; its outcome arrives as connection.update."""
        state = self._connection_state
        agent = getattr(self, "agent", None)
        if not state or agent is None:
            self._connection_close()
            return
        op_id = state["payload"].get("op_id")

        def _run() -> None:
            from hermes_cli.gateway_client import GatewayClientError
            try:
                getattr(agent, call)(*args)
            except GatewayClientError as exc:  # the gateway refused or was unreachable: say so on the card
                current = self._connection_state
                if current and current["payload"].get("op_id") == op_id:
                    current["target"] = {**current["target"], "detail": str(exc) or t("cli.connect.cannot_restart")}
                    current["phase"] = "failed"
                    self._paint_now()

        from agent.memory_provider import spawn_context_thread
        spawn_context_thread(_run, name="hermes-connection-answer").start()

    def _connection_answer(self, *, approve: bool) -> None:
        state = self._connection_state
        if not state:
            return
        target = state["target"]
        name = str(target.get("name") or "")
        answer = {"name": name, "status": "approved" if approve else "skipped"}
        if approve:
            answer["env"] = dict(state.get("drafts", {}).get(name, {}))
        state["phase"] = "waiting"
        self._paint_now()
        self._connection_send("connection_respond", state["payload"].get("op_id"), {"targets": [answer]})

    def _connection_retry(self) -> None:
        state = self._connection_state
        if not state:
            return
        target = state["target"]
        if not (target.get("kind") == "connector" and target.get("state") in {"failed", "expired"}) \
                and target.get("state") in {"pending", "failed", "expired"}:
            # Connect on a pending or failed install row is the same attempt with the draft's values.
            self._connection_answer(approve=True)
            return
        # A dead sign-in link (or any other re-run): the gateway re-mints it on the open operation.
        state["phase"] = "waiting"
        self._paint_now()
        self._connection_send("connection_retry", str(target.get("name") or ""))

    def _connection_continue(self) -> None:
        # Stays open (waiting) until the gateway's settling update closes it, so a refused answer
        # shows on the card instead of vanishing with it.
        state = self._connection_state
        if not state:
            return
        state["phase"] = "waiting"
        self._paint_now()
        self._connection_send("connection_respond", state["payload"].get("op_id"), {"settled_by": "continue"})

    def _connection_open_url(self) -> None:
        state = self._connection_state
        if state and state.get("phase") == "url" and state["target"].get("connect_url"):
            webbrowser.open(state["target"]["connect_url"])

    def _connection_cancel(self) -> None:
        self._connection_answer(approve=False)

    def _connection_interrupt(self) -> None:
        # The turn's interrupt reaches the gateway, which ends the operation; only the card is ours.
        self._connection_close()

    def _connection_on_change(self, snapshot) -> None:
        state = self._connection_state
        if not state or not isinstance(snapshot, dict):
            return
        if "op_id" not in snapshot and snapshot.get("settled"):
            self._connection_close()  # a replay-gap recovery found no open operation: the card is stale
            return
        if snapshot.get("op_id") != state["payload"].get("op_id"):
            return
        if int(snapshot.get("seq") or 0) < int(state["payload"].get("seq") or 0):
            return  # an older frame than the one the card holds
        if snapshot.get("settled") or snapshot.get("settled_at") is not None:
            self._connection_close()
            return
        active_name = state["target"].get("name")
        target = next((item for item in snapshot.get("targets") or () if item.get("name") == active_name), None)
        if target is None:
            return
        state["payload"] = snapshot
        state["target"] = target
        target_state = target.get("state")
        if target_state == "initiated" and target.get("connect_url"):
            state["phase"] = "url"
        elif target_state == "failed":
            state["phase"] = "failed"
        elif target_state == "pending" and self._connection_fields(target):
            if state["phase"] == "form":
                state["payload"] = snapshot  # still being filled in: keep the field and unsent input
                return
            # The backend refused the answer because a required field is still empty: reopen the
            # form on the first one it named, over the draft the panel kept.
            missing = {field.get("name") for field in self._connection_fields(target)}
            names = [field.get("name") for field in state.get("fields") or []]
            state["field_index"] = next((i for i, name in enumerate(names) if name in missing), 0)
            state["phase"] = "form"
            self._connection_sync_input_buffer()
        elif target_state == "connected" and target.get("discovery_error"):
            state["phase"] = "authorized"
        elif target_state in {"connected", "skipped"}:
            unresolved = [
                item for item in snapshot.get("targets") or ()
                if item.get("state") not in {"connected", "skipped"}
            ]
            if unresolved:
                self._connection_show_target(snapshot, (snapshot.get("targets") or []).index(unresolved[0]))
                return
            state["phase"] = "connected"
        else:
            state["phase"] = "waiting"
        self._paint_now()

    def _connection_set_field(self, value: str) -> None:
        """Save the active input row in the private draft and advance to the next row/action."""
        state = self._connection_state
        if not state or state.get("phase") not in {"form", "failed"}:
            return
        fields = state.get("fields") or []
        index = state.get("field_index", 0)
        if not (0 <= index < len(fields)):
            return
        field = fields[index]
        state["drafts"][state["target"].get("name", "")][field.get("name")] = value
        state["field_index"] = min(index + 1, len(fields))
        self._connection_sync_input_buffer()
        self._paint_now()

    def _connection_submit(self) -> None:
        """Enter action for prompt_toolkit bindings: URL open, selected action, or field advance."""
        state = self._connection_state
        if not state:
            return
        phase = state.get("phase")
        if phase == "url":
            self._connection_open_url()
        elif phase == "authorized":
            self._connection_continue()
        elif phase in {"form", "failed"} and state.get("field_index", 0) >= len(state.get("fields") or []):
            (self._connection_retry if state.get("selected", 0) == 0 else self._connection_cancel)()

    def _connection_field_lines(self, state, target) -> list[str]:
        return connection_field_lines(state, target)

    def _connection_render_lines(self) -> list[str]:
        """Panel copy without exposing secret drafts; the prompt_toolkit renderer consumes these rows."""
        return connection_render_layout(self._connection_state)[0]

    # --- Batch clarify (multi-question, issue #18450) -----------------------
    def _clarify_batch_set_active(self, state, index) -> None:
        """Point the batch clarify panel at question ``index``: mirror it into the flat keys the
        keybindings/renderer read so ↑/↓/Space/number keys work unchanged;
        open-ended drops into freetext; re-visiting restores the earlier cursor/checkboxes."""
        questions_list = state["questions"]
        index = max(0, min(index, len(questions_list) - 1))
        entry = questions_list[index]
        choices = entry["choices"] or []
        state["active"] = index
        state["question"] = entry["question"]
        state["choices"] = choices
        state["selected"] = 0
        state["multi_select"] = bool(entry["multi_select"])
        state["selected_indices"] = set() if entry["multi_select"] else None
        self._clarify_freetext = not entry["choices"]
        self._clarify_multi_base = None
        meta = (state.get("answer_meta") or {}).get(entry["qid"])
        if meta is None:
            return
        kind = meta.get("kind")
        if kind == "choice":
            answer = state["answers"].get(entry["qid"])
            if answer in choices:
                state["selected"] = choices.index(answer)
        elif kind == "other":
            state["selected"] = len(choices)
        elif kind == "multi":
            checked = {choices.index(c) for c in meta.get("choices") or [] if c in choices}
            if meta.get("other_text"):
                checked.add(len(choices))
            state["selected_indices"] = checked

    def _clarify_batch_lock(self, state, answer, meta=None) -> None:
        """Lock ``answer`` for the active batch question (overwriting an earlier one) and advance to
        the next unanswered; ``meta`` ({"kind": "choice"|"other"|"multi", ...}) lets a re-visit
        restore the cursor / prefill an "Other" edit. All answered → resolve the queue, tear down."""
        entry = state["questions"][state["active"]]
        state["answers"][entry["qid"]] = answer
        state.setdefault("answer_meta", {})[entry["qid"]] = meta or {"kind": "choice"}
        self._persist_prompt_summary("?", t("cli.clarify.label"), entry["question"], "" if answer is None else str(answer))
        total = len(state["questions"])
        for offset in range(1, total + 1):
            candidate = (state["active"] + offset) % total
            if state["questions"][candidate]["qid"] not in state["answers"]:
                self._clarify_batch_set_active(state, candidate)
                return
        try:
            state["response_queue"].put(dict(state["answers"]))
        except Exception:
            pass
        self._clarify_state = None
        self._clarify_freetext = False
        self._clarify_multi_base = None

    def _clarify_batch_enter(self, state) -> None:
        """Enter in batch choice mode: lock the active selection. Multi-select locks a JSON array of
        checked labels (parsed by the tool core); "Other" switches to freetext, prefilled with an
        earlier typed answer so Enter on an answered Other edits instead of retyping."""
        choices = state.get("choices") or []
        selected = state.get("selected", 0)
        entry = state["questions"][state["active"]]
        meta = (state.get("answer_meta") or {}).get(entry["qid"]) or {}
        if state.get("multi_select"):
            sorted_idx = sorted(state.get("selected_indices") or set())
            selected_choices = [choices[i] for i in sorted_idx if i < len(choices)]
            if len(choices) in sorted_idx:
                # Stash the checked real choices so the freetext submit appends the typed answer.
                self._clarify_multi_base = selected_choices
                self._clarify_freetext = True
                self._clarify_prefill = meta.get("other_text") or ""
                return
            self._clarify_batch_lock(
                state,
                json.dumps(selected_choices, ensure_ascii=False),
                meta={"kind": "multi", "choices": selected_choices, "other_text": ""})
            return
        if selected < len(choices):
            self._clarify_batch_lock(state, choices[selected], meta={"kind": "choice"})
            return
        self._clarify_freetext = True
        self._clarify_prefill = meta.get("other_text") or "" if meta.get("kind") == "other" else ""

    def _clarify_callback(self, questions):
        """Clarify-tool platform callback (agent thread, #18450): the batch panel (A-compact) shows
        all questions, one active, and blocks until the key bindings lock every answer. Returns
        ``{"answers": {qid: raw | None}, "outcome"}`` (None = skipped): ``submitted`` when every
        question is locked, ``timed_out`` when the deadline expires, ``cancelled`` on an interrupt.
        Concurrent askers (a mid-turn plugin command beside the turn) wait their turn in ``_clarify_line``."""
        ticket = self._clarify_line.enter()
        if ticket is None:  # its request was withdrawn before the panel reached it
            return {"answers": {}, "outcome": "cancelled"}
        try:
            return self._clarify_panel(questions, ticket)
        finally:
            self._clarify_line.leave(ticket)

    def _clarify_panel(self, questions, ticket):
        from cli import CLI_CONFIG, _DIM, _RST, _cprint
        from approval.clarify_gateway import resolve_clarify_timeout
        from hermes_cli.cli_tui_mixin import clarify_panel_overflows

        timeout = resolve_clarify_timeout(CLI_CONFIG)
        response_queue = queue.Queue()
        state = {
            "questions": list(questions),
            "answers": {},
            "answer_meta": {},
            "active": 0,
            "response_queue": response_queue,
            # Flat keys mirroring the active question — filled by _clarify_batch_set_active.
            "question": "",
            "choices": [],
            "selected": 0,
            "multi_select": False,
            "selected_indices": None}

        def install() -> None:
            self._clarify_state = state
            self._clarify_batch_set_active(state, 0)
            self._clarify_deadline = None if timeout <= 0 else _time.monotonic() + timeout
        if not self._clarify_line.show(ticket, state, install):  # withdrawn at the handoff
            return {"answers": {}, "outcome": "cancelled"}
        if clarify_panel_overflows(questions):
            # The panel keeps the choices and cuts the text above them: leave the whole question in scrollback.
            _cprint("\n" + "\n\n".join(str(q["question"]) for q in questions) + "\n")
        self._ring_bell(prompt=True, context=t("cli.clarify.bell_context"))
        self._paint_now()

        result = self._poll_modal_queue(response_queue, "_clarify_deadline")
        if result is not _TIMED_OUT:
            self._clarify_deadline = None
            outcome = "cancelled" if result is None else "submitted"
            return {"answers": dict(state["answers"]), "outcome": outcome}
        partial = dict(state["answers"])
        self._clarify_teardown()
        _cprint(f"\n{_DIM}{t('cli.clarify.timed_out_locked_answers', timeout=timeout)}{_RST}")
        return {"answers": partial, "outcome": "timed_out"}

    def _withdraw_gateway_modal(self, method, owner=None) -> None:
        """The gateway withdrew the server request this CLI's modal is answering (``request.cancel``:
        another viewer completed it, or its wait ended): close that modal as if cancelled locally, so
        the blocked agent thread returns. Called from the gateway connection's thread. ``owner`` is the
        thread asking: its clarify question may still wait behind another asker's, which stays open."""
        # Each modal's response queue is an unbounded queue.Queue: put() never blocks or raises.
        if method == "clarify" and owner is not None:
            state = self._clarify_line.withdraw(owner)  # a question not yet showing never opens
            if state is not None:
                if self._clarify_state is state:
                    self._clarify_teardown()
                state["response_queue"].put(None)
            return
        if method == "clarify" and self._clarify_state:
            state = self._clarify_state
            self._clarify_teardown()
            state["response_queue"].put(None)
        elif method in ("sudo", "vault.unlock_prompt", "vault.save_login", "vault.code") and self._sudo_state:
            # The vault prompts reuse the sudo panel's state and queue; "" ends them as declined.
            self._sudo_state["response_queue"].put("")
        elif method == "secret" and getattr(self, "_secret_state", None):
            self._cancel_secret_capture()

    def _sudo_password_callback(self) -> str:
        """Prompt for a sudo password through the prompt_toolkit UI (agent thread); clarify-style
        state + queue answered by the Enter binding."""
        from cli import _DIM, _RST, _cprint

        response_queue = queue.Queue()
        self._capture_modal_input_snapshot()
        self._sudo_state = {"response_queue": response_queue}
        self._sudo_deadline = _time.monotonic() + 45
        self._ring_bell(prompt=True, context=t("cli.secret.bell_sudo"))
        self._paint_now()

        result = self._poll_modal_queue(response_queue, "_sudo_deadline", refresh=0)
        self._sudo_state = None
        self._sudo_deadline = 0
        self._restore_modal_input_snapshot()
        self._paint_now()
        if result is _TIMED_OUT:
            _cprint(f"\n{_DIM}  {t('cli.secret.sudo_timeout')}{_RST}")
            return ""
        if result:
            _cprint(f"\n{_DIM}  {t('cli.secret.sudo_received')}{_RST}")
        else:
            _cprint(f"\n{_DIM}  {t('cli.secret.sudo_skipped')}{_RST}")
        return result

    def _approval_callback(self, command: str, description: str,
                           *, allow_permanent: bool = True,
                           allow_session: bool = True,
                           smart_denied: bool = False, why: str | None = None,
                           kind: str = "command", title: str | None = None,
                           jobs: list | None = None, optional: bool = False, settled=None) -> str:
        """Dangerous-command approval through the prompt_toolkit UI (agent thread).

        ``why`` (which policy asked, what saved choices already cover) is shown under the
        description, the panel's truncatable tail, so it never pushes the command or choices off.

        Choices: once / session / always / deny (see ``_approval_choices``), plus 'view' for long
        commands and any text the panel cuts; ``kind`` picks the card copy (``hermes_cli/cli_approval_kinds.py``) and
        ``title`` replaces its header for a consent question that is not a shell command (MCP, card fill). ``jobs`` (a
        batched schedule card) adds per-job toggles; the answer then carries the kept jobs as
        ``include``. ``_approval_lock`` serializes concurrent requests (parallel delegation subtasks)
        so the shared ``_approval_state`` / ``_approval_deadline`` aren't clobbered. ``optional``: a job
        suggestion, which a typed message dismisses. ``settled`` (a gateway session) says the card was withdrawn or answered elsewhere: the panel closes, answering nothing. Its ``"timeout"`` closes it as timed out, whatever this panel's own countdown says.
        """
        from agent.redact_approval_display import sanitize_command_for_display
        from cli import CLI_CONFIG, _DIM, _RST, _cprint
        from hermes_cli.cli_tui_mixin import _approval_panel_rows

        card = approval_card(kind)
        subject = card.subject(command, description)[0]
        with self._approval_lock:
            timeout = int(CLI_CONFIG.get("approvals", {}).get("timeout", 300))
            response_queue = queue.Queue()
            batch = BatchJob.parse(jobs or ())
            kept: set[int] = {job.index for job in batch}
            state: dict[str, Any] = {
                "command": command,
                "description": f"{description}\n{why}" if why else description,
                "kind": kind,
                "title": sanitize_command_for_display(title or ""),
                "optional": optional,
                "choices": card.choices(self._approval_choices(
                    command,
                    allow_permanent=allow_permanent,
                    allow_session=allow_session,
                    smart_denied=smart_denied)),
                "selected": 0,
                "body_printed": False,
                "shown_at": None,  # set by the first draw (approval_drawn)
                "response_queue": response_queue,
                **({"jobs": batch, "kept": kept} if batch else {})}
            # The job goes to scrollback only when the panel's row budget cuts it (a short pane cuts even one
            # long line), so it is shown once, never above the panel and again inside it. ``body_printed``
            # records it, because a resize re-lays the panel and only a printed job may be "printed above".
            layout = fit_approval_panel(state, _approval_panel_rows())
            if card.body_is_description and layout.body_cut:
                _cprint(f"\n{subject}\n")
                state["body_printed"] = True
            # Published only now, so no paint sees the panel before ``body_printed`` is settled.
            self._approval_state = state
            self._approval_deadline = _time.monotonic() + timeout
            self._ring_bell(prompt=True, context=t("cli.approval.bell_context"), detail=subject)
            # Voice supervisor: the user may be away from the screen — say so.
            _rt_ctrl = getattr(self, "_voice_rt_ctrl", None)
            if _rt_ctrl is not None and self._voice_realtime_supervisor_active():  # ty: ignore[missing-attribute]
                _rt_ctrl.notify(t("cli.voice.realtime.approval_spoken"))
            self._paint_now()

            result = self._poll_modal_queue(response_queue, "_approval_deadline", settled=settled)
            # Answered after the gateway's time ran out: nothing was approved, so the panel says it timed out.
            timed_out = result is _TIMED_OUT or (settled is not None and settled() == "timeout")
            if batch and not timed_out and result is not _SETTLED:
                result = batch_answer(result, kept)
            self._approval_state = None
            self._approval_deadline = 0
            self._paint_now()
            if result is _SETTLED:
                return "cancelled"
            if timed_out:
                _cprint(f"\n{_DIM}  {card.timeout_label(bool(batch))}{_RST}")
                self._persist_prompt_summary(
                    card.icon, t(card.label_key), subject, t("cli.approval.timed_out_no_response"))
                return "timeout"
            self._persist_prompt_summary(card.icon, t(card.label_key), subject, card.outcome_label(result, len(batch)))
            return result

    def _approval_choices(self, command: str, *, allow_permanent: bool = True,
                          allow_session: bool = True,
                          smart_denied: bool = False) -> list[str]:
        """Smart-DENY overrides and re-ask-every-time gates (allow_session=False) show only
        once/deny; ``allow_permanent=False`` for another reason hides only 'always'."""
        if smart_denied or not allow_session:
            choices = ["once", "deny"]
        elif allow_permanent:
            choices = ["once", "session", "always", "deny"]
        else:
            choices = ["once", "session", "deny"]
        if len(command) > LONG_COMMAND:
            choices.append("view")
        return choices

    @staticmethod
    def _approval_key_too_early(state: dict, choice: str) -> bool:
        """True when a key would APPROVE a prompt that appeared under the user's fingers.

        An Enter or digit typed for the composer (sending a steer, finishing a line) can land in the
        approval panel the instant it paints, and the default selection is "once". For the first
        ``_APPROVAL_KEY_GRACE_S`` only deny and view act; approving keys are swallowed and the user
        presses again once they have seen the command.
        """
        if choice in ("deny", "view"):
            return False
        shown_at = state.get("shown_at", 0.0)
        return shown_at is None or _time.monotonic() - shown_at < _APPROVAL_KEY_GRACE_S

    def _approval_pick(self, idx: int) -> bool:
        """Move the approval highlight to a digit's choice; False when out of range or too early.

        A swallowed early digit must not move the highlight either: a later deliberate Enter would
        otherwise commit the stray choice.
        """
        state = self._approval_state
        if not state or idx >= len(state["choices"]) or self._approval_key_too_early(state, state["choices"][idx]):
            return False
        state["selected"] = idx
        return True

    def _handle_approval_selection(self) -> None:
        """Process the currently selected dangerous-command approval choice."""
        state = self._approval_state
        if not state:
            return
        raw_selected = state.get("selected", 0)
        selected = raw_selected if isinstance(raw_selected, int) else 0
        choices = state.get("choices")
        if not isinstance(choices, list):
            choices = []
        if not (0 <= selected < len(choices)):
            return
        chosen = choices[selected]
        if self._approval_key_too_early(state, chosen):
            return
        if chosen == "view":
            print_full_approval_text(state)
            state["show_full"] = True
            new_choices = [choice for choice in choices if choice != "view"]
            state["choices"] = new_choices
            if selected >= len(new_choices):
                state["selected"] = max(0, len(new_choices) - 1)
            self._invalidate()
            return
        state["response_queue"].put(chosen)
        self._approval_state = None
        self._invalidate()

    def _vault_unlock_callback(self, backend_name: str, display_name: str) -> str:
        """Masked master-password prompt for an external password manager (agent thread).
        Reuses the sudo panel state so rendering, Enter/ESC handling and interrupt cleanup are shared."""
        from cli import _DIM, _RST, _cprint

        response_queue = queue.Queue()
        self._capture_modal_input_snapshot()
        self._sudo_state = {"response_queue": response_queue, "vault_backend": display_name}
        self._sudo_deadline = _time.monotonic() + 120
        self._ring_bell(prompt=True, context=t("cli.secret.bell_unlock", name=display_name))
        self._paint_now()

        result = self._poll_modal_queue(response_queue, "_sudo_deadline", refresh=0)
        self._sudo_state = None
        self._sudo_deadline = 0
        self._restore_modal_input_snapshot()
        self._paint_now()
        if result is _TIMED_OUT or not result:
            _cprint(f"\n{_DIM}  {t('cli.secret.stays_locked', name=display_name)}{_RST}")
            _raise_if_unanswered(result)
            return ""
        _cprint(f"\n{_DIM}  {t('cli.secret.unlocking_for_session', name=display_name)}{_RST}")
        return result

    def _vault_save_login_callback(self, origin: str, site: str):
        """Two-step "save this login" prompt (identifier shown, password masked) on the sudo panel; the
        answer goes to the vault store, never to the model. None = declined."""
        from cli import _DIM, _RST, _cprint

        answer: dict = {}
        for step in ("identifier", "password"):
            response_queue = queue.Queue()
            self._capture_modal_input_snapshot()
            self._sudo_state = {"response_queue": response_queue, "vault_save": {"site": site, "origin": origin,
                                                                                  "step": step}}
            self._sudo_deadline = _time.monotonic() + 180
            if step == "identifier":
                self._ring_bell(prompt=True, context=t("cli.secret.bell_save_login", site=site))
            self._paint_now()
            result = self._poll_modal_queue(response_queue, "_sudo_deadline", refresh=0)
            self._sudo_state = None
            self._sudo_deadline = 0
            self._restore_modal_input_snapshot()
            self._paint_now()
            if result is _TIMED_OUT or not result:
                _cprint(f"\n{_DIM}  {t('cli.secret.login_not_saved', site=site)}{_RST}")
                _raise_if_unanswered(result)
                return None
            answer[step] = result
        _cprint(f"\n{_DIM}  {t('cli.secret.login_saved', site=site)}{_RST}")
        return answer

    def _vault_code_callback(self, site: str, hint: str) -> str:
        """One-time-code prompt (shown as typed; a 6-digit code is not a secret worth masking and users
        need to see typos) on the sudo panel. "" = declined/timed out."""
        from cli import _DIM, _RST, _cprint

        response_queue = queue.Queue()
        self._capture_modal_input_snapshot()
        self._sudo_state = {"response_queue": response_queue, "vault_code": {"site": site, "hint": hint}}
        self._sudo_deadline = _time.monotonic() + 180
        self._ring_bell(prompt=True, context=t("cli.secret.bell_verification_code", site=site))
        self._paint_now()
        result = self._poll_modal_queue(response_queue, "_sudo_deadline", refresh=0)
        self._sudo_state = None
        self._sudo_deadline = 0
        self._restore_modal_input_snapshot()
        self._paint_now()
        if result is _TIMED_OUT or not result:
            _cprint(f"\n{_DIM}  {t('cli.secret.code_not_entered', site=site)}{_RST}")
            _raise_if_unanswered(result)
            return ""
        _cprint(f"\n{_DIM}  {t('cli.secret.code_entered', site=site)}{_RST}")
        return result

    def _secret_capture_callback(self, var_name: str, prompt: str, metadata=None) -> dict:
        self._capture_modal_input_snapshot()
        try:
            return prompt_for_secret(self, var_name, prompt, metadata)
        finally:
            self._restore_modal_input_snapshot()
            self._paint_now()

    def _capture_modal_input_snapshot(self) -> None:
        """Temporarily clear the input buffer and save the user's in-progress draft."""
        if getattr(self, "_modal_input_snapshot", None) is not None or not getattr(self, "_app", None):
            return
        try:
            buf = self._app.current_buffer
            self._modal_input_snapshot = {"text": buf.text, "cursor_position": buf.cursor_position}
            buf.reset()
        except Exception:
            self._modal_input_snapshot = None

    def _restore_modal_input_snapshot(self) -> None:
        """Restore any draft text that was present before a modal prompt opened."""
        snapshot = getattr(self, "_modal_input_snapshot", None)
        self._modal_input_snapshot = None
        if not snapshot or not getattr(self, "_app", None):
            return
        try:
            buf = self._app.current_buffer
            buf.text = snapshot.get("text", "")
            buf.cursor_position = min(snapshot.get("cursor_position", 0), len(buf.text))
        except Exception:
            pass

    def _clear_active_overlays_for_interrupt(self) -> None:
        """Drain and clear every input-blocking overlay left by an interrupted agent: the worker
        thread is gone but the state dict still gates input (frozen terminal until its timeout).
        Push a safe value onto each queue (approval -> "deny", others -> cancel), nil the state,
        restore the draft; each step is wrapped so a dead queue can't block the others."""
        def _put(state, value) -> None:
            try:
                state["response_queue"].put(value)
            except Exception:
                pass

        if self._approval_state:
            _put(self._approval_state, "deny")
            self._approval_state = None
        if self._connection_state:
            self._connection_interrupt()
        if self._clarify_state:
            _put(self._clarify_state, None)
            self._clarify_state = None
            self._clarify_freetext = False
            self._clarify_multi_base = None
        if self._sudo_state:
            _put(self._sudo_state, "")
            self._sudo_state = None
            self._sudo_deadline = 0
            self._restore_modal_input_snapshot()
        if self._secret_state:
            try:
                self._cancel_secret_capture()
            except Exception:
                self._secret_state = None

    def _submit_secret_response(self, value: str) -> None:
        if not self._secret_state:
            return
        self._secret_state["response_queue"].put(value)
        self._secret_state = None
        self._secret_deadline = 0
        self._paint_now()  # direct paint so the secret panel clears at once (no throttle)

    def _cancel_secret_capture(self) -> None:
        self._submit_secret_response("")

    def _clear_secret_input_buffer(self) -> None:
        if getattr(self, "_app", None):
            try:
                self._app.current_buffer.reset()
            except Exception:
                pass
