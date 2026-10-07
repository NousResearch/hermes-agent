"""Row layout and keys of the classic CLI approval panel (moved from ``cli_tui_mixin``).

One computation serves both the drawing (``CLITuiMixin._get_approval_display_fragments``) and the
callback's decision to print a schedule card's job to scrollback first
(``CLIModalMixin._approval_callback``), which reads the row budget at open time. A resize re-lays
the panel, so its cut notice claims "full job printed above" only when ``state["body_printed"]``
records that the job really went to scrollback; otherwise it asks for a bigger terminal.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.i18n import t
from hermes_cli.cli_approval_kinds import (JOBS_PAGE, approval_card, batch_checklist, batch_full_text, jobs_page,
                                           typing_past_suggestion)
from hermes_cli.cli_tui_wrap import _context_rows, _num_prefix, _wrap_rows


@dataclass(frozen=True)
class ApprovalPanelLayout:
    title: str
    box_width: int
    body_rows: list[str]
    choice_rows: list[tuple[int, str]]
    description_rows: list[str]
    compact: bool
    body_cut: bool  # the body did not fit and ends in the card's truncated notice
    description_cut: bool = False  # the description needs more rows than normal spacing leaves it
    top_note: str = ""  # shown in the top border when the rows have no room to say the description was cut


# Characters from which a command always offers "Show full command" and starts collapsed to a few rows.
LONG_COMMAND = 70


def print_full_approval_text(state: dict) -> None:
    """"Show full command": the whole command and description to scrollback, where the terminal can
    scroll them; the panel keeps its fixed row budget. The unverified model context follows whole, under its
    own heading. Escaped like every approval surface, so a raw escape or bidi character cannot recolour,
    reorder or hide part of it."""
    from agent.redact_approval_display import sanitize_command_for_display
    from cli import _BOLD, _RST, _cprint

    parts = [f"\n{_BOLD}{t('cli.tui.approval_title')}{_RST}", sanitize_command_for_display(state["command"])]
    for text in filter(None, (state.get("description"), state.get("context"))):
        parts += ["", sanitize_command_for_display(text)]
    _cprint("\n".join(parts) + "\n")


def _fit_rows(rows: list[str], budget: int, notice: str, wrap, width: int) -> list[str]:
    """*rows* cut to *budget*, always visibly: ending in the wrapped *notice*, or in "…" on the last
    row when the notice would leave no room for the text itself."""
    if len(rows) <= budget:
        return rows
    notice_rows = wrap(notice, width)
    if len(notice_rows) < budget:
        return rows[:budget - len(notice_rows)] + notice_rows
    return [*rows[:budget - 1], wrap(rows[budget - 1], width - 2)[0] + " …"] if budget > 0 else []


def _cut_notice(state: dict, printed_key: str, unprinted_key: str) -> str:
    if state.get("show_full"):
        return t(printed_key)
    if "view" in state["choices"]:
        return t("cli.tui.approval_choose_full", label=t("cli.tui.approval_view"))
    return t(unprinted_key)


def _description_part(state: dict, description: str, room: int, compact: bool, wrap,
                      width: int) -> tuple[list[str], bool, bool, str]:
    """``(rows, compact, cut, top note)`` for the description in the *room* the command and choices leave.
    A cut description always says so: the separator blanks go first when they take the rows its notice
    needs, and if it still has no room the note goes into the top border, which costs no row. *cut* is
    measured before the blanks go, so dropping them never withdraws the full view."""
    rows = wrap(description, width) if description else []
    budget = max(0, min(room - (3 if compact else 6), 10))  # chrome; full mode adds a blank above the description
    if len(rows) <= budget:
        return rows, compact, False, ""
    notice = _cut_notice(state, "cli.tui.approval_description_printed_above", "cli.tui.approval_description_truncated")
    notice_rows = len(wrap(notice, width))
    if not compact and budget <= notice_rows:
        compact, budget = True, min(room - 3, 10)
    rows, whole = _fit_rows(rows, budget, notice, wrap, width), len(rows) <= budget
    if whole or budget > notice_rows:
        return rows, compact, True, ""
    from hermes_cli.cli_render import _cells, _clip_cells
    note, limit = t("cli.tui.approval_description_truncated"), width - 1  # the border's own "─ " and " "
    printed = t("cli.tui.approval_description_printed_above")
    if state.get("show_full") and _cells(printed) <= limit:
        note = printed
    return rows, compact, True, _clip_cells(note, limit)


def approval_panel_layout(state: dict, available: int) -> ApprovalPanelLayout:
    """The panel for ``state`` in ``available`` terminal rows. Title + body + choices always render;
    the description sits last and takes only the rows left over."""
    from cli import _panel_box_width, _wrap_panel_text_keep_ws
    wrap = _wrap_panel_text_keep_ws
    card = approval_card(state.get("kind"))
    command, description = card.subject(state["command"], state["description"])
    jobs = state.get("jobs")
    title = t(card.batch_title_key if jobs and card.batch_title_key else card.title_key)
    if jobs:
        return _batch_layout(state, available, card, title)
    choices = state["choices"]
    selected = state.get("selected", 0)

    preview_lines = wrap(description, 60)
    preview_lines.extend(wrap(command, 60))
    for i, choice in enumerate(choices):
        prefix = '❯ ' if i == selected else '  '
        preview_lines.extend(wrap(f"{prefix}{card.choice_label(choice)}", 60, subsequent_indent="  "))
    box_width = _panel_box_width(title, preview_lines)
    inner_text_width = max(8, box_width - 2)

    cmd_wrapped = wrap(command, inner_text_width)
    if not state.get("show_full", False) and "view" in choices and len(command) > LONG_COMMAND and len(cmd_wrapped) > 4:
        cmd_wrapped = cmd_wrapped[:3] + wrap(
            t("cli.tui.approval_choose_full", label=t("cli.tui.approval_view")), inner_text_width)
    # On a batched card the number keys toggle jobs, so the choices carry no number.
    choice_labels = [
        f"{'❯' if i == selected else ' '} {'' if jobs else f'{_num_prefix(i)}. '}{card.choice_label(choice)}"
        for i, choice in enumerate(choices)]
    choice_wrapped = _wrap_rows(wrap, choice_labels, inner_text_width, "    ")

    # Full chrome = top border + title + blank + blank-between-cmd/choices + bottom border (5); when
    # that doesn't fit, drop the separator blanks (3) so every choice stays on-screen.
    compact = 5 + len(cmd_wrapped) + len(choice_wrapped) > available
    chrome_rows = 3 if compact else 5

    # A body too long to leave room for the choices is cut so approve/deny still render (>= 1 body row).
    max_cmd_rows = max(1, available - chrome_rows - len(choice_wrapped))
    body_cut = len(cmd_wrapped) > max_cmd_rows
    if body_cut and not card.body_is_description:
        cmd_wrapped = _fit_rows(cmd_wrapped, max_cmd_rows, _cut_notice(state, card.truncated_key, "cli.tui.detail_truncated"),
                                wrap, inner_text_width)
    elif body_cut:
        keep = max(1, max_cmd_rows - 1) if max_cmd_rows > 1 else 1
        notice = card.truncated_key if state.get("body_printed") else "cli.approval.schedule_truncated_enlarge"
        cmd_wrapped = cmd_wrapped[:keep] + wrap(t(notice), inner_text_width)

    # Remaining rows go to the description, capped at 10.
    room = available - len(cmd_wrapped) - len(choice_wrapped)
    desc_wrapped, compact, description_cut, top_note = _description_part(
        state, description, room, compact, wrap, inner_text_width)
    # The unverified model context (``state["context"]``): its own section in the rows all of the above leaves,
    # so it changes nothing else here, and none after a description that is absent or cut. The rows are the
    # normally spaced panel's: one without separator blanks has cut its description or has under 5 rows left.
    if desc_wrapped and not description_cut:
        desc_wrapped += _context_rows(wrap, state.get("context"), inner_text_width, room - 6 - len(desc_wrapped))
    return ApprovalPanelLayout(
        title, box_width, cmd_wrapped, choice_wrapped, desc_wrapped, compact, body_cut, description_cut, top_note)


def fit_approval_panel(state: dict, available: int) -> ApprovalPanelLayout:
    """The panel's layout, on opening and on every redraw. The first time a command card's text does not fit
    (many lines, a long description, a window made smaller) it gains "Show full command". That choice goes
    last and stays when the window grows again, so no key ever changes its meaning; once used it is not
    offered again."""
    layout = approval_panel_layout(state, available)
    if ((layout.body_cut or layout.description_cut) and "view" not in state["choices"]
            and not state.get("show_full") and not approval_card(state.get("kind")).body_is_description):
        state["choices"] = [*state["choices"], "view"]
        layout = approval_panel_layout(state, available)
    return layout


def _batch_layout(state: dict, available: int, card, title: str) -> ApprovalPanelLayout:
    """A batched card: header, one row per job of the page, the hint, then the choices. The page is
    sized to the rows the panel has (1-9), so every digit toggles a row on screen; each row is clipped
    to the panel's measured cells (prefix included, CJK as two) and never wraps; the hint (with the
    page turn first) is reserved. Each job's full text follows when it fits; otherwise the body is
    cut and the whole card goes to scrollback (``body_cut``)."""
    from cli import _panel_box_width, _wrap_panel_text_keep_ws as wrap
    from hermes_cli.cli_render import _clip_cells
    jobs, selected = state["jobs"], state.get("selected", 0)
    header, full = batch_full_text(state["description"], jobs)
    labels = [f"{'❯' if i == selected else ' '} {card.choice_label(c)}" for i, c in enumerate(state["choices"])]
    box_width = _panel_box_width(title, [header, *labels, *(f"[x] 9: {j.index}. {j.label()}" for j in jobs)])
    width = max(8, box_width - 2)
    choice_rows = _wrap_rows(wrap, labels, width, "    ")
    head_rows = wrap(header, width) if header else []

    def fit(chrome: int) -> tuple[int, list[str], str]:
        size = min(JOBS_PAGE, len(jobs))
        for _ in range(3):  # the hint's rows depend on whether the card pages, which depends on size
            _rows, hint = batch_checklist(jobs, state["kept"], state.get("page", 0), size, width, _clip_cells)
            room = available - chrome - len(head_rows) - len(wrap(hint, width)) - len(choice_rows)
            size = max(1, min(JOBS_PAGE, len(jobs), room))
        return size, *batch_checklist(jobs, state["kept"], state.get("page", 0), size, width, _clip_cells)

    compact = False
    size, rows, hint = fit(5)
    if size < min(JOBS_PAGE, len(jobs)):
        compact = True
        size, rows, hint = fit(3)
    previous = state.get("page_size")
    if previous and previous != size:  # a resize: keep the first job shown on the new page
        first = jobs_page(jobs, state.get("page", 0), previous)[0]
        state["page"] = jobs.index(first) // size
        rows, hint = batch_checklist(jobs, state["kept"], state["page"], size, width, _clip_cells)
    state["page_size"] = size
    body = [*head_rows, *rows, *wrap(hint, width)]
    room = available - (3 if compact else 5) - len(body) - len(choice_rows)
    full_rows = wrap(full, width) if full else []
    body_cut = len(full_rows) > room
    if not body_cut:
        body += full_rows
    elif room > 0:
        notice = card.truncated_key if state.get("body_printed") else "cli.approval.schedule_truncated_enlarge"
        body += wrap(t(notice), width)[:room]
    return ApprovalPanelLayout(title, box_width, body, choice_rows, [], compact, body_cut)


# ---- keys ----------------------------------------------------------------------------------------

def approval_digit(cli, idx: int, event) -> None:
    """Digit key *idx* (0-8 for 1-9, 9 for 0) on the open panel. While a job suggestion's panel has a
    message being typed, the digit is part of the message. On a batched card 1-9 keep or drop that job of
    the page shown and 0 turns the page (Enter answers); on any other card the digit picks that choice."""
    state = cli._approval_state
    buf = getattr(event.app, "current_buffer", None)
    if buf is not None and typing_past_suggestion(state, buf.text):
        buf.insert_text(str((idx + 1) % 10))
        return
    if state and state.get("jobs"):
        shown = jobs_page(state["jobs"], state.get("page", 0), state.get("page_size", JOBS_PAGE))  # rows drawn
        if idx == 9:
            if len(shown) < len(state["jobs"]):
                state["page"] = state.get("page", 0) + 1
        elif idx < len(shown):
            state["kept"].symmetric_difference_update({shown[idx].index})
        event.app.invalidate()
        return
    if cli._approval_pick(idx):
        cli._handle_approval_selection()
        event.app.invalidate()


def approval_enter(cli, event) -> bool:
    """Enter on the open panel: answer it with the highlighted choice (True). A job suggestion with a
    message typed under it is dismissed instead (nothing saved, not a deny) and False tells the caller to
    send the message like any other input; a required card always answers."""
    state = cli._approval_state
    if typing_past_suggestion(state, event.app.current_buffer.text):
        from approval.prompt import Unanswered  # health: allow PLC0415 -- the gate loads on first use
        from approval.schedule_card import DISMISSED_BY_INPUT  # health: allow PLC0415 -- the gate loads on first use
        cli._approval_state = None
        # After this key's handler has sent the message: a gateway session's owner withdraws the card when
        # the message arrives, and its wire has no "dismissed" answer, so ours would settle it as a deny.
        event.app.loop.call_soon(state["response_queue"].put, Unanswered(DISMISSED_BY_INPUT))
        return False
    cli._handle_approval_selection()
    return True
