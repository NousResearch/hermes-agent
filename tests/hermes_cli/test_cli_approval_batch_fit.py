"""A batched job card in the classic CLI fits its rows and cells: every digit toggles a row on screen.

Review of 88efed60: rows were clipped to a fixed 60 characters, not to the panel's measured width with
the checkbox and number prefix, so at 100x24 with twelve 60-character names only jobs 1-5 were visible
while digits 6-9 toggled jobs off screen, and the paging hint (``0``) was hidden even with short names.
"""
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.cli_approval_kinds import BatchJob, batch_full_text, jobs_page
from hermes_cli.cli_approval_panel import approval_panel_layout
from hermes_cli.cli_render import _cells
from hermes_cli.cli_tui_mixin import _approval_panel_rows

CHOICES = ["once", "session", "always", "deny"]


def _state(names):
    rows = [{"index": i, "name": n, "summary": f'"{n}" (daily 09:00): remind the user. ' + "detail " * 12}
            for i, n in enumerate(names, 1)]
    description = "\n".join([f"Schedule these {len(rows)} jobs:", *(f"{r['index']}. {r['summary']}" for r in rows)])
    jobs = BatchJob.parse(rows)
    return {"kind": "schedule", "command": "<cronjob_manage>", "description": description, "jobs": jobs,
            "kept": {j.index for j in jobs}, "choices": list(CHOICES), "selected": 0}


def _lay(state, cols, rows):
    with patch("shutil.get_terminal_size", return_value=shutil.os.terminal_size((cols, rows))):
        available = _approval_panel_rows()
        return approval_panel_layout(state, available), available


def _visible_checklist(layout):
    return [row for row in layout.body_rows if row.startswith(("[x] ", "[ ] "))]


def _drawn(layout):
    # top border + title (+ blank) + body + (blank) + choices + bottom border
    return (3 if layout.compact else 5) + len(layout.body_rows) + len(layout.choice_rows)


@pytest.mark.parametrize("cols, rows", [(100, 24), (80, 24), (100, 18), (60, 30), (100, 40)])
@pytest.mark.parametrize("names", [
    [f"Job {i:02d} " + "x" * 53 for i in range(1, 13)],          # twelve 60-character names
    [f"J{i}" for i in range(1, 13)],                             # twelve short names: still pages
    [f"第{i}项任务：检查护照与登机牌并准备行李" * 2 for i in range(1, 13)],  # CJK: two cells each
])
def test_every_digit_maps_to_a_row_on_screen_and_the_page_turn_shows(cols, rows, names):
    state = _state(names)
    layout, available = _lay(state, cols, rows)
    width = layout.box_width - 2
    shown = jobs_page(state["jobs"], state.get("page", 0), state["page_size"])
    visible = _visible_checklist(layout)
    assert len(visible) == len(shown) >= 1, (visible, state["page_size"])
    for d, (row, job) in enumerate(zip(visible, shown), 1):
        assert _cells(row) <= width and f"{d}: {job.index}." in row, row  # one row, never wrapped
    assert any("0 ⇒" in row for row in layout.body_rows), layout.body_rows  # the page turn is readable
    assert _drawn(layout) <= available
    assert all(_cells(r) <= width for r in layout.body_rows)


def test_a_resize_keeps_the_first_job_shown_and_the_digits_on_screen():
    state = _state([f"Job {i:02d} " + "x" * 53 for i in range(1, 13)])
    _lay(state, 100, 40)
    big = state["page_size"]
    state["page"] = 1  # the second page of the tall layout
    first = jobs_page(state["jobs"], 1, big)[0]
    layout, available = _lay(state, 100, 18)  # shrink
    small = state["page_size"]
    assert small < big
    shown = jobs_page(state["jobs"], state["page"], small)
    assert first in shown and len(_visible_checklist(layout)) == len(shown)
    assert _drawn(layout) <= available
    layout, _ = _lay(state, 100, 40)  # grow back
    assert first in jobs_page(state["jobs"], state["page"], state["page_size"])


def test_the_digit_keys_toggle_exactly_the_rows_drawn():
    from cli import HermesCLI
    state = _state([f"Job {i:02d} " + "x" * 53 for i in range(1, 13)])
    _lay(state, 100, 24)
    cli = HermesCLI.__new__(HermesCLI)
    cli._approval_state = state
    event = SimpleNamespace(app=SimpleNamespace(invalidate=MagicMock()))
    shown = jobs_page(state["jobs"], 0, state["page_size"])
    cli._tui_make_approval_number_handler(len(shown) - 1)(event)  # the last digit on screen
    assert state["kept"] == {j.index for j in state["jobs"]} - {shown[-1].index}
    if len(shown) < 9:  # a digit past the rows drawn does nothing (it never reaches a job off screen)
        before = set(state["kept"])
        cli._tui_make_approval_number_handler(len(shown))(event)
        assert state["kept"] == before
    cli._tui_make_approval_number_handler(9)(event)  # 0 turns the page
    assert state["page"] == 1


def test_a_job_with_a_multi_line_task_is_shown_once():
    """Review of 88efed60: a summary holding a newline never matched a single description line, so its
    text was listed and also left in place. The lines around the jobs stay."""
    rows = [{"index": 1, "name": "Pack", "summary": "\"Pack\" (once): pack\n- passport\n- charger"},
            {"index": 2, "name": "Taxi", "summary": "\"Taxi\" (once): book it"}]
    description = "\n".join(["Schedule these 2 jobs:", *(f"{r['index']}. {r['summary']}" for r in rows), "Why: a trip"])
    header, rest = batch_full_text(description, BatchJob.parse(rows))
    assert header == "Schedule these 2 jobs:"
    assert rest == description.partition("\n")[2]
