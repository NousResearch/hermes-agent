from hermes_cli.curses_ui import (
    _filter_indices,
    _move_filtered_cursor,
    _reconcile_cursor,
)


def test_reconcile_cursor_moves_to_first_visible_match():
    assert _reconcile_cursor([2, 4], 0) == (2, 0)
    assert _reconcile_cursor([2, 4], 4) == (4, 1)
