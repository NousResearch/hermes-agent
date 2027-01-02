"""``create_task`` names the ``initial_status`` value it rejected.

``kanban_db.create_task()`` refuses an ``initial_status`` outside
``VALID_INITIAL_STATUSES``. The message used to list only the legal values, so a
caller that sent something else — the tool path in ``tools/kanban_tools.py``
forwards the raw argument, and a ``pre_tool_call`` hook can inject one — got the
same value-less error on every retry and could not tell which value it had
actually passed.

The contract pinned here: the ``ValueError`` keeps its original prefix (so
anything matching on ``initial_status must be one of`` keeps working) and names
the rejected value with ``!r``, which keeps the type visible (``'triage'`` vs
``None`` vs ``123``). Valid values are unaffected.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_constants import VALID_INITIAL_STATUSES


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kbc.init_db()
    return home


def test_rejected_initial_status_names_the_value(kanban_home: Path) -> None:
    with kbc.connect_closing() as conn:
        with pytest.raises(ValueError) as excinfo:
            kb.create_task(conn, title="t", initial_status="triage")

    message = str(excinfo.value)
    assert f"initial_status must be one of {sorted(VALID_INITIAL_STATUSES)}" in message
    assert "(got 'triage')" in message


@pytest.mark.parametrize("rejected", [None, 123])
def test_non_string_initial_status_is_echoed_not_a_type_error(
    kanban_home: Path, rejected: object
) -> None:
    """``!r`` renders whatever the caller passed; a non-string must not blow up earlier."""
    with kbc.connect_closing() as conn:
        with pytest.raises(ValueError) as excinfo:
            kb.create_task(conn, title="t", initial_status=rejected)  # type: ignore[arg-type]

    assert f"(got {rejected!r})" in str(excinfo.value)


@pytest.mark.parametrize(
    ("initial_status", "expected_status"),
    [("running", "ready"), ("blocked", "blocked")],
)
def test_valid_initial_status_still_creates_the_task(
    kanban_home: Path, initial_status: str, expected_status: str
) -> None:
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="t", initial_status=initial_status)
        task = kb.get_task(conn, task_id)

    assert task is not None
    assert task.status == expected_status
