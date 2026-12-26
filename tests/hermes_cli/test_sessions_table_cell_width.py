"""``hermes sessions`` tables keep their columns aligned when a title or preview holds wide characters."""

from argparse import Namespace

import pytest
from wcwidth import wcswidth, wcwidth

from hermes_cli import sessions_cmd
from hermes_cli.sessions_cmd_browse import _format_row

TEXTS = [
    "fix the login test",
    "로그인 테스트",
    "로그인 테스트가 실패하는 원인을 찾아서 고쳐 주고 결과를 알려 줘 그리고 문서도 고쳐 줘",
    "修复登录测试",
    "⚠️ warning",
    "❤️ release notes",
    "👨‍👩‍👧‍👦 family",
    "👩‍💻 " * 14,
]


def _cells_before(line: str, marker: str) -> int:
    return wcswidth(line[:line.index(marker)])


@pytest.mark.parametrize("titled", [False, True])
def test_list_columns_line_up(tmp_path, capsys, titled):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    with open_persistence(profile_scope(home=tmp_path)) as store:
        for i, text in enumerate(TEXTS):
            seed_session(store, f"sess_{i}", "cli", **({"title": f"{text} {i}"} if titled else {}))
            seed_messages(store, f"sess_{i}", {"role": "user", "content": text})
        sessions_cmd._cmd_list(Namespace(limit=20, source=None, workspace=None), persistence=store)
    lines = capsys.readouterr().out.splitlines()
    rows = [line for line in lines if "sess_" in line]
    assert len(rows) == len(TEXTS)
    assert {_cells_before(row, "sess_") for row in rows} == {_cells_before(lines[0], "ID")}


def test_pinned_columns_line_up(tmp_path, capsys):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    with open_persistence(profile_scope(home=tmp_path)) as store:
        for i, text in enumerate(TEXTS):
            seed_session(store, f"sess_{i}", "cli", title=f"{i} {text}", pinned=True)
        sessions_cmd._cmd_pinned(Namespace(), persistence=store)
    lines = capsys.readouterr().out.splitlines()
    rows = [line for line in lines if "sess_" in line]
    assert len(rows) == len(TEXTS)
    assert {_cells_before(row, "sess_") for row in rows} == {_cells_before(lines[0], "ID")}


def test_browse_status_tag_stays_in_its_column():
    """The curses picker repaints the tag at a fixed cell, so a drifting row is overwritten mid-text.
    ncurses adds up the characters' own widths, unlike the terminal, so the row is measured that way."""
    rows = [_format_row({"id": "sess", "title": text, "_status": "complete", "source": "cli"}, 100) for text in TEXTS]
    assert len({sum(max(wcwidth(ch), 0) for ch in row[:row.index("done")]) for row in rows}) == 1
