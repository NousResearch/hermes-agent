import json

import pytest

from tools.tool_summary import summarize


PYTEST_FIXTURES = [
    (
        "============================= test session starts ==============================\n"
        "collected 3 items\n\n"
        "tests/test_api.py .F.\n\n"
        "=================================== FAILURES ===================================\n"
        "____________________________ test_rejects_empty ____________________________\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_api.py::test_rejects_empty - AssertionError\n"
        "========================= 1 failed, 2 passed in 0.12s ==========================",
        ("FAILED tests/test_api.py::test_rejects_empty - AssertionError", "1 failed, 2 passed in 0.12s"),
    ),
    (
        "=========================== short test summary info ============================\n"
        "ERROR tests/test_db.py - RuntimeError: unavailable\n"
        "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!\n"
        "=============================== 1 error in 0.20s ===============================",
        ("ERROR tests/test_db.py - RuntimeError: unavailable", "1 error in 0.20s"),
    ),
    (
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_one.py::test_one - assert 1 == 2\n"
        "FAILED tests/test_two.py::test_two - assert False\n"
        "========================= 2 failed, 4 passed in 1.01s ==========================",
        ("FAILED tests/test_one.py::test_one", "FAILED tests/test_two.py::test_two", "2 failed, 4 passed"),
    ),
    (
        "old run\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_old.py::test_old - old\n"
        "============================== 1 failed in 0.1s ===============================\n"
        "new run\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_new.py::test_new - new\n"
        "======================== 1 failed, 7 passed in 0.2s =========================",
        ("FAILED tests/test_new.py::test_new - new", "1 failed, 7 passed in 0.2s"),
    ),
    (
        "=========================== short test summary info ============================\n"
        "SKIPPED [1] tests/test_platform.py:10: linux only\n"
        "======================== 5 passed, 1 skipped in 0.05s ========================",
        ("5 passed, 1 skipped in 0.05s",),
    ),
]

GIT_FIXTURES = [
    (
        "commit 0123456789abcdef\nAuthor: Ada Lovelace <ada@example.com>\n"
        "Date:   Tue Dec 1 10:00:00 2026 +0000\n\n    Add engine",
        ("commit 0123456789abcdef", "Author: Ada Lovelace", "Date:   Tue Dec 1"),
    ),
    (
        "commit fedcba9876543210\ntree 1111111111111111\nparent 2222222222222222\n"
        "author Grace Hopper <grace@example.com> 1796119200 +0000\n"
        "committer Grace Hopper <grace@example.com> 1796119200 +0000\n\n    Raw commit",
        ("commit fedcba9876543210", "tree 1111111111111111", "author Grace Hopper"),
    ),
    (
        "commit aaaabbbbccccdddd\ntree eeeeffff00001111\nAuthor: Linus Torvalds <linus@example.com>\n"
        "Date:   Mon Nov 30 09:00:00 2026 -0800\n\ndiff --git a/a b/a",
        ("commit aaaabbbbccccdddd", "tree eeeeffff00001111", "Author: Linus Torvalds", "Date:"),
    ),
    (
        "commit 1234567890abcdef\nMerge: 1111111 2222222\nAuthor: Dev <dev@example.com>\n"
        "Date:   Sun Nov 29 08:00:00 2026 +0300\n\n    Merge branch",
        ("commit 1234567890abcdef", "Author: Dev", "Date:"),
    ),
    (
        "commit deadbeefdeadbeef\ntree cafe0000cafe0000\nauthor Bot <bot@example.com> 1796000000 +0300\n\nmessage",
        ("commit deadbeefdeadbeef", "tree cafe0000cafe0000", "author Bot"),
    ),
]

SEARCH_FIXTURES = [
    (
        {"total_count": 3, "matches": [
            {"path": "agent/a.py", "line": 1, "content": "needle"},
            {"path": "tools/b.py", "line": 2, "content": "needle"},
        ]},
        ("3", "agent/a.py", "tools/b.py"),
    ),
    (
        {"total_count": 8, "files": ["one.py", "two.py", "three.py"]},
        ("8", "one.py", "two.py"),
    ),
    (
        {"total_count": 5, "counts": {"alpha.py": 3, "beta.py": 2}},
        ("5", "alpha.py", "beta.py"),
    ),
    (
        {"total_count": 6, "matches_format": "path-grouped", "matches_text": "src/a.py\n  1: x\n  2: x\nsrc/b.py\n  4: x"},
        ("6", "src/a.py", "src/b.py"),
    ),
    (
        {"total_count": 0, "warning": "No readable paths", "files": []},
        ("0",),
    ),
]

JSON_FIXTURES = [
    ({"status": "ok", "items": [1, 2, 3]}, ("status", "items", "3")),
    ({"users": [], "next": None}, ("users", "next", "0")),
    ({"data": ["a"], "errors": ["x", "y"]}, ("data", "1", "errors", "2")),
    ({"name": "demo", "meta": {"page": 1}}, ("name", "meta")),
    ({"a": 1, "b": True, "c": [1, 2]}, ("a", "b", "c", "2")),
]

UNKNOWN_FIXTURES = [
    "plain prose without a known structure",
    "[1, 2, 3]",
    "not json: {broken}",
    "0123456 initial commit",
    "2 passed in 0.10s",
]


@pytest.mark.parametrize(("content", "expected"), PYTEST_FIXTURES)
def test_summarize_pytest(content, expected):
    summary = summarize("terminal", content)

    assert summary is not None
    assert all(fragment in summary for fragment in expected)


@pytest.mark.parametrize(("content", "expected"), GIT_FIXTURES)
def test_summarize_git(content, expected):
    summary = summarize("terminal", content)

    assert summary is not None
    assert all(fragment in summary for fragment in expected)


@pytest.mark.parametrize(("payload", "expected"), SEARCH_FIXTURES)
def test_summarize_search_files(payload, expected):
    summary = summarize("search_files", json.dumps(payload))

    assert summary is not None
    assert all(fragment in summary for fragment in expected)


@pytest.mark.parametrize(("payload", "expected"), JSON_FIXTURES)
def test_summarize_json_object(payload, expected):
    summary = summarize("tool", json.dumps(payload))

    assert summary is not None
    assert all(fragment in summary for fragment in expected)


@pytest.mark.parametrize("content", UNKNOWN_FIXTURES)
def test_unknown_format_returns_none(content):
    assert summarize("terminal", content) is None


def test_summary_is_bounded_and_selected_lines_come_from_output():
    failed = "\n".join(
        f"FAILED tests/test_{index}.py::test_{index} - AssertionError: {index}"
        for index in range(30)
    )
    content = (
        "=========================== short test summary info ============================\n"
        f"{failed}\n"
        "======================== 30 failed, 2 passed in 10.00s ========================="
    )

    summary = summarize("terminal", content)

    assert summary is not None
    assert len(summary) <= 400
    assert all(line in content for line in summary.splitlines())


def test_none_summary_preserves_persisted_result_byte_for_byte(monkeypatch):
    from tools import tool_summary
    from tools.results import DEFAULT_BUDGET

    persisted = "<persisted-output>\nPreview (first 7 chars):\nraw text\n</persisted-output>"
    monkeypatch.setattr(tool_summary, "maybe_persist_tool_result", lambda **_kwargs: persisted)
    monkeypatch.setattr(tool_summary, "summarize", lambda *_args, **_kwargs: None)

    result = tool_summary.persist_with_summary(
        content="raw text", tool_name="terminal", tool_use_id="call-1", args={}, env=None,
        config=DEFAULT_BUDGET,
    )

    assert result == persisted
    assert result.encode() == persisted.encode()


def test_summary_is_prepended_without_replacing_preview(monkeypatch):
    from tools import tool_summary
    from tools.results import DEFAULT_BUDGET

    persisted = "<persisted-output>\nPreview (first 7 chars):\nraw text\n</persisted-output>"
    monkeypatch.setattr(tool_summary, "maybe_persist_tool_result", lambda **_kwargs: persisted)
    monkeypatch.setattr(tool_summary, "summarize", lambda *_args, **_kwargs: "1 failed")

    result = tool_summary.persist_with_summary(
        content="raw text", tool_name="terminal", tool_use_id="call-1", args={}, env=None,
        config=DEFAULT_BUDGET,
    )

    assert result.index("1 failed") < result.index("raw text")
    assert "Preview (first 7 chars):\n1 failed\n\nraw text" in result
