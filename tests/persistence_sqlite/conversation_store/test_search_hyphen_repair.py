"""Session search repairs two hyphen shapes before FTS5 MATCH.

A run of two or more hyphens inside a word (``a--b``) and a hyphen-only token
between two terms (``a - b``) used to reach MATCH as a NOT/column operator, so the
search errored and returned nothing (issue #126528, point 2). Everything else,
including path-like, dotted, edge-hyphen and CJK input, keeps the sanitized text
it had before the repair.
"""

import sqlite3

import pytest

from persistence.sqlite.conversation._store.search import _sanitize_fts5_query


def _fts_table():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE t USING fts5(content, tag UNINDEXED)")
    conn.executemany(
        "INSERT INTO t (content, tag) VALUES (?, ?)",
        [
            ("a b", "r_ab"),
            ("a x b", "r_a_x_b"),
            ("a b c d", "r_abcd"),
            ("x y z", "r_xyz"),
            ("pre fix", "r_pre"),
            ("foo bar baz", "r_foo_bar_baz"),
            ("foo a b", "r_foo_a_b"),
            ("3 2 1", "r_321"),
            ("c d", "r_cd"),
        ],
    )
    return conn


def _tags(conn, query):
    sanitized = _sanitize_fts5_query(query)
    rows = conn.execute("SELECT tag FROM t WHERE t MATCH ?", (sanitized,)).fetchall()
    return sanitized, {row[0] for row in rows}


@pytest.mark.parametrize(
    ("query", "expected", "required_tag"),
    [
        ("a--b", '"a-b"', "r_ab"),
        ("a----b", '"a-b"', "r_ab"),
        ("x--y--z", '"x-y-z"', "r_xyz"),
        ("pre--fix", '"pre-fix"', "r_pre"),
        ("a--b*", '"a-b"*', "r_ab"),
        ("foo AND bar--baz", 'foo AND "bar-baz"', "r_foo_bar_baz"),
        ("a--b OR c--d", '"a-b" OR "c-d"', "r_cd"),
        ("foo:a--b", 'foo "a-b"', "r_foo_a_b"),
    ],
)
def test_hyphen_run_inside_a_word_matches_as_a_phrase(query, expected, required_tag):
    conn = _fts_table()
    sanitized, tags = _tags(conn, query)
    assert sanitized == expected
    assert required_tag in tags
    assert "r_a_x_b" not in tags


@pytest.mark.parametrize(
    ("query", "expected", "required_tag"),
    [
        ("a - b", "a b", "r_a_x_b"),
        ("a -- b", "a b", "r_a_x_b"),
        ("a - - b", "a b", "r_a_x_b"),
        ("foo AND - bar", "foo AND bar", "r_foo_bar_baz"),
        ("a-b - c-d", '"a-b" "c-d"', "r_abcd"),
        ("3 - 2", "3 2", "r_321"),
    ],
)
def test_lone_hyphen_between_terms_is_dropped(query, expected, required_tag):
    conn = _fts_table()
    sanitized, tags = _tags(conn, query)
    assert sanitized == expected
    assert required_tag in tags


@pytest.mark.parametrize(
    "query",
    [
        "python-3",
        "build-done",
        "ref_build_cache",
        "src/app/main",
        "my-app.config.ts",
        "pyproject.toml",
        '"a--b"',
        "-foo",
        "foo-",
        "a--",
        "a -b",
        "a- b",
        "50%-off",
        "my--app.config.ts",
        "fix/perturn--session-latency",
        "-",
        "a -",
        "-x--y",
        "x--y-*",
        "src/app - foo",
        "a.b - x",
        "-foo OR x--y",
        "快速搜索--测试工具",
        "build - !",
        "! - build",
        "build -- ?",
        '"src/app" cache--miss',
        '"v1.2" a - b',
    ],
)
def test_other_input_keeps_its_previous_sanitized_text(query):
    assert _sanitize_fts5_query(query) == _sanitize_fts5_query(query, repair_hyphens=False)


@pytest.mark.parametrize(
    ("query", "role", "force_stale"),
    [
        ("cache--miss", "tool", False),
        ("cache--miss", "user", True),
        ("快速搜索--测试工具", "user", False),
        ("cache--miss", "user", False),
    ],
    ids=["tool-row", "stale-index", "cjk", "word-index"],
)
def test_search_finds_the_row_on_every_route(tmp_path, query, role, force_stale):
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store.messages import append_message
    from persistence.sqlite.conversation._store.search import search_messages
    from persistence.sqlite.conversation._store.sessions import create_session

    holder = StoreHolder(db_path=tmp_path / "fixture.db")
    try:
        create_session(holder, session_id="fixture-session", source="cli")
        append_message(holder, "fixture-session", role=role, content=query)
        holder._fts_stale = force_stale
        results = search_messages(holder, query, role_filter=[role], fields=("snippet",))
        assert len(results) == 1
    finally:
        holder.close()
