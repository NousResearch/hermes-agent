"""Tests for the declared-target-file dispatch lock.

Behaviour contracts, not snapshots: each test states a relationship that must
hold for cards sharing (or not sharing) a declared file.
"""

from __future__ import annotations

import sqlite3

import pytest

from hermes_cli.kanban_db_targets import (
    find_conflict,
    lock_reason,
    normalize_target,
    parse_target_files,
    running_targets,
)


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------

def test_singular_and_plural_spellings_all_declare():
    """Every spelling a human might type by hand must be understood."""
    for line in (
        "Target-file: a.py",
        "Target-files: a.py",
        "target_file: a.py",
        "target_files: a.py",
        "TARGET-FILES: a.py",
        "  Target-file :   a.py  ",
    ):
        assert parse_target_files(f"intro\n{line}\nrest") == frozenset({"a.py"}), line


def test_one_line_lists_several_paths():
    body = "Target-files: src/A.cs, src/B.cs ,  src/C.cs"
    assert parse_target_files(body) == frozenset({"src/A.cs", "src/B.cs", "src/C.cs"})


def test_repeated_declaration_lines_accumulate():
    body = "Target-file: a.py\n\nTarget-file: b.py"
    assert parse_target_files(body) == frozenset({"a.py", "b.py"})


def test_prose_mentioning_a_file_is_not_a_declaration():
    """The lock must never be inferred — a mention is not a claim."""
    body = "We should probably look at src/Pdf.cs and maybe rewrite it."
    assert parse_target_files(body) == frozenset()


def test_body_without_declaration_declares_nothing():
    for body in (None, "", "no files here"):
        assert parse_target_files(body) == frozenset()


def test_single_path_without_a_comma_is_not_split():
    assert parse_target_files("Target-file: a.py") == frozenset({"a.py"})


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("src/A.cs", "src/A.cs"),
        ("./src/A.cs", "src/A.cs"),
        ("src//A.cs", "src/A.cs"),
        ("src\\Core\\A.cs", "src/Core/A.cs"),
        ("`src/A.cs`", "src/A.cs"),
        ('"src/A.cs"', "src/A.cs"),
        ("  src/A.cs  ", "src/A.cs"),
    ],
)
def test_normalisation_removes_only_meaningless_differences(raw, expected):
    assert normalize_target(raw) == expected


def test_bare_filename_does_not_become_a_wildcard():
    """`Pdf.cs` and `src/Core/Pdf.cs` are different targets on purpose.

    Suffix matching would let one card silently claim every path ending in the
    same name; that over-locks, and an over-locked card never dispatches.
    """
    assert normalize_target("Pdf.cs") != normalize_target("src/Core/Pdf.cs")


@pytest.mark.parametrize("raw", ["", "   ", ".", "..", "/"])
def test_unusable_paths_are_refused_rather_than_guessed(raw):
    assert normalize_target(raw) is None


def test_absurdly_long_path_is_refused():
    assert normalize_target("a" * 500) is None


# --------------------------------------------------------------------------
# conflicts
# --------------------------------------------------------------------------

def test_two_cards_on_the_same_file_conflict():
    held = {"t_running": frozenset({"src/A.cs"})}
    assert find_conflict("t_waiting", {"src/A.cs"}, held) == ("t_running", "src/A.cs")


def test_cards_on_different_files_do_not_conflict():
    held = {"t_running": frozenset({"src/A.cs"})}
    assert find_conflict("t_waiting", {"src/B.cs"}, held) is None


def test_card_with_no_declaration_is_never_held():
    held = {"t_running": frozenset({"src/A.cs"})}
    assert find_conflict("t_waiting", set(), held) is None


def test_a_card_cannot_deadlock_against_itself():
    held = {"t_same": frozenset({"src/A.cs"})}
    assert find_conflict("t_same", {"src/A.cs"}, held) is None


def test_one_shared_file_is_enough_when_several_are_declared():
    held = {"t_running": frozenset({"src/A.cs", "src/B.cs"})}
    conflict = find_conflict("t_waiting", {"src/Z.cs", "src/B.cs"}, held)
    assert conflict == ("t_running", "src/B.cs")


def test_conflict_choice_is_deterministic_across_ticks():
    """A held card must report the same blocker twice, or the reason looks random."""
    held = {
        "t_zzz": frozenset({"src/A.cs"}),
        "t_aaa": frozenset({"src/A.cs"}),
    }
    first = find_conflict("t_waiting", {"src/A.cs"}, held)
    second = find_conflict("t_waiting", {"src/A.cs"}, held)
    assert first == second == ("t_aaa", "src/A.cs")


# --------------------------------------------------------------------------
# the running set, read from the live table shape
# --------------------------------------------------------------------------

def _board(rows):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE tasks (id TEXT, status TEXT, body TEXT)")
    conn.executemany(
        "INSERT INTO tasks (id, status, body) VALUES (?, ?, ?)", rows
    )
    conn.commit()
    return conn


def test_only_running_cards_hold_a_lock():
    conn = _board([
        ("t_run", "running", "Target-file: src/A.cs"),
        ("t_ready", "ready", "Target-file: src/B.cs"),
        ("t_review", "review", "Target-file: src/C.cs"),
        ("t_done", "done", "Target-file: src/D.cs"),
    ])
    held = running_targets(conn)
    assert set(held) == {"t_run"}
    assert held["t_run"] == frozenset({"src/A.cs"})


def test_running_card_without_declaration_holds_nothing():
    conn = _board([("t_run", "running", "just prose, no declaration")])
    assert running_targets(conn) == {}


def test_reason_names_the_file_and_the_blocker():
    message = lock_reason("t_abc", "src/A.cs")
    assert "src/A.cs" in message and "t_abc" in message
