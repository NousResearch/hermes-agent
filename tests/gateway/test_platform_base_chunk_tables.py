"""truncate_message keeps pipe tables readable when a table is larger than one chunk."""

import re

from gateway.platforms.base import BasePlatformAdapter

HEADER = "| name | value |\n|:---|---:|"
ROWS = [f"| row{i} | {'y' * 40} |" for i in range(120)]


def _body(chunk: str) -> str:
    return re.sub(r" \(\d+/\d+\)$", "", chunk)


def test_oversized_table_repeats_header_in_every_chunk_and_keeps_rows_once():
    chunks = BasePlatformAdapter.truncate_message("Results:\n\n" + HEADER + "\n" + "\n".join(ROWS), 2000)

    assert len(chunks) > 2
    assert all(len(c) <= 2000 for c in chunks)
    for chunk in chunks:
        lines = _body(chunk).split("\n")
        first_row = next(i for i, line in enumerate(lines) if line.startswith("| row"))
        assert lines[first_row - 2:first_row] == HEADER.split("\n"), chunk[:120]
    rows = [line for c in chunks for line in _body(c).split("\n") if line.startswith("| row")]
    assert rows == ROWS

    # Pipes inside a code fence are code, not a table: nothing is injected.
    fenced = "```text\n" + HEADER + "\n" + "\n".join(ROWS) + "\n```"
    chunks = BasePlatformAdapter.truncate_message(fenced, 2000)
    assert sum(c.count("| name | value |") for c in chunks) == 1


def test_split_never_strands_a_header_without_its_rows():
    rows = "\n".join(f"| r{i} | {'v' * 30} |" for i in range(80))
    for pad in range(0, 400, 3):
        content = "intro" + " word" * pad + "\n" + HEADER + "\n" + rows + "\nend"
        for max_length in (300, 500, 900):
            for chunk in BasePlatformAdapter.truncate_message(content, max_length):
                last = _body(chunk).rstrip().split("\n")[-1]
                assert last not in HEADER.split("\n"), (pad, max_length, chunk[-80:])


def test_long_row_and_pipeless_table_split_between_rows_with_header():
    """A row that fits a fresh chunk is never cut inside a cell, even when the last newline sits
    before half the budget; tables without outer pipes repeat their header like piped ones."""
    # A split inside the header needs to look ahead to its separator.
    wide_header = "| " + "label " * 18 + "| score |\n|---|---|"
    table = wide_header + "\n| A | 5 |"
    chunks = BasePlatformAdapter.truncate_message("Summary of quarterly sales per group\n" + table + "\n" + "end " * 40, 160)
    assert any(table in c for c in chunks)

    short = "\n".join(f"| s{i} | v |" for i in range(30))
    long_row = "| long | " + " ".join(["cell"] * 320) + " |"
    content = "Intro\n\n" + HEADER + "\n" + short + "\n" + long_row + "\n| tail | end |"
    chunks = BasePlatformAdapter.truncate_message(content, 2000)
    assert any(long_row in _body(c).split("\n") for c in chunks), [c[-60:] for c in chunks]

    # Same row after a table already split once: the next chunk's header comes from the carried
    # prefix, never from the text being split, and the row still moves whole.
    many_short = "\n".join(f"| s{i} | v |" for i in range(200))
    content = "Intro\n\n" + HEADER + "\n" + many_short + "\n" + long_row + "\n| tail | end |"
    chunks = BasePlatformAdapter.truncate_message(content, 2000)
    assert len(chunks) > 2
    assert any(long_row in _body(c).split("\n") for c in chunks), [c[-60:] for c in chunks]
    for chunk in chunks[1:]:
        assert _body(chunk).split("\n")[2].startswith("| "), chunk[:80]  # a row, not a cut fragment

    pipeless_header = "name | value\n--- | ---"
    rows = [f"row{i} | {'y' * 40}" for i in range(120)]
    chunks = BasePlatformAdapter.truncate_message("Results:\n\n" + pipeless_header + "\n" + "\n".join(rows), 2000)
    assert len(chunks) > 2 and all(len(c) <= 2000 for c in chunks)
    for chunk in chunks:
        lines = _body(chunk).split("\n")
        first_row = next(i for i, line in enumerate(lines) if line.startswith("row"))
        assert lines[first_row - 2:first_row] == pipeless_header.split("\n"), chunk[:120]
    assert [line for c in chunks for line in _body(c).split("\n") if line.startswith("row")] == rows



def test_cut_data_row_does_not_promote_a_separator_to_header():
    rows = [f"| r{i} | v |" for i in range(400)]
    dash = "| --- | --- |"
    text = "\n".join([HEADER, *rows[:175], "| long | " + "X" * 2600 + " |", dash, *rows[175:]])
    chunks = BasePlatformAdapter.truncate_message(text, 2000)
    assert sum(c.count(dash) for c in chunks) == 1
    assert all(c.startswith(HEADER) for c in chunks if "| r" in c)

    # Even without a cut row, a dash-only data row must never replace the real header.
    chunks = BasePlatformAdapter.truncate_message("\n".join([HEADER, rows[0], dash, *rows[1:]]), 300)
    assert all(c.startswith(HEADER) for c in chunks)
    assert sum(c.count(dash) for c in chunks) == 1


def test_blank_line_ends_header_carry_after_a_split_row():
    new = "| new | x |\n|---|---|"
    rows = "\n".join(f"| n{i} | z |" for i in range(20))
    for following in (new, "prose | not a table"):
        text = HEADER + "\n| long | " + "X" * 3895 + " |\n\n" + following + "\n" + rows
        chunks = BasePlatformAdapter.truncate_message(text, 2000)
        assert chunks[-1].startswith(following)
        assert sum(c.count("X") for c in chunks) == 3895


def test_cut_header_line_tail_is_never_repeated_as_a_header():
    """A header line too long for one chunk is cut mid-line; its tail fragment sits above the
    separator but is not a header, so it is sent once. A later complete table still repeats."""
    huge = "\n".join(["| key | " + "X" * 1990 + " |", "| --- | --- |"] + [f"| r{i} | v |" for i in range(800)])
    chunks = BasePlatformAdapter.truncate_message(huge + "\n\nNext:\n\n" + HEADER + "\n" + "\n".join(ROWS), 2000)

    assert all(len(c) <= 2000 for c in chunks)
    assert sum(c.count("X") for c in chunks) == 1990, [c.count("X") for c in chunks]
    rows = [line for c in chunks for line in _body(c).split("\n") if re.match(r"\| r\d+ \|", line)]
    assert rows == [f"| r{i} | v |" for i in range(800)]
    later = [c for c in chunks if "| row" in c and "Next:" not in c]
    assert len(later) > 1
    for chunk in later:
        lines = _body(chunk).split("\n")
        first_row = next(i for i, line in enumerate(lines) if line.startswith("| row"))
        assert lines[first_row - 2:first_row] == HEADER.split("\n"), chunk[:120]
