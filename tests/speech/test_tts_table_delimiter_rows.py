"""Pipe-table delimiter rows never reach the voice."""

from speech.synthesis.text_normalize import prepare_spoken_text


def test_prepare_spoken_text_drops_table_delimiter_rows():
    table = "| Type | Example |\n|---|:---:|\n| Horizontal | T-Mobile and Sprint |"
    spoken = prepare_spoken_text(table)
    assert "-" not in spoken.replace("T-Mobile", "")
    assert "Horizontal" in spoken and "T-Mobile and Sprint" in spoken
    # outer pipes are optional; CRLF is fine; a line of dashes with no pipe is not a table row
    assert "---" not in prepare_spoken_text("Type | Example\r\n--- | ---\r\nA | B")
    assert prepare_spoken_text("Score: 3 - 2") == "Score: 3 - 2"


def test_drop_table_delimiter_rows_is_linear_on_a_long_line():
    import time

    from speech.synthesis.text_normalize import _drop_table_delimiter_rows

    start = time.perf_counter()
    _drop_table_delimiter_rows("-:|" * 20000 + "x")
    assert time.perf_counter() - start < 1.0
