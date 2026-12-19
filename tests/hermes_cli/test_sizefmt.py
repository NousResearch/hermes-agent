"""Tests for the shared byte formatter (hermes_cli.sizefmt).

Consolidates six near-identical formatters (backup, checkpoints, doctor,
update_cmd, context_references, curator_backup). The contract below locks
the shared behavior, including the one deliberate change vs the old
copies: a real TB tier (doctor/context_references/curator_backup
previously rendered 1 TiB as '1024.0 GB').
"""

import pytest

from hermes_cli.sizefmt import format_bytes

@pytest.mark.parametrize(
    "n,expected",
    [
        (0, "0 B"),
        (1, "1 B"),
        (512, "512 B"),
        (1023, "1023 B"),
        (1024, "1.0 KB"),
        (1536, "1.5 KB"),
        (1024**2, "1.0 MB"),
        (1234567, "1.2 MB"),
        (1024**3, "1.0 GB"),
        (1024**4, "1.0 TB"),
        (2 * 1024**4, "2.0 TB"),
    ],
)
def test_format_bytes_tiers(n, expected):
    assert format_bytes(n) == expected

def test_format_bytes_tb_tier_not_gb_overflow():
    """The old doctor/context_references/curator_backup copies topped out at
    GB and rendered 1 TiB as '1024.0 GB' — the shared helper must not."""
    assert "TB" in format_bytes(1024**4)
    assert "1024" not in format_bytes(1024**4)

def test_format_bytes_never_raises():
    """Doctor's stats dict tolerates None in every field; the formatter must
    render (not raise) for None/garbage."""
    assert format_bytes(None) == "?"
    assert format_bytes("garbage") == "?"
    assert format_bytes("2048") == "2.0 KB"  # numeric strings accepted


@pytest.mark.parametrize(
    "n,expected",
    [
        (1048524, "1023.9 KB"),  # still rounds down inside the KB tier
        (1048525, "1.0 MB"),  # 1023.95 KB would print "1024.0 KB"
        (1048575, "1.0 MB"),
        (1024**3 - 1, "1.0 GB"),
        (1024**4 - 1, "1.0 TB"),
    ],
)
def test_format_bytes_rounds_up_into_the_next_tier(n, expected):
    """A value that rounds to 1024.0 of one unit is 1.0 of the next, never '1024.0 KB'."""
    assert format_bytes(n) == expected
    assert "1024.0" not in format_bytes(n)
