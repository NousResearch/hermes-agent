"""Windows parsing contracts, with no subprocess or filesystem operations."""

import pytest

from tools.skill_lock import _destination, _tokens


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(
    ("word", "expected"),
    [
        (r'C:\Fixtures\sample.txt', r'C:\Fixtures\sample.txt'),
        (r'"C:\Test Files\sample.txt"', r'C:\Test Files\sample.txt'),
        (r'"\\server\share\sample.txt"', r'\\server\share\sample.txt'),
        (r'"say \"hello\""', 'say "hello"'),
        (r'sample\ file.txt', 'sample file.txt'),
    ],
)
def test_windows_shell_words_preserve_paths_and_quoting(word, expected):
    assert _tokens(f"printf {word}") == ["printf", expected]


@pytest.mark.parametrize(
    ("verb", "args"),
    [
        ("copy-item", ["-Destination", "output", "-Path", "input"]),
        ("xcopy", ["input", "output", "/Y"]),
        ("robocopy", ["input", "output", "example.txt", "/S"]),
    ],
)
def test_windows_copy_destination_is_not_a_flag_or_filter(verb, args):
    assert _destination(verb, args)[0] == "output"
