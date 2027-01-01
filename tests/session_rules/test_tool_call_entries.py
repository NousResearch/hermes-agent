"""A ``tool_call`` sent as broken JSON text is refused with where it broke and the shape to send.

Regression for #155976: a model sent ``calls`` as a JSON string with one misplaced bracket and re-sent the
same text on every retry, because the error gave only a character offset and no expected shape.
"""
import json

import pytest

from session_rules.tool_call_entries import _CALLS_EXAMPLE, _json_error_excerpt, normalize_tool_call_entries

# The bracket after the arguments object closes the array instead of the entry.
MISPLACED_BRACKET = '[{"arguments": {"to": "alice", "message": "all fine"}], "name": "send_message"}]'


def test_misplaced_bracket_in_calls_string_names_the_spot_and_the_shape():
    entries, err = normalize_tool_call_entries({"calls": MISPLACED_BRACKET})

    assert entries == []
    assert err.startswith("tool_call 'calls' is not valid JSON (Expecting ',' delimiter at line 1 column 54: ")
    assert '"all fine"}<<HERE>>], "name"' in err
    assert "Send 'calls' as an array of {name, arguments} objects, not as a string" in err
    assert err.endswith(f"e.g. {_CALLS_EXAMPLE}")
    assert normalize_tool_call_entries(json.loads(_CALLS_EXAMPLE)) == (
        [{"name": "tool_name", "arguments": {"key": "value"}}], None)


def test_broken_arguments_string_names_the_spot_on_one_line():
    arguments = '{"note": "first\nsecond\tthird" "mode": "a"}'
    entries, err = normalize_tool_call_entries({"calls": [{"name": "x", "arguments": arguments}]})

    assert entries == []
    assert err.startswith("tool_call calls[0].arguments is not valid JSON (Expecting ',' delimiter at line 2 column 15: ")
    assert 'first\\nsecond\\tthird" <<HERE>>"mode": "a"}' in err
    assert "\n" not in err and "\t" not in err
    assert "Send 'arguments' as an object, not as a string" in err


@pytest.mark.parametrize("bad", [{}, {"calls": []}, {"calls": 42}])
def test_shape_errors_carry_the_example(bad):
    entries, err = normalize_tool_call_entries(bad)

    assert entries == []
    assert _CALLS_EXAMPLE in err


@pytest.mark.parametrize("offset", [-25, -5, 0, 3, 30, 63, 70])
def test_the_excerpt_never_repeats_a_long_token(offset):
    """Arguments carry user data: a key near the error keeps at most its first characters, whether
    the window edge or the error position cuts it."""
    secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0" * 3
    text = '{"token": "' + secret + '" "other": 1}'

    excerpt = _json_error_excerpt(text, text.index(secret) + offset)

    shown = excerpt.replace("<<HERE>>", "").replace("***", "\0")
    assert not any(secret[i:i + 5] in shown for i in range(len(secret) - 4)), excerpt
