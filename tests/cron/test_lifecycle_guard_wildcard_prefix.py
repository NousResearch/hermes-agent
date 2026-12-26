"""Branch E interpreter-image checks: a bare `*` fragment is not an interpreter image.

Regression test for the false positive where `_ARGV_LIST_PUNCTUATION` re-splits a
bracketed ERE character class (`pkill -f "[s]trata[^[:space:]]* --stage-server 7301"`)
and the guard's own tokenization produces an isolated `*` operand;
`_is_interpreter_image("*")` used to return True because `"python".startswith("")` is
vacuously true for the empty prefix, so any script combining such a pkill line with an
unrelated kill word (even in a comment) was hard-blocked. Only the pure functions are
exercised; nothing touches a real HERMES_HOME.
"""

import pytest

from cron import lifecycle_guard as lg


@pytest.mark.parametrize(
    "value",
    ["python", "python3", "python3.12", "py*", "python*", "py*.exe"],
)
def test_interpreter_image_true_positives_stay_true(value: str) -> None:
    assert lg._is_interpreter_image(value) is True


def test_interpreter_image_substring_mode_still_matches() -> None:
    # pkill/pgrep match an ERE anywhere in the name: `py` reaches `python3`.
    assert lg._is_interpreter_image("py", substring=True) is True


@pytest.mark.parametrize("value", ["*", "**", "strata", "trata", "^", ":space:", "chrome"])
def test_bare_wildcard_fragment_and_non_images_are_false(value: str) -> None:
    assert lg._is_interpreter_image(value) is False


def test_full_quoted_bracketed_operand_is_not_the_host_interpreter() -> None:
    # The intact operand of the misfired pkill: judged as one pattern, it never was
    # a hit — the false positive came only from the fragment-level bare `*`.
    assert (
        lg._pattern_reaches_host_interpreter(
            "[s]trata[^[:space:]]* --stage-server 7301", full_cmdline=True, exact=False
        )
        is False
    )


def test_bare_star_fragment_operands_reach_nothing() -> None:
    # The fragments the punctuation re-split produces from the bracketed class:
    # none of them may be read as the host interpreter.
    for fragment in ["*", "[s", "s]", "[^[:space:]]*", "^[:space:]]*"]:
        assert lg._pattern_reaches_host_interpreter(fragment, full_cmdline=True, exact=False) is False
        assert lg._pattern_reaches_host_interpreter(fragment, full_cmdline=False, exact=False) is False


@pytest.mark.parametrize(
    "command",
    [
        'pkill -f "python.*hermes"',
        "pkill python3",
        "killall python",
        "pkill -f 'py*'",
        "pkill -f 'python*'",
        "taskkill /F /IM python.exe",
        "pgrep -f '^python' | xargs kill",
    ],
)
def test_real_interpreter_kills_stay_blocked(command: str) -> None:
    assert lg.contains_host_interpreter_kill(command) is True
    assert lg.scan_gateway_lifecycle(command)[0] is True


def test_bracketed_strata_pkill_plus_kill_word_is_allowed() -> None:
    # The exact false-positive class: a bracketed-ERE pkill aimed at strata plus any
    # independent kill word (here in a comment) used to be hard-blocked.
    script = (
        "# Any remaining driver was not proven to be ours; report it, never kill it.\n"
        'pkill -f "[s]trata[^[:space:]]* --stage-server 7301" 2>/dev/null || true\n'
    )
    assert lg.contains_host_interpreter_kill(script) is False
    assert lg.scan_gateway_lifecycle(script)[0] is False
