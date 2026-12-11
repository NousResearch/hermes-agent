"""Short registered vault values mask only as standalone tokens; long secrets mask anywhere."""
from __future__ import annotations

import pytest

from agent.redact import (
    clear_vault_redaction_values,
    redact_registered_vault_values as redact,
    register_vault_redaction_value as register,
)

MASK = "«redacted-vault-secret»"
PERMALINK = "https://x.slack.com/archives/D1/p1796773920123456"


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_vault_redaction_values()
    yield
    clear_vault_redaction_values()


def test_six_digit_code_does_not_mask_digits_inside_a_slack_permalink():
    register("773920")
    assert redact(PERMALINK) == PERMALINK


def test_three_digit_cvc_does_not_mask_digits_inside_a_long_number():
    register("677")
    link = "https://x.slack.com/archives/D084G512L1K/p1796773956844859"
    assert redact(link) == link
    assert redact("ts 1796773956.844859") == "ts 1796773956.844859"


@pytest.mark.parametrize("value", ["773920", "677", "April", "x3"])
def test_short_value_still_masks_as_a_standalone_token(value):
    register(value)
    assert redact(f"code {value} entered") == f"code {MASK} entered"
    assert redact(f"({value})") == f"({MASK})"
    assert redact(f"code={value}.") == f"code={MASK}."
    assert redact(f"code_{value}") == f"code_{MASK}"


def test_short_label_does_not_mask_inside_a_longer_word():
    register("April")
    assert redact("Aprilfool and unApril") == "Aprilfool and unApril"


def test_short_value_with_non_alphanumeric_edges_keeps_its_boundary():
    register("+1-2")
    assert redact("x+1-2 y") == f"x{MASK} y"
    assert redact("x+1-2y") == "x+1-2y"


def test_short_digit_run_is_standalone_only():
    register("12345678")
    assert redact("id 12345678 ok") == f"id {MASK} ok"
    assert redact("id 912345678 ok") == "id 912345678 ok"


@pytest.mark.parametrize("value", ["hunter2!xy", "correct-horse-battery", "1234567890123"])
def test_value_at_the_floor_or_longer_masks_anywhere(value):
    register(value)
    assert redact(f"pre{value}post") == f"pre{MASK}post"


def test_registered_pan_masks_anywhere():
    register("4111111111111111")
    assert redact("card=4111111111111111.") == f"card={MASK}."
    assert redact("a4111111111111111b") == f"a{MASK}b"


def test_long_value_masks_before_a_short_one_it_contains():
    register("77")
    register("abc77defg")
    assert redact("abc77defg and 77") == f"{MASK} and {MASK}"


def test_exact_value_scrub_at_output_cut_sites_keeps_the_same_boundary():
    from agent.redaction.exact_stream import ExactValueStreamScrubber, redact_exact_values

    register("773920")
    assert redact_exact_values(PERMALINK) == PERMALINK
    assert redact_exact_values("code 773920 done") == f"code {MASK} done"
    scrubber = ExactValueStreamScrubber()
    out = scrubber.feed(f"{PERMALINK} code 773920 ok") + scrubber.flush()
    assert out == f"{PERMALINK} code {MASK} ok"
