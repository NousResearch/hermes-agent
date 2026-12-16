"""``agent.turn.decide.request_bytes``: the pure byte-fit decisions behind the 413 recovery."""

import pytest

from agent.turn.decide.request_bytes import (
    HEADROOM, Fit, FitPlan, byte_budget, parse_byte_limit, plan_fit, settle_fit, water_fill,
)


@pytest.mark.parametrize("message,limit", [
    ("Please make sure your payload is below 26214400 bytes in size.", 26_214_400),
    ("request body too large, must be less than 20MB", 20_000_000),
    ("RequestSize(bytes): 34021227, Limit(bytes): 33554432.", 33_554_432),
    ("decoded body exceeds 50331648 bytes", 50_331_648),
    ("Request payload too large (413): 5MB exceeds the 4MB limit", 4_000_000),
    ("request of 13.86 MiB is over the 10 MiB cap", 10 * 2**20),
    ("Request Entity Too Large", None),
    ("chunk 0 bytes; Request Entity Too Large", None),
    ("", None),
])
def test_parse_byte_limit_reads_the_smallest_quoted_size(message, limit):
    assert parse_byte_limit(message) == limit


def test_budget_aims_under_the_quoted_limit_or_half_the_rejected_size():
    assert byte_budget(14_000_000, 10_000_000) == int(10_000_000 * HEADROOM)
    # No quoted limit, or one the measured request is already under: the rejection only proves "too big".
    assert byte_budget(14_000_000, None) == int(7_000_000 * HEADROOM)
    assert byte_budget(14_000_000, 20_000_000) == int(7_000_000 * HEADROOM)


def test_water_fill_lets_small_items_keep_their_size():
    assert water_fill([100, 500, 900], 900) == [100, 400, 400]
    assert water_fill([100, 500, 900], 5_000) == [100, 500, 900]
    assert water_fill([300, 300], 0) == [0, 0]
    assert sum(water_fill([7, 11, 13, 17], 30)) <= 30


def test_plan_caps_uploads_so_the_request_fits_the_budget():
    # The incident shape: six ~2.3 MB screenshots, little text, a 10 MB cap.
    sizes = [2_300_000] * 6
    plan = plan_fit(14_000_000, sizes, 10_000_000)
    other = 14_000_000 - sum(sizes)
    assert plan.budget == 9_000_000
    assert len(plan.caps) == 6 and all(cap < size for cap, size in zip(plan.caps, sizes))
    assert other + sum(plan.caps) <= plan.budget


def test_plan_is_empty_when_uploads_cannot_explain_the_excess():
    # Text and old images alone exceed the budget: shrinking uploads cannot fit it.
    assert plan_fit(14_000_000, [500_000], 10_000_000).caps == ()
    assert plan_fit(14_000_000, [], 10_000_000).caps == ()


@pytest.mark.parametrize("request_bytes,upload_bytes,changed,verdict", [
    (8_000_000, 3_000_000, True, Fit.SHRUNK),
    (9_500_000, 3_000_000, True, Fit.TEXT_BOUND),   # still over: compact text with the fitted images
    (8_000_000, 3_000_000, False, Fit.TEXT_BOUND),  # nothing re-encoded: nothing new to resend
    (9_500_000, 9_200_000, True, Fit.TURN_TOO_LARGE),
    (9_500_000, 9_200_000, False, Fit.TURN_TOO_LARGE),
])
def test_settle(request_bytes, upload_bytes, changed, verdict):
    plan = FitPlan(budget=9_000_000, caps=(1,), confirmed=True)
    assert settle_fit(plan, request_bytes=request_bytes, upload_bytes=upload_bytes, changed=changed) is verdict


def test_only_a_quoted_limit_confirms_the_budget():
    assert plan_fit(14_000_000, [2_300_000] * 6, 10_000_000).confirmed
    assert not plan_fit(14_000_000, [2_300_000] * 6, None).confirmed
    assert not plan_fit(14_000_000, [2_300_000] * 6, 20_000_000).confirmed  # a quote above the rejected size


@pytest.mark.parametrize("changed,verdict", [(True, Fit.SHRUNK), (False, Fit.TEXT_BOUND)])
def test_a_guessed_budget_never_ends_the_turn(changed, verdict):
    # Greptile #167701: a 12 MB request rejected by an unquoted 10 MB cap shrinks to 6 MB; the half-size
    # guess (5.4 MB) must not strip the uploads: resend the shrink and let the provider decide.
    plan = plan_fit(12_000_000, [11_000_000], None)
    assert plan.budget == 5_400_000 and not plan.confirmed
    assert settle_fit(plan, request_bytes=6_000_000, upload_bytes=5_900_000, changed=changed) is verdict
