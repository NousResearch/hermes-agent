"""Nested webhook filter combinators are depth-capped instead of raising RecursionError."""

import logging

import pytest

from gateway.platforms.webhook_filters import _MAX_FILTER_DEPTH, WebhookRouteProcessor

MATCHING_SPEC = {"field": "kind", "exists": True}
PAYLOAD = {"kind": "push"}


def _nested(combinator: str, depth: int, leaf=MATCHING_SPEC) -> dict:
    for _ in range(depth):
        leaf = {combinator: leaf} if combinator == "not" else {combinator: [leaf]}
    return leaf


def _warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "nested deeper than" in r.getMessage()]


@pytest.mark.parametrize("combinator", ["all", "any"])
def test_shallow_combinator_nesting_still_evaluates(combinator):
    processor = WebhookRouteProcessor()

    assert processor.filter_matches(_nested(combinator, 10), PAYLOAD, "push", {}) is True
    assert processor.filter_matches(_nested(combinator, 10, {"field": "kind", "equals": "other"}), PAYLOAD, "push", {}) is False


@pytest.mark.parametrize("depth, expected", [(10, True), (11, False), (12, True)])
def test_shallow_not_nesting_still_negates(depth, expected):
    assert WebhookRouteProcessor().filter_matches(_nested("not", depth), PAYLOAD, "push", {}) is expected


@pytest.mark.parametrize("combinator", ["all", "any"])
def test_nesting_at_cap_is_accepted(combinator):
    assert WebhookRouteProcessor().filter_matches(_nested(combinator, _MAX_FILTER_DEPTH), PAYLOAD, "push", {}) is True


@pytest.mark.parametrize("combinator", ["all", "any", "not"])
@pytest.mark.parametrize("depth", [_MAX_FILTER_DEPTH + 1, 600])
def test_depth_beyond_cap_is_rejected_with_one_warning(combinator, depth, caplog):
    with caplog.at_level(logging.WARNING, logger="gateway.platforms.webhook_filters"):
        matched = WebhookRouteProcessor().filter_matches(_nested(combinator, depth), PAYLOAD, "push", {})

    assert matched is False
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("depth", [_MAX_FILTER_DEPTH + 1, 600, 601])
def test_outer_not_cannot_flip_a_depth_rejection_true(depth, caplog):
    """An even number of ``not`` wrappers must not turn the rejection into ``True``."""
    spec = {"not": _nested("not", depth)}

    with caplog.at_level(logging.WARNING, logger="gateway.platforms.webhook_filters"):
        matched = WebhookRouteProcessor().filter_matches(spec, PAYLOAD, "push", {})

    assert matched is False
    assert len(_warnings(caplog)) == 1


def test_route_filters_list_rejects_deep_spec(caplog):
    route_config = {"filters": [MATCHING_SPEC, _nested("any", 600)]}

    with caplog.at_level(logging.WARNING, logger="gateway.platforms.webhook_filters"):
        matched = WebhookRouteProcessor().route_filters_match(route_config, PAYLOAD, "push", {})

    assert matched is False
    assert len(_warnings(caplog)) == 1
