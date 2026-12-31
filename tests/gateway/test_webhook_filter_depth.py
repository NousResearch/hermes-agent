"""Webhook filter nesting remains bounded without changing ordinary combinator behavior."""

import logging

from gateway.platforms.webhook_filters import WebhookRouteProcessor


def test_filter_matches_preserves_nested_label_combinators():
    processor = WebhookRouteProcessor()
    payload = {"labels": ["bug", "triage"]}

    assert processor.filter_matches(
        {
            "all": [
                {"field": "labels", "contains": "bug"},
                {
                    "any": [
                        {"field": "labels", "contains": "triage"},
                        {"field": "labels", "contains": "feature"},
                    ]
                },
                {"not": {"field": "labels", "contains": "wontfix"}},
            ]
        },
        payload,
        "",
        {},
    )


def test_filter_matches_rejects_excessive_depth_and_remains_usable(caplog):
    processor = WebhookRouteProcessor()
    processor.MAX_FILTER_DEPTH = 2
    payload = {"labels": ["bug"]}
    spec = {"field": "labels", "contains": "bug"}

    at_limit = {"not": {"not": spec}}
    assert processor.filter_matches(at_limit, payload, "", {})

    too_deep = spec
    for _ in range(4):
        too_deep = {"not": too_deep}

    with caplog.at_level(logging.WARNING, logger="gateway.platforms.webhook_filters"):
        assert not processor.filter_matches(too_deep, payload, "", {})

    assert any("overly nested filter spec" in record.getMessage() for record in caplog.records)
    assert processor.filter_matches(spec, payload, "", {})
