"""Webhook route filters bound combinator nesting instead of exhausting Python's recursion limit."""

import logging

import pytest

from gateway.platforms.webhook_filters import WebhookRouteProcessor

_LOGGER = "gateway.platforms.webhook_filters"
_BOUND = 64


def _nested_not(depth: int, leaf: dict | None = None) -> dict:
    spec = {"field": "event", "equals": "push"} if leaf is None else leaf
    for _ in range(depth):
        spec = {"not": spec}
    return spec


def _matches(spec: dict) -> bool:
    return WebhookRouteProcessor().filter_matches(spec, {"event": "push"}, "push", {})


def _warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == _LOGGER and r.levelno == logging.WARNING]


def test_deep_nesting_returns_false_with_one_warning(caplog):
    """Regression for #179859: 600 nested ``not`` levels must not raise RecursionError."""
    leaf = {"field": "event", "equals": "push", "canary": "pathological-filter-spec"}
    spec = _nested_not(600, leaf)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _matches(spec) is False

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "depth" in message.lower()
    assert "pathological-filter-spec" not in message
    assert len(message) < 300


@pytest.mark.parametrize(("depth", "expected"), [(1, False), (2, True), (63, False), (64, True)])
def test_nesting_up_to_bound_still_evaluates(depth, expected, caplog):
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _matches(_nested_not(depth)) is expected
    assert _warnings(caplog) == []


def test_one_over_bound_inside_outer_not_is_rejected(caplog):
    """A rejected child must stay rejected even when enclosing ``not`` nodes would flip False to True."""
    spec = {"not": _nested_not(_BOUND)}

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _matches(spec) is False

    assert len(_warnings(caplog)) == 1


def test_too_deep_any_branch_rejects_instead_of_trying_later_match(caplog):
    spec = {"any": [_nested_not(_BOUND), {"field": "event", "equals": "push"}]}

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _matches(spec) is False

    assert len(_warnings(caplog)) == 1


def test_combinators_short_circuit_before_too_deep_branch(caplog):
    deep = _nested_not(_BOUND + 10)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _matches({"any": [{"field": "event", "equals": "push"}, deep]}) is True
        assert _matches({"all": [{"field": "event", "equals": "pull_request"}, deep]}) is False

    assert _warnings(caplog) == []


def test_ordinary_field_and_combinator_filters_unchanged():
    proc = WebhookRouteProcessor()
    payload = {"event": "push", "repo": {"name": "hermes", "stars": 42}}
    headers = {"X-Test": "yes"}

    def matches(spec: dict) -> bool:
        return proc.filter_matches(spec, payload, "push", headers)

    assert matches({"field": "event", "equals": "push"})
    assert matches({"field": "payload.repo.stars", "in": [41, 42]})
    assert matches({"field": "headers.X-Test", "equals": "yes"})
    assert not matches({"field": "event", "equals": "pull_request"})
    assert matches({"all": [
        {"field": "event", "equals": "push"},
        {"field": "payload.repo.name", "contains": "herm"},
    ]})
    assert not matches({"all": [
        {"field": "event", "equals": "push"},
        {"field": "event", "equals": "pull_request"},
    ]})
    assert matches({"any": [
        {"field": "event", "equals": "pull_request"},
        {"field": "event", "equals": "push"},
    ]})
    assert not matches({"any": [
        {"field": "event", "equals": "pull_request"},
        {"field": "event", "equals": "issue"},
    ]})
    assert matches({"not": {"field": "event", "equals": "pull_request"}})
    assert not matches({"not": {"field": "event", "equals": "push"}})
    assert matches({"not": {"any": [
        {"field": "event", "equals": "pull_request"},
        {"field": "payload.repo.stars", "equals": 0},
    ]}})
