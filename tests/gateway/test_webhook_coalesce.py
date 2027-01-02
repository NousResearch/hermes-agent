"""``coalesce.key`` is one template or an ordered list; the first fully-resolved template wins.

GitHub posts every subscribed event to one URL, and the issue number is not at the same
path on each family (``number``, ``pull_request.number``, ``issue.number``). A single
template therefore cannot name the group for all of them.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from gateway.platforms.webhook_coalesce import WebhookCoalescer, validate_coalesce_config

_KEY_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")

# The list the github-control-surface route needs. Order is the contract: a later
# template must not override an earlier one that already resolved.
GITHUB_KEY = [
    "{repository.full_name}#{event_type}#{number}",
    "{repository.full_name}#{event_type}#{pull_request.number}",
    "{repository.full_name}#{event_type}#{issue.number}",
]


def _render(template: str, payload: dict, event_type: str, route_name: str) -> str:
    """Placeholder contract shared with ``WebhookAdapter._render_prompt``.

    A missing field stays as the literal ``{field}``. ``event_type`` comes from the
    delivery, not the payload. ``route_name`` is unused; the adapter passes it.
    """

    def resolve(match: re.Match) -> str:
        key = match.group(1)
        if key == "event_type":
            return event_type
        value = payload
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return "{" + key + "}"
            value = value[part]
        return str(value)

    return _KEY_RE.sub(resolve, template)


def _coalescer(**kwargs) -> WebhookCoalescer:
    return WebhookCoalescer(dispatch=kwargs.get("dispatch", lambda *a, **k: None), render=_render)


def test_string_key_resolves_top_level_number():
    key = _coalescer().group_key(
        "route",
        "{repository.full_name}#{event_type}#{number}",
        {"number": 194, "repository": {"full_name": "bobjana/teeup-tribe"}},
        "pull_request",
    )
    assert key == "route|bobjana/teeup-tribe#pull_request#194"


def test_string_key_stays_unresolved_when_number_is_nested():
    assert _coalescer().group_key(
        "route",
        "{repository.full_name}#{event_type}#{number}",
        {"issue": {"number": 194}, "repository": {"full_name": "bobjana/teeup-tribe"}},
        "issue_comment",
    ) is None


def test_bare_field_is_still_wrapped():
    assert _coalescer().group_key("route", "number", {"number": 7}, "pull_request") == "route|7"


def test_list_keeps_the_first_template_that_resolves():
    # ``number`` and ``issue.number`` disagree on purpose: a later hit must not win.
    key = _coalescer().group_key(
        "route",
        GITHUB_KEY,
        {"number": 1, "issue": {"number": 2}, "repository": {"full_name": "o/r"}},
        "pull_request",
    )
    assert key == "route|o/r#pull_request#1"


def test_list_falls_through_to_issue_number():
    key = _coalescer().group_key(
        "route",
        GITHUB_KEY,
        {"issue": {"number": 194}, "repository": {"full_name": "o/r"}},
        "issue_comment",
    )
    assert key == "route|o/r#issue_comment#194"


def test_list_falls_through_to_pull_request_number():
    key = _coalescer().group_key(
        "route",
        GITHUB_KEY,
        {"pull_request": {"number": 259}, "repository": {"full_name": "o/r"}},
        "pull_request_review",
    )
    assert key == "route|o/r#pull_request_review#259"


def test_list_review_comment_uses_pull_request_number():
    key = _coalescer().group_key(
        "route",
        GITHUB_KEY,
        {"pull_request": {"number": 12}, "comment": {"id": 9}, "repository": {"full_name": "o/r"}},
        "pull_request_review_comment",
    )
    assert key == "route|o/r#pull_request_review_comment#12"


def test_list_issues_event_uses_issue_number():
    key = _coalescer().group_key(
        "route",
        GITHUB_KEY,
        {"issue": {"number": 224}, "repository": {"full_name": "o/r"}},
        "issues",
    )
    assert key == "route|o/r#issues#224"


def test_list_unresolved_on_every_template_returns_none():
    assert _coalescer().group_key(
        "route", GITHUB_KEY, {"repository": {"full_name": "o/r"}}, "issues",
    ) is None


def test_list_does_not_merge_different_issues():
    coalescer = _coalescer()
    payload = {"repository": {"full_name": "o/r"}}
    first = coalescer.group_key("route", GITHUB_KEY, {"issue": {"number": 1}, **payload}, "issue_comment")
    second = coalescer.group_key("route", GITHUB_KEY, {"issue": {"number": 2}, **payload}, "issue_comment")
    assert first != second


def test_validate_accepts_a_string_or_a_template_list():
    validate_coalesce_config("route", {"coalesce": {"key": "{number}"}})
    validate_coalesce_config("route", {"coalesce": {"key": list(GITHUB_KEY)}})


@pytest.mark.parametrize("key", [[], [""], ["  "], [1], ["{number}", None], ["{number}", "  "]])
def test_validate_rejects_an_unusable_list(key):
    with pytest.raises(ValueError):
        validate_coalesce_config("route", {"coalesce": {"key": key}})


def test_validate_still_rejects_a_missing_key_and_deliver_only():
    with pytest.raises(ValueError):
        validate_coalesce_config("route", {"coalesce": {}})
    with pytest.raises(ValueError):
        validate_coalesce_config("route", {"coalesce": {"key": "{number}"}, "deliver_only": True})


def test_two_issue_comments_share_one_group_and_flush_dispatches_the_latest():
    dispatched = []

    def dispatch(payload, prompt, delivery_id, now, **kwargs):
        dispatched.append(delivery_id)

    async def body():
        coalescer = _coalescer(dispatch=dispatch)
        coalesce = {"key": GITHUB_KEY}
        base = {"issue": {"number": 194}, "repository": {"full_name": "o/r"}}
        assert coalescer.enqueue(
            route_name="route", coalesce=coalesce, payload=base, event_type="issue_comment",
            prompt="first", delivery_id="d1", now=0.0,
        )
        assert coalescer.enqueue(
            route_name="route", coalesce=coalesce, payload={**base, "comment": {"id": 2}},
            event_type="issue_comment", prompt="second", delivery_id="d2", now=0.1,
        )
        assert len(coalescer.pending) == 1
        entry = next(iter(coalescer.pending.values()))
        assert entry.count == 2
        assert entry.delivery_id == "d2"
        await coalescer.flush()
        assert dispatched == ["d2"]

    asyncio.run(body())
