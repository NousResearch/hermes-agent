"""The webhook route digest pins the egress contract, not the whole route document.

A webhook-triggered run can last minutes. The digest computed at admission is re-computed when
the reply is sent; when it hashed the entire route dict, editing the subscription's prompt,
filters or toolsets mid-run changed the digest and the reply was rejected as
``AuthorityRefusal('admission_conflict')`` — the response was silently dropped and the log only
showed two "Webhook destination unavailable" warnings.

What the digest has to protect is *where the reply goes*: a route repointed at another chat, chat
thread, delivery type or profile must invalidate the admission. Prompt-side fields must not.
"""
import pytest

from gateway.platforms.webhook import _WebhookDeliveryIdentity
from gateway.platforms.webhook_delivery import route_digest
from persistence.core.errors import AuthorityRefusal

ROUTE = "moriv1-pr-review"


def _chat_id(delivery="d-1"):
    return _WebhookDeliveryIdentity.from_parts("default", ROUTE, delivery).session_chat_id


class _Adapter:
    def __init__(self, route):
        self._routes = {ROUTE: route}

    def _reload_dynamic_routes(self):
        pass


BASE = {
    "description": "MoriV1 PR review wakeup",
    "events": ["pull_request_review"],
    "secret": "s" * 64,
    "signature": "github",
    "deliver": "telegram",
    "deliver_extra": {"chat_id": "-1003855926226", "message_thread_id": 34357},
    "profile": "default",
    "prompt": "audit prompt v1",
    "filters": [{"field": "review.user.login", "equals": "owner"}],
    "toolsets": ["terminal"],
    "created_at": "2026-12-11T13:32:23Z",
}


def _digest(**overrides):
    route = dict(BASE)
    route.update(overrides)
    return route_digest(_Adapter(route), _chat_id())


@pytest.mark.parametrize("field,value", [
    ("prompt", "audit prompt v2"),
    ("filters", []),
    ("toolsets", []),
    ("description", "changed description"),
    ("events", ["pull_request_review", "issue_comment"]),
    ("secret", "t" * 64),
    ("created_at", "2026-12-12T00:00:00Z"),
])
def test_prompt_side_edits_keep_the_digest(field, value):
    """Editing what the agent is told must not invalidate a reply already in flight."""
    assert _digest() == _digest(**{field: value})


@pytest.mark.parametrize("field,value", [
    ("deliver", "log"),
    ("deliver_extra", {"chat_id": "-100999"}),
    ("deliver_extra", {"chat_id": "-1003855926226", "message_thread_id": 1}),
    ("profile", "other"),
    ("mirror", {"deliver": "telegram"}),
])
def test_egress_edits_change_the_digest(field, value):
    """Repointing the reply must invalidate the admission."""
    assert _digest() != _digest(**{field: value})


def test_digest_is_stable_across_calls():
    assert _digest() == _digest()


def test_unknown_route_raises_not_found():
    class _Empty:
        _routes = {}

        def _reload_dynamic_routes(self):
            pass

    with pytest.raises(AuthorityRefusal):
        route_digest(_Empty(), _chat_id())
