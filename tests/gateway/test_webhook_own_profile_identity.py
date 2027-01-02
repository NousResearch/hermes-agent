"""A bare webhook route belongs to the profile the gateway serves, not to the literal 'default'.

A gateway serving a named profile (``--profile jsbc-ai``) receives deliveries on routes without a
``/p/<profile>/`` prefix. Those sessions used to be labelled ``default``: their memory provider was
bound to the served profile, so every memory hook was refused (``memory_caller_profile_unresolved``)
and the turn read the default profile's config instead of its own.
"""
from pathlib import Path

import pytest

from gateway.platforms.webhook import WebhookAdapter, _WebhookDeliveryIdentity


@pytest.fixture()
def served_profile(monkeypatch):
    """Make the process look like a gateway serving *name* from *home*."""

    def _install(home: str, name: str) -> None:
        import hermes_constants

        monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: Path(home))
        monkeypatch.setattr(hermes_constants, "profile_name_for_home", lambda _path: name)

    return _install


def test_delivery_identity_carries_the_served_profile(served_profile):
    served_profile("/srv/profiles/jsbc-ai", "jsbc-ai")
    identity = _WebhookDeliveryIdentity.from_parts(None, "plane-job-events", "sha256:abc")
    assert identity.profile == "jsbc-ai"


def test_an_unprefixed_route_binds_the_served_profile(served_profile):
    served_profile("/srv/profiles/jsbc-ai", "jsbc-ai")
    assert WebhookAdapter._route_allows_profile({}, None) is True
    assert WebhookAdapter._route_allows_profile({"profile": "jsbc-ai"}, None) is True
    assert WebhookAdapter._route_allows_profile({"profile": "default"}, None) is False


def test_a_default_profile_gateway_is_unchanged(served_profile):
    served_profile("/srv/hermes", "default")
    identity = _WebhookDeliveryIdentity.from_parts(None, "routine", "d1")
    assert identity.profile == "default"
    assert WebhookAdapter._route_allows_profile({}, None) is True
    assert WebhookAdapter._route_allows_profile({"profile": "jsbc-ai"}, None) is False


def test_an_explicit_prefix_still_wins(served_profile):
    served_profile("/srv/profiles/jsbc-ai", "jsbc-ai")
    identity = _WebhookDeliveryIdentity.from_parts("other", "routine", "d1")
    assert identity.profile == "other"
