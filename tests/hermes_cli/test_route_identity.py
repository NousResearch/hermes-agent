"""``CredentialRoute``: the account a provider spelling draws on and where its saved key may go."""

import pytest

from hermes_cli.route_identity import CredentialRoute

ENDPOINT = "https://seats.example/desktop/v1"
LOOPBACK = "http://127.0.0.1:8080/v1"


@pytest.mark.parametrize(("endpoint", "url", "admitted"), [
    (ENDPOINT, ENDPOINT, True),
    (ENDPOINT, "https://SEATS.example:443/desktop/v1/", True),  # the same endpoint, spelled differently
    ("https://SEATS.example:443/desktop/v1", ENDPOINT, True),  # bound as the config spells it (``credential_route``)
    (LOOPBACK, LOOPBACK, True),  # plaintext to loopback
    (ENDPOINT, "https://seats.example/desktop/v2", False),  # a sibling path on the same origin
    (ENDPOINT, "https://other.example/desktop/v1", False),
    (ENDPOINT, "https://seats.example:8443/desktop/v1", False),
    (ENDPOINT, "http://seats.example/desktop/v1", False),  # plaintext off loopback
    (ENDPOINT, "https://user:secret@seats.example/desktop/v1", False),
    (ENDPOINT, "", False),
])
def test_a_separate_route_admits_only_its_own_endpoint(endpoint, url, admitted):
    assert CredentialRoute("seats", "seats-alt", separate=True, base_url=endpoint).admits(url) is admitted


def test_a_route_of_the_providers_own_account_is_not_separate_and_binds_no_endpoint():
    route = CredentialRoute("opencode-zen", "opencode-zen")
    assert not route.separate
    assert not route.admits("https://opencode.ai/zen/v1")


def test_a_routes_saved_key_stays_out_of_its_repr():
    route = CredentialRoute("seats", "seats-alt", separate=True, base_url=ENDPOINT, key="saved-key-fixture",
                            key_source="SEATS_TEST_KEY")
    assert "saved-key-fixture" not in repr(route)
    assert "SEATS_TEST_KEY" in repr(route)
