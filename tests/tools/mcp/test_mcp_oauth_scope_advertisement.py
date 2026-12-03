"""A 401 challenge that *advertises* the resource's full scope set is not a demand.

#163259 / #162898: the configured ``oauth.scope`` is the operator's least-privilege choice, and the
SDK replaces ``client_metadata.scope`` with the 401 challenge scope or the server's whole
``scopes_supported`` before every authorization. The pin drops those extras, but it also failed
closed on *any* challenge naming a scope beyond the pin -- and a 401 challenge is an
*advertisement*, not a demand: per RFC 9728 the resource's protected-resource metadata lists every
scope the resource accepts, so a server exposing read and write tools on one endpoint advertises
their union. Failing closed on it makes such a server unreachable with any narrower scope than that
union, so the operator's read-only configuration cannot be used at all.

The distinction (RFC 6750 section 3.1) is the status code:

  401 UNAUTHORIZED       -- the resource is unauthenticated; the challenge states what it accepts
  403 INSUFFICIENT_SCOPE -- the resource is authenticated and wants more than the grant carries

Only the second is a demand. A 401 challenge that does not even *cover* the configured scope is
still a demand (the resource is asking for something else entirely), and still fails closed.
"""
from __future__ import annotations

import pytest

pytest.importorskip("mcp.client.auth.oauth2")

from .test_mcp_oauth_configured_scope import G, PIN, _flow

READ_ONLY = f"{G}gmail.readonly"
BROAD_ONLY = f"{G}gmail.send"
# The server's full scope set: a superset of PIN, exactly the shape a resource exposing read and
# write tools on one endpoint advertises (Eight Sleep: read_sleep read_device write_device).
SUPERSET = f"{PIN} {BROAD_ONLY}"


@pytest.mark.asyncio
async def test_401_advertising_a_superset_of_the_configured_scope_proceeds(tmp_path, monkeypatch):
    """A 401 whose scope covers the configured one is an advertisement: the flow proceeds and the
    consent screen carries only the configured scope."""
    response, seen, _ = await _flow(tmp_path, monkeypatch, challenge_scope=SUPERSET)
    assert response.status_code == 200
    assert seen[0]["scope"] == PIN


@pytest.mark.asyncio
async def test_401_challenge_not_covering_the_configured_scope_still_fails_closed(tmp_path, monkeypatch):
    """The refinement narrows only the advertisement case: a 401 challenge that asks for something
    other than what was configured is a demand and still fails closed."""
    from mcp.client.auth.exceptions import OAuthFlowError

    with pytest.raises(OAuthFlowError, match="outside the configured oauth.scope"):
        await _flow(tmp_path, monkeypatch, challenge_scope=BROAD_ONLY, scope=READ_ONLY)


@pytest.mark.asyncio
async def test_403_step_up_beyond_the_configured_scope_still_fails_closed(tmp_path, monkeypatch):
    """A genuine 403 ``insufficient_scope`` step-up still fails closed."""
    from mcp.client.auth.exceptions import OAuthFlowError

    with pytest.raises(OAuthFlowError, match="outside the configured oauth.scope"):
        await _flow(tmp_path, monkeypatch, stepup_scope=BROAD_ONLY, requests=2)
