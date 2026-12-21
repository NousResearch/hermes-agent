"""A key-protected local llama-server is present — not absent (#164751).

The reported failure: ``provider: llamacpp`` with a valid key bound to the endpoint still reported
"no local llama.cpp server is running", because the resolver's detection rung returned a bare 401
to the caller as if nothing had answered. Both halves of the contract are pinned here:

* a credential the caller bound is presented to a port that *demanded* one, and the keyed ``/props``
  is what verifies the llama.cpp fingerprint;
* a bare 401 is never a fingerprint, and a port nobody configured never sees a secret.

The managed-endpoint rung is stubbed out so these exercise detection only.
"""

from __future__ import annotations

import pytest

from hermes_cli.local_runtime import endpoint as endpoint_mod
from hermes_cli.local_runtime.detect import probe_port
from hermes_cli.local_runtime.endpoint import LocalRuntimeAuthRequired, resolve_llamacpp_endpoint

KEY = "stub-bound-key"
WRONG = "stub-wrong-key"


@pytest.fixture(autouse=True)
def _no_managed_server(monkeypatch):
    """Detection-only: no state file, no boot kick, no implicit 8080 probes."""
    monkeypatch.setattr(endpoint_mod, "_state_endpoint", lambda: None)
    monkeypatch.setattr("hermes_cli.local_runtime.detect.DEFAULT_PROBE_PORTS", ())


def _resolve(port: int, *, api_key: str | None = None):
    return resolve_llamacpp_endpoint(
        config={"local_runtime": {"detect_ports": [port]}}, api_key=api_key, wait_for_boot_s=0)


def test_a_bound_key_verifies_the_fingerprint_behind_the_wall(llama_stub_factory):
    stub = llama_stub_factory(api_key=KEY)

    resolved = _resolve(stub.port, api_key=KEY)

    assert resolved == {"base_url": stub.base_url, "api_key": KEY}
    # The wall was met first, then answered: unauthenticated /props, then the keyed one.
    props_auth = [r["auth"] for r in stub.seen if r["path"] == "/props"]
    assert props_auth[0] == ""
    assert props_auth[-1] == f"Bearer {KEY}"


def test_no_bound_key_reports_authentication_required(llama_stub_factory):
    stub = llama_stub_factory(api_key=KEY)

    with pytest.raises(LocalRuntimeAuthRequired) as raised:
        _resolve(stub.port)

    assert raised.value.base_url == stub.base_url
    assert raised.value.key_rejected is False
    assert "requires an API key" in str(raised.value)
    assert str(raised.value).endswith("or a `custom_providers` entry).")
    # Nothing to present, so nothing was presented — and no keyless request was ever rewritten.
    assert set(stub.auth_headers()) == {""}


def test_a_wrong_key_is_reported_as_rejected_not_absent(llama_stub_factory):
    stub = llama_stub_factory(api_key=KEY)

    with pytest.raises(LocalRuntimeAuthRequired) as raised:
        _resolve(stub.port, api_key=WRONG)

    assert raised.value.key_rejected is True
    assert "rejected the configured API key" in str(raised.value)
    # It really was offered (once) and really was refused.
    assert stub.auth_headers().count(f"Bearer {WRONG}") == 1
    assert not stub.saw_key(KEY)


def test_a_keyless_server_resolves_without_being_shown_the_key(llama_stub_factory):
    """A bound key is not a credential to volunteer: an open server needs none."""
    stub = llama_stub_factory()

    resolved = _resolve(stub.port, api_key=KEY)

    assert resolved == {"base_url": stub.base_url, "api_key": ""}
    assert not stub.saw_key(KEY)


def test_a_key_never_reaches_a_port_nobody_configured(llama_stub_factory, monkeypatch):
    """The scanned-default-port case: somebody else's 401 must not get the user's secret."""
    stranger = llama_stub_factory(api_key="some-other-services-key")
    ours = llama_stub_factory()
    monkeypatch.setattr("hermes_cli.local_runtime.detect.DEFAULT_PROBE_PORTS", (stranger.port,))

    resolved = _resolve(ours.port, api_key=KEY)

    assert resolved == {"base_url": ours.base_url, "api_key": ""}
    assert stranger.auth_headers(), "the stranger port should have been probed"
    assert not stranger.saw_key(KEY)
    assert set(stranger.auth_headers()) == {""}


def test_the_only_candidate_on_llama_servers_default_port_gets_the_bound_key(llama_stub_factory,
                                                                           monkeypatch):
    """The reporter's shape: a llamacpp key bound, one server listening, config names no port.

    llama-server's own default port is the one place a bound key plausibly belongs, so it is
    offered there once — and the fingerprint behind the wall decides whether it resolves.
    """
    stub = llama_stub_factory(api_key=KEY)
    monkeypatch.setattr("hermes_cli.local_runtime.detect.DEFAULT_PROBE_PORTS", (stub.port,))

    resolved = resolve_llamacpp_endpoint(config={}, api_key=KEY, wait_for_boot_s=0)

    assert resolved == {"base_url": stub.base_url, "api_key": KEY}
    assert stub.saw_key(KEY)


def test_a_lone_bare_401_is_not_a_llamacpp_fingerprint(llama_stub_factory):
    """Present-but-walled is all a 401 proves; with nothing bound there is nothing to report."""
    stub = llama_stub_factory(api_key=KEY)

    hit = probe_port(stub.port)

    assert hit is not None and hit.auth_required is True
    assert hit.build_info == "" and hit.model_path == "" and hit.n_ctx is None
    assert resolve_llamacpp_endpoint(config={}, wait_for_boot_s=0) is None
