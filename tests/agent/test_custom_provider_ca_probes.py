"""Probe-specific policy edges; real TLS handshakes live in test_ssl_transport_contracts."""
import ssl
from unittest.mock import MagicMock, patch

import pytest

from agent.model_metadata_http import resolve_verify
from hermes_cli.models import _custom_provider_ssl_context

_BASE = "https://relay.example.invalid/v1"


@pytest.fixture
def clean_env(monkeypatch):
    for key in ("HERMES_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


@pytest.mark.parametrize("case", ["no-url", "unmatched", "missing-ca", "config-error"])
@pytest.mark.parametrize("ambient", [False, True])
def test_probe_policy_edges(clean_env, case, ambient):
    if ambient:
        clean_env.setenv("SSL_CERT_FILE", "/does/not/exist.pem")
    providers = MagicMock(return_value=[{
        "name": "test", "base_url": _BASE if case != "unmatched" else "https://other.invalid",
        "ssl_ca_cert": "/missing-provider.pem",
    }])
    if case == "config-error":
        providers.side_effect = RuntimeError("config unavailable")
    url = "" if case == "no-url" else _BASE
    with patch("hermes_cli.config.get_compatible_custom_providers", providers):
        verify = resolve_verify(url)
        context = _custom_provider_ssl_context(url)
        assert context is (verify if ambient else None)
    if ambient:
        assert verify.verify_mode == ssl.CERT_REQUIRED and verify.check_hostname
    else:
        assert verify is True
    if not url:
        providers.assert_not_called()
