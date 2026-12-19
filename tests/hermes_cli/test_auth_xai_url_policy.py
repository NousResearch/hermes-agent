"""xAI URL policy: a rejected base_url or discovery endpoint never echoes a credential it carries."""
import logging

import pytest

from hermes_cli.auth import AuthError


def test_xai_url_rejection_never_echoes_userinfo(caplog):
    """A rejected URL carrying userinfo, parseable or not, must not put that credential in the
    AuthError or the warning log."""
    from hermes_cli.auth_xai import _xai_validate_inference_base_url, _xai_validate_oauth_endpoint

    secret = "s3cr3t-pass"
    urls = (f"https://user:{secret}@api.x.ai/v1", f"https://user:{secret}@evil.example/v1",
            f"http://user:{secret}@api.x.ai/v1", f"https://{secret}\\@api.x.ai/v1",
            # Unparseable or authority-less: urlparse sees no netloc userinfo, or raises.
            f"https://user:{secret}@[::1/v1", f"user:{secret}@evil.example", f"https:user:{secret}@evil.example",
            f"https://api.x.ai:{secret}/v1",  # non-numeric port: parses, but raises once the port is read
            # On-authority but off-origin: the warning names only scheme + host, never path or query.
            f"https://evil.example/{secret}/v1?api_key={secret}")
    with caplog.at_level(logging.WARNING, logger="hermes_cli.auth"):
        for url in urls:
            assert _xai_validate_inference_base_url(url, fallback="https://api.x.ai/v1") == "https://api.x.ai/v1"
            with pytest.raises(AuthError) as excinfo:
                _xai_validate_oauth_endpoint(url, field="token_endpoint")
            assert secret not in str(excinfo.value)
    assert len(caplog.records) == len(urls)
    assert secret not in caplog.text
    assert "https://evil.example " in caplog.records[-1].getMessage()
