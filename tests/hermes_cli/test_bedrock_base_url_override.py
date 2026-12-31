"""The resolved Bedrock runtime honours the documented ``BEDROCK_BASE_URL`` override (#179819)."""

from hermes_cli import runtime_provider as rp


def _patch_bedrock(monkeypatch, *, region: str) -> None:
    """Stub the credential/region probes so resolution needs no AWS access."""
    import agent.bedrock_adapter as ba

    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "bedrock")
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"default": "amazon.nova-pro-v1:0"})
    monkeypatch.setattr(rp, "load_config", lambda: {"bedrock": {}})
    monkeypatch.setattr(ba, "has_aws_credentials", lambda *_a, **_kw: True)
    monkeypatch.setattr(ba, "resolve_aws_auth_env_var", lambda: "AWS_PROFILE")
    monkeypatch.setattr(ba, "resolve_bedrock_region", lambda: region)


def test_bedrock_runtime_uses_the_documented_base_url_override(monkeypatch):
    _patch_bedrock(monkeypatch, region="us-east-1")
    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")

    resolved = rp.resolve_runtime_provider(requested="bedrock")

    assert resolved["provider"] == "bedrock"
    assert resolved["api_mode"] == "bedrock_converse"
    assert resolved["base_url"] == "http://127.0.0.1:18744/bedrock/api"


def test_bedrock_runtime_defaults_to_the_regional_host(monkeypatch):
    _patch_bedrock(monkeypatch, region="us-east-1")
    monkeypatch.delenv("BEDROCK_BASE_URL", raising=False)

    assert rp.resolve_runtime_provider(requested="bedrock")["base_url"] == \
        "https://bedrock-runtime.us-east-1.amazonaws.com"


def test_stored_bedrock_endpoints_include_the_base_url_override(monkeypatch):
    """A gateway session saved against ``BEDROCK_BASE_URL`` must be recognised as bedrock's own endpoint."""
    import agent.bedrock_adapter as ba
    from hermes_cli import runtime_provider_backends as rb

    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "bedrock")
    monkeypatch.setattr(ba, "resolve_bedrock_runtime_region", lambda *a, **k: "us-east-1")

    monkeypatch.delenv("BEDROCK_BASE_URL", raising=False)
    assert rb._stored_endpoints(rp, "bedrock") == {"https://bedrock-runtime.us-east-1.amazonaws.com"}

    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")
    assert rb._stored_endpoints(rp, "bedrock") == {
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "http://127.0.0.1:18744/bedrock/api",
    }
