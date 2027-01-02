"""BEDROCK_BASE_URL is documented as the Bedrock runtime endpoint override
(#179819), but the resolver built the regional URL unconditionally, so the
resolved provider config silently ignored the setting."""

import hermes_cli.runtime_provider as rp


def _patch_bedrock(monkeypatch):
    """Stub the bedrock_adapter helpers resolve_runtime_provider imports, with
    eu-north-1 as the configured region so regional vs override is visible."""
    import agent.bedrock_adapter as ba

    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "bedrock")
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"default": ""})
    monkeypatch.setattr(rp, "load_config", lambda: {"bedrock": {}})
    monkeypatch.setattr(ba, "has_aws_credentials", lambda *_a, **_kw: True)
    monkeypatch.setattr(ba, "resolve_aws_auth_env_var", lambda: "AWS_PROFILE")
    monkeypatch.setattr(ba, "resolve_bedrock_region", lambda: "eu-north-1")


def test_resolve_runtime_provider_bedrock_honors_bedrock_base_url(monkeypatch):
    """BEDROCK_BASE_URL is documented as the Bedrock runtime override (#179819):
    the resolved base_url must reflect it, and stay regional when it is unset.
    The region still resolves independently (signing region != endpoint host)."""
    _patch_bedrock(monkeypatch)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    monkeypatch.delenv("BEDROCK_BASE_URL", raising=False)
    resolved = rp.resolve_runtime_provider(requested="bedrock", target_model="amazon.nova-pro-v1:0")
    assert resolved["base_url"] == "https://bedrock-runtime.eu-north-1.amazonaws.com"
    assert resolved["region"] == "eu-north-1"

    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api")
    resolved = rp.resolve_runtime_provider(requested="bedrock", target_model="amazon.nova-pro-v1:0")
    assert resolved["base_url"] == "http://127.0.0.1:18744/bedrock/api"
    assert resolved["region"] == "eu-north-1"


def test_resolve_runtime_provider_bedrock_base_url_does_not_move_mantle(monkeypatch):
    """BEDROCK_BASE_URL overrides the bedrock-runtime endpoint only; bare
    in-Region OpenAI ids ride Mantle's own host and must not be redirected."""
    _patch_bedrock(monkeypatch)
    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api")

    resolved = rp.resolve_runtime_provider(requested="bedrock", target_model="openai.gpt-6-astra")

    assert resolved["base_url"] == "https://bedrock-mantle.eu-north-1.api.aws/openai/v1"


