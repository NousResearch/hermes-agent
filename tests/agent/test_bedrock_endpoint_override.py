"""``BEDROCK_BASE_URL`` as the runtime endpoint override: resolver metadata, boto3 ``endpoint_url``,
client cache slots, region anchoring and the Anthropic SDK base URL (#179819)."""

from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class _RecordingBotoFactory:
    """Stand-in for boto3 whose ``client()`` records the kwargs the adapter builds."""

    def __init__(self):
        self.calls = []

    def client(self, service, **kwargs):
        self.calls.append((service, kwargs))
        return SimpleNamespace(service=service, **kwargs)


@contextmanager
def _fake_botocore():
    """Plant a ``botocore.config.Config`` so the client-build path runs without the optional bedrock
    extra installed."""
    import sys

    botocore_mod, config_mod = ModuleType("botocore"), ModuleType("botocore.config")

    class Config:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def merge(self, other):
            return other

    config_mod.Config = Config
    botocore_mod.config = config_mod
    with patch.dict(sys.modules, {"botocore": botocore_mod, "botocore.config": config_mod}):
        yield


def test_bedrock_base_url_override_reaches_the_converse_endpoint(monkeypatch):
    """``BEDROCK_BASE_URL`` must reach boto3's ``endpoint_url``, not just the resolved runtime
    metadata: an endpoint no request ever reaches is not an override (#179819)."""
    from agent import bedrock_adapter

    factory = _RecordingBotoFactory()
    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: factory)
    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")
    with _fake_botocore():
        bedrock_adapter.reset_client_cache()
        try:
            bedrock_adapter._get_bedrock_runtime_client("us-east-1", "amazon.nova-pro-v1:0")
        finally:
            bedrock_adapter.reset_client_cache()

    assert factory.calls[0][1]["endpoint_url"] == "http://127.0.0.1:18744/bedrock/api"


def test_bedrock_without_the_override_keeps_the_regional_endpoint(monkeypatch):
    from agent import bedrock_adapter

    factory = _RecordingBotoFactory()
    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: factory)
    monkeypatch.delenv("BEDROCK_BASE_URL", raising=False)
    with _fake_botocore():
        bedrock_adapter.reset_client_cache()
        try:
            bedrock_adapter._get_bedrock_runtime_client("us-east-1", "amazon.nova-pro-v1:0")
        finally:
            bedrock_adapter.reset_client_cache()

    assert "endpoint_url" not in factory.calls[0][1]


def test_bedrock_proxy_endpoint_binds_the_configured_region_and_runtime_wire(monkeypatch):
    """A ``BEDROCK_BASE_URL`` relay is not a ``bedrock-runtime`` host: binding must still sign for the
    configured region and keep the Bedrock wire identity thinking replay and token caps key off."""
    from agent.bedrock_adapter import bind_bedrock_runtime

    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    agent = SimpleNamespace(model="amazon.nova-pro-v1:0", max_tokens=4096,
                            context_compressor=SimpleNamespace(_anthropic_base_url=""))

    bind_bedrock_runtime(agent, "http://127.0.0.1:18744/bedrock/api", "bedrock_converse")

    assert agent._bedrock_region == "eu-west-1"
    assert agent._anthropic_base_url == "https://bedrock-runtime.eu-west-1.amazonaws.com"
    assert agent.context_compressor._anthropic_base_url == agent._anthropic_base_url


def test_bedrock_runtime_client_cache_keys_keep_their_shape(monkeypatch):
    """Existing fixtures insert/reset clients under ``(region, read_timeout)``; an unset override must
    keep that key, and a set one must get its own slot so two endpoints never share a client (#179819)."""
    from agent import bedrock_adapter

    factory = _RecordingBotoFactory()
    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: factory)
    monkeypatch.delenv("BEDROCK_BASE_URL", raising=False)
    with _fake_botocore():
        bedrock_adapter.reset_client_cache()
        try:
            bedrock_adapter._get_bedrock_runtime_client("us-east-1", "amazon.nova-pro-v1:0")
            assert ("us-east-1", None) in bedrock_adapter._bedrock_runtime_client_cache

            monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api")
            bedrock_adapter._get_bedrock_runtime_client("us-east-1", "amazon.nova-pro-v1:0")
            assert len(factory.calls) == 2, "a new endpoint must build its own client"
            assert ("us-east-1", None, "http://127.0.0.1:18744/bedrock/api") in \
                bedrock_adapter._bedrock_runtime_client_cache

            bedrock_adapter._get_bedrock_runtime_client("us-east-1", "amazon.nova-pro-v1:0")
            assert len(factory.calls) == 2, "the override's client must be reused"
        finally:
            bedrock_adapter.reset_client_cache()


def test_bedrock_anthropic_base_url_precedence(monkeypatch):
    """``ANTHROPIC_BEDROCK_BASE_URL`` > ``BEDROCK_BASE_URL`` > the regional runtime host, all trimmed."""
    from agent.bedrock_adapter import bedrock_anthropic_base_url

    for var in ("ANTHROPIC_BEDROCK_BASE_URL", "BEDROCK_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    assert bedrock_anthropic_base_url("eu-west-1") == "https://bedrock-runtime.eu-west-1.amazonaws.com"

    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")
    assert bedrock_anthropic_base_url("eu-west-1") == "http://127.0.0.1:18744/bedrock/api"

    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "http://127.0.0.1:18745/sdk-native/")
    assert bedrock_anthropic_base_url("eu-west-1") == "http://127.0.0.1:18745/sdk-native"


def test_launch_context_env_reads_do_not_fail_closed_under_multiplexing(monkeypatch):
    """Under multiplexing, a launch-context build (no profile home override, no bound secret scope) must
    read the ambient env for ``BEDROCK_BASE_URL`` instead of raising ``UnscopedSecretError``."""
    from agent import bedrock_adapter, secret_scope

    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")
    assert bedrock_adapter.bedrock_base_url_override() == "http://127.0.0.1:18744/bedrock/api"
    assert bedrock_adapter.bedrock_anthropic_base_url("us-east-1") == "http://127.0.0.1:18744/bedrock/api"

    factory = _RecordingBotoFactory()
    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: factory)
    with _fake_botocore():
        bedrock_adapter.reset_client_cache()
        try:
            bedrock_adapter._get_bedrock_runtime_client("us-east-1", "amazon.nova-pro-v1:0")
        finally:
            bedrock_adapter.reset_client_cache()
    assert factory.calls[0][1]["endpoint_url"] == "http://127.0.0.1:18744/bedrock/api"


def test_bedrock_region_requires_an_aws_runtime_host(monkeypatch):
    """Only AWS hosts anchor a region: a corporate relay named ``bedrock-runtime.internal`` must fall back
    to the configured region rather than signing SigV4 for ``internal`` (#179819)."""
    from agent import bedrock_adapter

    monkeypatch.setattr(bedrock_adapter, "resolve_bedrock_runtime_region", lambda: "eu-west-1")

    assert bedrock_adapter.bedrock_region_from_runtime_url(
        "https://bedrock-runtime.internal.example.com") == "eu-west-1"
    assert bedrock_adapter.bedrock_region_from_runtime_url(
        "https://bedrock-runtime.us-east-1.amazonaws.com") == "us-east-1"
    assert bedrock_adapter.bedrock_region_from_runtime_url(
        "https://bedrock-runtime.cn-north-1.amazonaws.com.cn") == "cn-north-1"
    assert bedrock_adapter.bedrock_region_from_runtime_url(
        "https://vpce-0abc.bedrock-runtime.us-west-2.vpce.amazonaws.com") == "us-west-2"


def test_aws_override_region_must_match_the_requested_region(monkeypatch):
    """Host and SigV4 region must agree: an AWS BEDROCK_BASE_URL in another region is skipped for an
    explicitly requested region, while a same-region host or a relay still applies (#179819)."""
    from agent import bedrock_adapter

    factory = _RecordingBotoFactory()
    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: factory)

    def endpoint(region, override):
        monkeypatch.setenv("BEDROCK_BASE_URL", override)
        with _fake_botocore():
            bedrock_adapter.reset_client_cache()
            try:
                bedrock_adapter._get_bedrock_runtime_client(region, "amazon.nova-pro-v1:0")
            finally:
                bedrock_adapter.reset_client_cache()
        return factory.calls[-1][1].get("endpoint_url")

    assert endpoint("us-east-1", "https://bedrock-runtime.us-west-2.amazonaws.com") is None
    assert endpoint("us-east-1", "https://bedrock-runtime.us-east-1.amazonaws.com") == \
        "https://bedrock-runtime.us-east-1.amazonaws.com"
    assert endpoint("us-east-1", "http://127.0.0.1:18744/bedrock/api") == "http://127.0.0.1:18744/bedrock/api"


def test_bedrock_anthropic_base_url_skips_a_mismatched_aws_host(monkeypatch):
    """The AnthropicBedrock endpoint follows the same rule, with ANTHROPIC_BEDROCK_BASE_URL still first."""
    from agent.bedrock_adapter import bedrock_anthropic_base_url

    monkeypatch.delenv("ANTHROPIC_BEDROCK_BASE_URL", raising=False)
    monkeypatch.setenv("BEDROCK_BASE_URL", "https://bedrock-runtime.us-west-2.amazonaws.com/")
    assert bedrock_anthropic_base_url("us-east-1") == "https://bedrock-runtime.us-east-1.amazonaws.com"
    assert bedrock_anthropic_base_url("us-west-2") == "https://bedrock-runtime.us-west-2.amazonaws.com"

    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")
    assert bedrock_anthropic_base_url("us-east-1") == "http://127.0.0.1:18744/bedrock/api"

    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "http://127.0.0.1:18745/sdk-native")
    assert bedrock_anthropic_base_url("us-east-1") == "http://127.0.0.1:18745/sdk-native"


def test_bedrock_region_reads_a_fips_runtime_host():
    """FIPS runtime hosts (``bedrock-runtime-fips.<region>``) name their region too (#179819)."""
    from agent.bedrock_adapter import bedrock_region_from_runtime_url

    assert bedrock_region_from_runtime_url(
        "https://bedrock-runtime-fips.us-west-2.amazonaws.com") == "us-west-2"
    assert bedrock_region_from_runtime_url(
        "https://bedrock-runtime-fips.us-west-2.vpce.amazonaws.com") == "us-west-2"
