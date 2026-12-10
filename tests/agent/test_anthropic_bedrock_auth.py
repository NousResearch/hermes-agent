"""Each served profile signs Bedrock calls with its own credential (#132685, #146546), without network I/O."""

from contextlib import contextmanager

import httpx
import pytest

anthropic = pytest.importorskip("anthropic")
pytest.importorskip("boto3")

from agent import anthropic_adapter, secret_scope
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@pytest.fixture
def requests_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(anthropic_adapter, "_anthropic_sdk", anthropic)
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "launch-bearer")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    credentials = tmp_path / "credentials"
    credentials.write_text("".join(f"[{name}]\naws_access_key_id={name}-key\naws_secret_access_key={name}-secret\n"
                                   for name in ("first", "second")), encoding="utf-8")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    sent = []

    def send(_client, request, **kwargs):
        sent.append(request)
        return httpx.Response(200, request=request, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-test",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    return sent


@contextmanager
def _profile(home, env):
    home.mkdir(exist_ok=True)
    (home / ".env").write_text(env, encoding="utf-8")
    home_token = set_hermes_home_override(str(home))
    secret_token = secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home))
    try:
        yield
    finally:
        secret_scope.reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)


def _request():
    """One call on the built client, one on the clone the prompt-cache warmer sends through."""
    with anthropic_adapter.build_anthropic_bedrock_client("us-east-1", timeout=42) as client:
        assert client.max_retries == 0
        assert client.timeout.read == 42
        for sender in (client, client.with_options(max_retries=0, timeout=5)):
            response = sender.messages.create(model="claude-test", max_tokens=8, messages=[{"role": "user", "content": "hi"}])
            assert response.content[0].text == "ok"


@pytest.mark.parametrize(("profile_env", "expected"), [
    ("AWS_BEARER_TOKEN_BEDROCK={name}-bearer\n", "Bearer {name}-bearer"),
    ("AWS_BEARER_TOKEN_BEDROCK={name}-bearer\nAWS_PROFILE={name}\n", "Bearer {name}-bearer"),
    ("AWS_PROFILE={name}\n", "AWS4-HMAC-SHA256 Credential={name}-key/"),
    ("AWS_ACCESS_KEY_ID={name}-key\nAWS_SECRET_ACCESS_KEY={name}-secret\n", "AWS4-HMAC-SHA256 Credential={name}-key/"),
], ids=["bearer-only", "bearer-and-profile", "named-profile", "key-pair"])
def test_native_client_signs_with_the_served_profiles_own_credential(tmp_path, requests_sent, profile_env, expected):
    """Each served profile builds AnthropicBedrock from its own scope (#146546): its bearer wins over
    its IAM settings without the SDK's "Cannot specify both" crash, and a profile without one signs
    SigV4 instead of picking up the launch env's bearer."""
    for name in ("first", "second", "first"):
        with _profile(tmp_path / name, profile_env.format(name=name)):
            _request()
        assert [r.headers["authorization"][:len(expected.format(name=name))] for r in requests_sent[-2:]] == \
            [expected.format(name=name)] * 2


def test_native_bearer_client_never_leaks_launch_base_url(tmp_path, requests_sent, monkeypatch):
    """A served bearer profile's own AWS_ENDPOINT_URL_BEDROCK_RUNTIME must win over the launch
    env's ANTHROPIC_BEDROCK_BASE_URL, on both the built client and its with_options clone (#149486)."""
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://launch.invalid")
    profile_env = "AWS_BEARER_TOKEN_BEDROCK=profile-bearer\nAWS_ENDPOINT_URL_BEDROCK_RUNTIME=https://profile.invalid/bedrock\n"
    with _profile(tmp_path / "scoped", profile_env):
        _request()
    for request in requests_sent[-2:]:
        assert str(request.url).startswith("https://profile.invalid/bedrock/")
        assert request.headers["authorization"] == "Bearer profile-bearer"


def test_unscoped_static_bearer_keeps_sdk_base_url(requests_sent, monkeypatch):
    """Without a served profile the SDK still resolves its own ANTHROPIC_BEDROCK_BASE_URL (#149486)."""
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://proxy.invalid/bedrock")
    _request()
    for request in requests_sent[-2:]:
        assert str(request.url).startswith("https://proxy.invalid/bedrock/")
        assert request.headers["authorization"] == "Bearer launch-bearer"


@pytest.fixture
def key_cmd(monkeypatch):
    from agent import bedrock_adapter
    monkeypatch.setattr("hermes_cli.config.load_config_readonly",
                        lambda: {"providers": {"bedrock": {"key_cmd": "mint-gateway-token"}}})
    monkeypatch.setattr("agent.command_token_source._mint", lambda *_args, **_kwargs: ("gateway-token", 3600.0))
    bedrock_adapter.reset_client_cache()
    yield
    bedrock_adapter.reset_client_cache()


def test_unscoped_key_cmd_bearer_uses_configured_gateway(requests_sent, key_cmd, monkeypatch):
    """A key_cmd token belongs to the user's gateway, never ANTHROPIC_BEDROCK_BASE_URL or AWS (#149486)."""
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://proxy.invalid/bedrock")
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "https://gateway.invalid/runtime")
    _request()
    for request in requests_sent[-2:]:
        assert str(request.url).startswith("https://gateway.invalid/runtime/")
        assert request.headers["authorization"] == "Bearer gateway-token"


@pytest.mark.parametrize("scoped", [False, True], ids=["unscoped", "served-profile"])
def test_key_cmd_bearer_without_gateway_endpoint_is_refused(tmp_path, requests_sent, key_cmd, monkeypatch, scoped):
    monkeypatch.delenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", raising=False)
    with pytest.raises(RuntimeError, match="AWS_ENDPOINT_URL_BEDROCK_RUNTIME"):
        if scoped:
            with _profile(tmp_path / "scoped", ""):
                anthropic_adapter.build_anthropic_bedrock_client("us-east-1")
        else:
            anthropic_adapter.build_anthropic_bedrock_client("us-east-1")
    assert requests_sent == []


def test_multiplex_profiles_sign_converse_with_their_own_credential(tmp_path, monkeypatch):
    """Under multiplexing each served profile signs Converse with its OWN credential (#132685):
    a bearer-only profile is admitted and sends its own API key, and a key-pair profile signs
    SigV4 with its own key even though the launch env carries a bearer token botocore would
    otherwise prefer."""
    pytest.importorskip("botocore.session", reason="botocore (bedrock extra) required")
    from agent import bedrock_adapter, secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bearer-launch")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("BOTO_CONFIG", str(tmp_path / "boto"))
    import botocore.loaders
    monkeypatch.setattr(botocore.loaders.Loader, "CUSTOMER_DATA_PATH", str(tmp_path / "aws-models"))
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    homes = {"bearer": "AWS_BEARER_TOKEN_BEDROCK=bearer-A\n",
             "keys": "AWS_ACCESS_KEY_ID=AKIAPROFILEK\nAWS_SECRET_ACCESS_KEY=secret-K\n"}

    def authorization(name):
        home = tmp_path / name
        home.mkdir()
        (home / ".env").write_text(homes[name], encoding="utf-8")
        h_tok = set_hermes_home_override(str(home))
        s_tok = secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home))
        sent = {}

        def capture(request, **_):
            sent["auth"] = request.headers.get("Authorization")
            raise RuntimeError("captured")
        try:
            client = bedrock_adapter._get_bedrock_runtime_client("us-east-1")
            client.meta.events.register("before-send.*", capture)
            with pytest.raises(RuntimeError, match="captured"):
                client.converse(modelId="m", messages=[{"role": "user", "content": [{"text": "hi"}]}])
        finally:
            secret_scope.reset_secret_scope(s_tok)
            reset_hermes_home_override(h_tok)
        auth = sent["auth"]
        return auth.decode() if isinstance(auth, bytes) else auth

    bedrock_adapter.reset_client_cache()
    try:
        assert authorization("bearer") == "Bearer bearer-A"
        assert authorization("keys").startswith("AWS4-HMAC-SHA256 Credential=AKIAPROFILEK/")
    finally:
        bedrock_adapter.reset_client_cache()
