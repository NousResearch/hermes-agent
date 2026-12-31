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


def test_bedrock_base_url_override_sets_the_anthropic_bedrock_endpoint(monkeypatch):
    """The documented ``BEDROCK_BASE_URL`` must reach the AnthropicBedrock client, not just the
    resolved runtime metadata (#179819)."""
    monkeypatch.delenv("ANTHROPIC_BEDROCK_BASE_URL", raising=False)
    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api/")

    with anthropic_adapter.build_anthropic_bedrock_client("us-east-1") as client:
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:18744/bedrock/api"


def test_anthropic_bedrock_base_url_env_keeps_precedence(monkeypatch):
    """``ANTHROPIC_BEDROCK_BASE_URL`` is the SDK-native override; ``BEDROCK_BASE_URL`` never pre-empts it."""
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "http://127.0.0.1:18745/sdk-native")
    monkeypatch.setenv("BEDROCK_BASE_URL", "http://127.0.0.1:18744/bedrock/api")

    with anthropic_adapter.build_anthropic_bedrock_client("us-east-1") as client:
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:18745/sdk-native"


def test_explicit_region_skips_a_mismatched_aws_bedrock_base_url(monkeypatch):
    """``build_anthropic_bedrock_client("us-east-1")`` must not route to a us-west-2 AWS override while
    signing us-east-1; same-region hosts and relays still apply, ANTHROPIC_BEDROCK_BASE_URL first."""
    monkeypatch.delenv("ANTHROPIC_BEDROCK_BASE_URL", raising=False)
    for override, expected in (
        ("https://bedrock-runtime.us-west-2.amazonaws.com/", "https://bedrock-runtime.us-east-1.amazonaws.com"),
        ("https://bedrock-runtime.us-east-1.amazonaws.com/", "https://bedrock-runtime.us-east-1.amazonaws.com"),
        ("http://127.0.0.1:18744/bedrock/api/", "http://127.0.0.1:18744/bedrock/api"),
    ):
        monkeypatch.setenv("BEDROCK_BASE_URL", override)
        with anthropic_adapter.build_anthropic_bedrock_client("us-east-1") as client:
            assert str(client.base_url).rstrip("/") == expected
