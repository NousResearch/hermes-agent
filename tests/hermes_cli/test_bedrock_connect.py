"""The GUI's AWS Bedrock sign-in (``/api/providers/bedrock``).

Real boto3 signs real requests to a loopback fake of the Bedrock control plane, reached through
botocore's endpoint override, and the routes write to the suite's temp HERMES_HOME.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("boto3")
from fastapi.testclient import TestClient

from agent import bedrock_adapter
from hermes_cli import bedrock_connect
from hermes_cli.config import load_config, load_env, save_config, save_env_value
from hermes_cli.model_setup_flows_bedrock import _bedrock_text_model_ids

# Access key id (or bearer token) -> the error AWS answers with; any other credential is accepted.
_REFUSALS = {
    "AKIAWRONG": ("UnrecognizedClientException", "The security token included in the request is invalid."),
    "AKIAEXPIRED": ("ExpiredTokenException", "The security token included in the request is expired."),
    "AKIANOLIST": ("AccessDeniedException", "User is not authorized to perform bedrock:ListFoundationModels"),
    "bad-key": ("AccessDeniedException", "Authentication failed: Please make sure your API Key is valid."),
}


class _ControlPlane(BaseHTTPRequestHandler):
    signed_by: list[str] = []

    def do_GET(self):
        scheme, _, rest = self.headers.get("Authorization", "").partition(" ")
        who = rest if scheme == "Bearer" else rest.partition("Credential=")[2].partition("/")[0]
        self.signed_by.append(who)
        status, headers, body = 200, {}, {}
        if who in _REFUSALS:
            code, message = _REFUSALS[who]
            status, headers, body = 403, {"x-amzn-ErrorType": code}, {"message": message}
        elif self.path.startswith("/foundation-models"):
            body = {"modelSummaries": [{
                "modelId": "anthropic.claude-sonnet-4-6", "modelName": "Claude Sonnet 4.6",
                "providerName": "Anthropic", "inputModalities": ["TEXT"], "outputModalities": ["TEXT"],
                "responseStreamingSupported": True, "modelLifecycle": {"status": "ACTIVE"}}]}
        else:
            body = {"inferenceProfileSummaries": []}
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


@pytest.fixture()
def control_plane(monkeypatch, tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ControlPlane)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _ControlPlane.signed_by = []
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK", f"http://127.0.0.1:{server.server_port}")
    # Never read the developer's own ~/.aws.
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws-credentials"))
    for var in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    bedrock_adapter.reset_client_cache()
    bedrock_adapter.reset_discovery_cache()
    yield tmp_path
    server.shutdown()


@pytest.fixture()
def client(control_plane):
    from hermes_cli import web_server

    return TestClient(web_server.app, headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN})


def _keys(access_key_id="AKIAGOOD", **extra):
    return {"method": "access_keys", "region": "us-east-1", "access_key_id": access_key_id,
            "secret_access_key": "s3cret", **extra}


def test_connect_saves_the_sign_in_region_and_offers_a_model(client):
    result = client.post("/api/providers/bedrock", json=_keys(session_token="tok")).json()

    assert result == {"ok": True, "message": "", "warning": "", "model": "anthropic.claude-sonnet-4-6"}
    env = load_env()
    assert (env["AWS_ACCESS_KEY_ID"], env["AWS_SECRET_ACCESS_KEY"], env["AWS_SESSION_TOKEN"]) == (
        "AKIAGOOD", "s3cret", "tok")
    assert load_config()["bedrock"]["region"] == "us-east-1"
    status = client.get("/api/providers/bedrock").json()
    assert status["method"] == "access_keys" and "s3cret" not in json.dumps(status)


@pytest.mark.parametrize(("payload", "says"), [
    (_keys("AKIAWRONG"), "rejected"),
    (_keys("AKIAEXPIRED"), "expired"),
    ({"method": "api_key", "region": "us-east-1", "api_key": "bad-key"}, "us-east-1 is the region it was created in"),
    ({"method": "profile", "region": "us-east-1", "aws_profile": "nope"}, "nope"),
    (_keys(region="not a region"), "not an AWS region"),
], ids=["wrong-key", "expired", "bad-api-key", "missing-profile", "bad-region"])
def test_a_refused_sign_in_leaves_the_working_one_in_place(client, payload, says):
    save_env_value("AWS_PROFILE", "working")

    result = client.post("/api/providers/bedrock", json=payload).json()

    assert result["ok"] is False and says in result["message"]
    assert load_env() == {"AWS_PROFILE": "working"}


def test_a_credential_that_cannot_list_models_is_kept_with_a_warning(client):
    result = client.post("/api/providers/bedrock", json=_keys("AKIANOLIST")).json()

    assert result["ok"] is True and "would not list models" in result["warning"]
    assert result["model"].startswith(("us.", "global."))
    assert load_env()["AWS_ACCESS_KEY_ID"] == "AKIANOLIST"


def test_switching_method_removes_the_credential_that_would_outrank_it(client, control_plane):
    (control_plane / "aws-credentials").write_text(
        "[work]\naws_access_key_id = AKIAPROFILE\naws_secret_access_key = x\n", encoding="utf-8")
    assert client.post("/api/providers/bedrock", json=_keys(session_token="tok")).json()["ok"]

    assert client.get("/api/providers/bedrock").json()["profiles"] == ["work"]
    signed_in = client.post("/api/providers/bedrock",
                            json={"method": "profile", "region": "us-west-2", "aws_profile": "work"}).json()

    assert signed_in["ok"] is True
    assert load_env() == {"AWS_PROFILE": "work"}
    assert _ControlPlane.signed_by[-1] == "AKIAPROFILE"


def _claude_route_signer() -> str:
    """The access key the anthropic SDK's Bedrock client (the Claude route) would sign with."""
    from anthropic.lib.bedrock._auth import get_auth_headers

    headers = get_auth_headers(
        method="POST", url="https://bedrock-runtime.us-east-1.amazonaws.com/model/x/invoke", headers={"connection": "keep-alive"},
        aws_access_key=None, aws_secret_key=None, aws_session_token=None, region="us-east-1",
        profile=None, data="{}")
    return headers["Authorization"].partition("Credential=")[2].partition("/")[0]


def test_refreshed_credentials_sign_the_next_request_without_a_restart(client):
    pytest.importorskip("anthropic")
    for key in ("AKIAFIRST", "AKIASECOND"):
        assert client.post("/api/providers/bedrock", json=_keys(key)).json()["ok"]
        _ControlPlane.signed_by.clear()
        bedrock_adapter.reset_discovery_cache()

        bedrock_adapter.discover_bedrock_models("us-east-1")

        assert set(_ControlPlane.signed_by) == {key}
        assert _claude_route_signer() == key


def test_new_keys_connect_even_when_the_saved_profile_is_broken(client):
    save_env_value("AWS_PROFILE", "deleted-profile")

    assert client.post("/api/providers/bedrock", json=_keys()).json()["ok"] is True


def test_disconnect_forgets_the_sign_in_and_region(client):
    assert client.post("/api/providers/bedrock", json=_keys()).json()["ok"]

    assert client.delete("/api/providers/bedrock").json() == {"ok": True}

    assert load_env() == {}
    assert not load_config()["bedrock"]["region"]
    assert client.get("/api/providers/bedrock").json()["method"] is None


def test_profile_scoped_connect_writes_only_that_profile(client):
    from hermes_cli import profiles

    other = profiles.get_profile_dir("work")
    other.mkdir(parents=True, exist_ok=True)
    (other / "config.yaml").write_text("{}\n", encoding="utf-8")

    result = client.post("/api/providers/bedrock?profile=work", json=_keys()).json()

    # The live listing, so discovery signed with what was just saved, not a pre-save snapshot.
    assert result["ok"] and result["model"] == "anthropic.claude-sonnet-4-6"
    assert "AKIAGOOD" in (other / ".env").read_text(encoding="utf-8")
    assert load_env() == {}


def test_discovered_models_fall_back_to_ids_routable_from_the_region(control_plane, monkeypatch):
    monkeypatch.setattr(bedrock_adapter, "discover_bedrock_models", lambda region: [])

    assert not [m for m in bedrock_connect.discovered_models("eu-west-1") if m.startswith("us.")]


@pytest.mark.parametrize(("region", "listed", "expected"), [
    ("us-west-2", ("us.anthropic.claude-sonnet-4-6", "us.anthropic.claude-sonnet-5-5",
                   "global.anthropic.claude-sonnet-5-5"), "global.anthropic.claude-sonnet-5-5"),
    ("eu-west-1", ("eu.anthropic.claude-sonnet-5-5", "global.anthropic.claude-sonnet-5-5"),
     "global.anthropic.claude-sonnet-5-5"),
    ("us-west-2", ("us.amazon.nova-pro-v1:0", "us.anthropic.claude-sonnet-4-6"), "us.anthropic.claude-sonnet-4-6"),
])
def test_default_model_prefers_sonnet_5_5_on_the_global_endpoint(region, listed, expected):
    models = _bedrock_text_model_ids([{"id": model_id} for model_id in listed], region)

    assert bedrock_connect.default_model(models) == expected


@pytest.mark.parametrize(("provider", "expected"), [
    ("bedrock", "https://bedrock-runtime.us-west-2.amazonaws.com"),
    ("custom", "https://bedrock-runtime.us-east-1.amazonaws.com"),
])
def test_changing_region_moves_the_saved_bedrock_endpoint_with_it(client, provider, expected):
    save_config({**load_config(), "model": {
        "provider": provider, "default": "anthropic.claude-sonnet-4-6",
        "base_url": "https://bedrock-runtime.us-east-1.amazonaws.com"}})

    assert client.post("/api/providers/bedrock", json=_keys(region="us-west-2")).json()["ok"]

    assert load_config()["model"]["base_url"] == expected
