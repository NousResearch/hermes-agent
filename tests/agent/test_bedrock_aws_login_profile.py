"""An ``aws login`` profile (``login_session`` in ~/.aws/config) can sign Bedrock calls.

botocore reads such a profile only with awscrt installed; without it every Bedrock call fails with
``MissingDependencyException: ... pip install "botocore[crt]"``. The ``bedrock`` extra therefore
installs ``boto3[crt]``. The test seeds a temp AWS config and login token cache the way
``aws login`` writes them and builds the real client hermes uses; no request leaves the process.
"""

from datetime import UTC, datetime, timedelta

import pytest

from agent import bedrock_adapter
from agent.bedrock_adapter import _get_bedrock_runtime_client

SESSION = "arn:aws:iam::123456789012:user/login-user"


@pytest.fixture
def aws_login_profile(tmp_path, monkeypatch):
    botocore_utils = pytest.importorskip("botocore.utils")
    cache_dir = tmp_path / "login-cache"
    expires = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    botocore_utils.LoginTokenLoader(botocore_utils.JSONFileCache(str(cache_dir))).save_token(SESSION, {
        "accessToken": {"accessKeyId": "AKIA-LOGIN", "secretAccessKey": "login-secret",
                        "sessionToken": "login-token", "expiresAt": expires, "accountId": "123456789012"},
        "refreshToken": "refresh", "dpopKey": "unused-until-refresh", "clientId": "client",
    })
    aws_config = tmp_path / "aws-config"
    aws_config.write_text(f"[profile login-p]\nlogin_session = {SESSION}\n", encoding="utf-8")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(aws_config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_LOGIN_CACHE_DIRECTORY", str(cache_dir))
    monkeypatch.setenv("AWS_PROFILE", "login-p")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    bedrock_adapter.reset_client_cache()
    yield
    bedrock_adapter.reset_client_cache()


def test_runtime_client_signs_with_an_aws_login_profile(aws_login_profile):
    pytest.importorskip("boto3")
    client = _get_bedrock_runtime_client("us-east-1")
    assert client._request_signer._credentials.access_key == "AKIA-LOGIN"
