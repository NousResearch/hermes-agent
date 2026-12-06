"""The locked Bedrock extra must support the AWS CLI login credential chain."""

import tomllib
from pathlib import Path


def test_bedrock_extra_locks_the_aws_login_crt_dependency():
    root = Path(__file__).resolve().parents[2]
    with (root / "uv.lock").open("rb") as lockfile:
        packages = {entry["name"]: entry for entry in tomllib.load(lockfile)["package"]}

    bedrock = packages["hermes-agent"]["optional-dependencies"]["bedrock"]
    assert any(dep["name"] == "boto3" and "crt" in dep.get("extra", ()) for dep in bedrock)
    boto3_crt = packages["boto3"]["optional-dependencies"]["crt"]
    assert any(dep["name"] == "botocore" and "crt" in dep.get("extra", ()) for dep in boto3_crt)
    botocore_crt = packages["botocore"]["optional-dependencies"]["crt"]
    assert any(dep["name"] == "awscrt" for dep in botocore_crt)
    assert "awscrt" in packages
