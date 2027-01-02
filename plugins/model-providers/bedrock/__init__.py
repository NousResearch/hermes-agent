"""AWS Bedrock provider profile."""

from providers import register_provider
from providers.base import ProviderProfile


def _classify_stream_error(error, *, status_code, **_):
    """ConverseStream reports outages in botocore's event body after the HTTP request succeeds."""
    if status_code is not None and status_code != 200:
        return None
    response = getattr(error, "response", None)
    detail = response.get("Error") if isinstance(response, dict) else None
    if isinstance(detail, dict) and detail.get("Code") == "serviceUnavailableException":
        return {"reason": "overloaded"}
    return None


class BedrockProfile(ProviderProfile):
    """AWS Bedrock — no REST /v1/models endpoint; uses AWS SDK."""


bedrock = BedrockProfile(
    name="bedrock", aliases=("aws", "aws-bedrock", "amazon-bedrock", "amazon"), api_mode="bedrock_converse",
    env_vars=(),  # AWS SDK credentials — not env vars
    base_url="https://bedrock-runtime.us-east-1.amazonaws.com", auth_type="aws_sdk",
    classify_api_error=_classify_stream_error,
    models_dev_id="amazon-bedrock",
    supports_model_listing=False,  # listing goes through the AWS SDK, not a REST call
)

register_provider(bedrock)
