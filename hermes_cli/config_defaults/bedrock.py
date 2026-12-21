"""AWS Bedrock defaults (`model.provider: bedrock`).

Moved out of `config_defaults.py` to offset that module's length cap; the values
are unchanged.
"""
BEDROCK_DEFAULTS = {
    "region": "",  # empty = AWS_REGION env var → us-east-1
    "discovery": {
        "enabled": True,           # auto-discover models via ListFoundationModels
        "provider_filter": [],     # restrict to these providers, e.g. ["anthropic", "amazon"]
        "refresh_interval": 3600,  # cache discovery results (seconds)
    },
    # Bedrock Guardrails: create one in the console, then set ID and version.
    # https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html
    "guardrail": {
        "guardrail_identifier": "",  # e.g. "abc123def456"
        "guardrail_version": "",     # e.g. "1" or "DRAFT"
        "stream_processing_mode": "async",  # "sync" | "async"
        "trace": "disabled",         # "enabled" | "disabled" | "enabled_full"
    },
}
