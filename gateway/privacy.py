"""Gateway privacy options for model-facing sender labels."""


def name_redaction_options(config: dict) -> dict[str, bool]:
    """Omit the new keyword by default for gateways still holding older renderers."""
    privacy = config.get("privacy")
    return {"redact_names": True} if isinstance(privacy, dict) and privacy.get("redact_names", False) else {}
