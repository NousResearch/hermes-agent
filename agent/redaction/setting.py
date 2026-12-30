"""How a ``HERMES_REDACT_SECRETS`` / ``security.redact_secrets`` value is read."""

from __future__ import annotations


def redaction_flag(raw: object) -> str | None:
    """*raw* as a lower-case word, None when it says nothing: a bare ``HERMES_REDACT_SECRETS=`` line in a
    .env or compose file is a setting left empty, not a decision to turn redaction off."""
    return (str(raw).strip().lower() or None) if raw is not None else None


def redaction_flag_enabled(raw: object) -> bool:
    """Whether *raw* leaves redaction on. Unset or blank is the secure default (#17691)."""
    return (redaction_flag(raw) or "true") in {"1", "true", "yes", "on"}
