"""Secret masking for the failure text kept in the runtime status."""

from typing import Any


def masked_error_text(value: Any) -> Any:
    """*value* with credentials masked; None and other non-text pass through.

    Connect errors quote the request they failed on (a bot token in the URL path, a proxy login), and
    the status file outlives the process and feeds ``hermes gateway status``, the dashboard and Desktop.
    Phone numbers stay: Signal and WhatsApp messages name the account the operator has to fix.
    """
    if not isinstance(value, str) or not value:
        return value
    from agent.redact import redact_for_egress  # lazy: CLI commands that only read the status skip the redactor
    return redact_for_egress(value, urls=True, keep_phone_numbers=True)


def mask_saved_errors(record: Any) -> Any:
    """A status record read back from disk with its error texts masked: an older version wrote them raw,
    and entries of platforms that do not report again are carried over into every later write."""
    if not isinstance(record, dict):
        return record
    platforms = record.get("platforms")
    entries = platforms.values() if isinstance(platforms, dict) else ()
    for entry, key in ((record, "exit_reason"), *((entry, "error_message") for entry in entries)):
        if isinstance(entry, dict) and entry.get(key):
            entry[key] = masked_error_text(entry[key])
    return record
