"""``args``, ``env`` and ``headers`` values of an ``mcp_servers`` entry as the text a server receives.

YAML reads an unquoted ``8080``, ``true`` or ``2022-06-28`` as a number, a boolean or a date, while a command
line, an environment and an HTTP header hold only text.
"""

from datetime import date, datetime
from typing import Any


def config_text(value: Any) -> Any:
    """A number, boolean or date as text. Everything else comes back as it is: text is never touched, and a list,
    a mapping or a time of day (YAML drops how it was written) is still refused by the SDK or the HTTP client."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    return value


def configured_args(config: dict) -> Any:
    args = config.get("args") or []
    return [config_text(arg) for arg in args] if isinstance(args, list) else args


def configured_headers(config: dict) -> dict:
    """A header with no value (``X-Team:``) is not sent."""
    return {name: config_text(value) for name, value in (config.get("headers") or {}).items() if value is not None}
