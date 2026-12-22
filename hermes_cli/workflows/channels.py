"""Explicit outbound workflow steps, scoped to the workflow owner's messaging adapters."""

from pathlib import Path
import re

from agent.runtime_scope import bind_profile_scope

_NON_MESSAGING = {"local", "api_server", "webhook", "msgraph_webhook"}
_SINGLE_LINE = re.compile(r"[\x00-\x1f\x7f]")


def _configured() -> dict[str, str]:
    from gateway.config import load_gateway_config
    from gateway.outbound.send import prepare_send_message_platforms
    from gateway.platform_registry import platform_registry

    prepare_send_message_platforms()
    labels = {}
    for platform in load_gateway_config(strict=True).get_connected_platforms():
        name = platform.value
        if name not in _NON_MESSAGING:
            entry = platform_registry.get(name)
            labels[name] = entry.label if entry else name.replace("_", " ").title()
    return labels


def channel_catalog(home: Path) -> list[dict[str, str]]:
    """Only public identifiers and display names cross the editor boundary."""
    with bind_profile_scope(home):
        return [{"value": key, "label": label} for key, label in _configured().items()]


def _checked(platform: str, field: str, value: object) -> str:
    if field == "recipient" and type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Channel {field} must resolve to non-empty text")
    if field == "body":
        return value
    if _SINGLE_LINE.search(value):
        raise ValueError(f"Channel {field} must be a single line")
    value = value.strip()
    if field == "recipient":
        if platform == "sms" and not re.fullmatch(r"\+[1-9][0-9]{6,14}", value):
            raise ValueError("Use an international SMS number starting with +")
        if platform == "email" and not re.fullmatch(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", value
        ):
            raise ValueError("Enter one email address")
    return value


def validate(config: dict) -> None:
    """A binding is either literal text or exactly one path, never an expression."""
    platform = config.get("platform")
    if not isinstance(platform, str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9_-]{0,63}", platform
    ):
        raise ValueError("Choose a channel")
    if "subject" in config and platform != "email":
        raise ValueError("Only email accepts a subject")
    for field in ("recipient", "body", "subject"):
        if field == "subject" and field not in config:
            continue
        value = config.get(field)
        if isinstance(value, dict):
            path = value.get("path")
            if (
                set(value) != {"path"}
                or not isinstance(path, str)
                or not re.fullmatch(
                    r"(?:payload|(?:inputs|outputs)\.[^.]+)(?:\.[^.]+)*", path
                )
            ):
                raise ValueError(f"Invalid channel {field} data path")
        else:
            _checked(platform, field, value)


def execute(home: Path, config: dict, data: dict, *, test: bool) -> dict:
    """Validate the selected live inputs on tests too, without invoking a sender."""
    from gateway.outbound.send import send_text
    from .graph import path_value

    platform = config["platform"]

    def resolve(field):
        value = config[field]
        if isinstance(value, dict):
            value = path_value(value["path"], data)
        return _checked(platform, field, value)

    recipient = resolve("recipient")
    body = resolve("body")
    subject = resolve("subject") if "subject" in config else None
    with bind_profile_scope(home):
        if platform not in _configured():
            raise ValueError("Channel is unavailable for this workflow profile")
        if not test and not send_text(platform, recipient, body, subject=subject):
            raise RuntimeError(
                "Channel delivery was not confirmed. Check the destination before retrying."
            )
    return {"platform": platform, "sent": not test}
