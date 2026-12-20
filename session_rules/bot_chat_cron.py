"""Shared wire format for cron output admitted as an internal Bot Chat turn."""

from session_rules.display_kinds import INTERNAL_NOTIFICATION_DISPLAY_KIND

CRON_BRIEF_DISPLAY_KIND = "cron_brief"

_PREFIX = '[Cronjob "'
_HEADER_END = (
    '" output — scheduled job, not the user. Review it, act on anything that needs action, '
    'and summarize for the chat.]\n\n'
)


def wrap_cron_brief(job_name: str, content: str) -> str:
    return f"{_PREFIX}{job_name}{_HEADER_END}{content}"


def cron_brief_body(content: object) -> str | None:
    if isinstance(content, str) and content.startswith(_PREFIX):
        _, separator, body = content[len(_PREFIX):].partition(_HEADER_END)
        if separator:
            return body
    return None


def project_cron_brief(message: dict) -> dict:
    """Present a cron brief as bot speech in a client copy of the input row."""
    if message.get("role") != "user" or message.get("display_kind") != INTERNAL_NOTIFICATION_DISPLAY_KIND:
        return message
    body = cron_brief_body(message.get("content"))
    if body is None:
        return message
    projected = {**message, "role": "assistant", "content": body, "display_kind": CRON_BRIEF_DISPLAY_KIND}
    if delivery_id := message.get("platform_message_id") or message.get("message_id"):
        projected["platform_message_id"] = delivery_id
    return projected
