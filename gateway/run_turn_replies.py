"""User-facing reply copy for gateway turns."""

from agent.i18n import t


def _unexpected_silence_reply() -> str:
    """Reply when the model returned only a silence marker for a message that needed an answer."""
    return t("gateway.errors.unexpected_silence")
