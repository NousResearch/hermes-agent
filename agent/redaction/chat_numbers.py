"""Phone numbers of WhatsApp and Signal chats in log lines.

There the number is the chat id, so a session key (``agent:main:whatsapp:dm:<number>``) and a
WhatsApp address (``<number>@s.whatsapp.net``) carry it without the ``+`` the E.164 pass looks for.
Only these two forms count: bare digits elsewhere are timestamps, message ids and ids of other platforms.
"""

import re
from collections.abc import Callable

# The ids of a WhatsApp or Signal session key, up to a blank, quote, bracket or list separator.
_KEY_IDS_RE = re.compile(
    r"(?<=\bagent:)([a-z0-9_~-]{1,65}:(?:whatsapp(?:_cloud)?|signal):[a-z_]+)(:[^\s\"'`,;|<>()\[\]{}\\]+)")
# A number fills its slot of the key. The exception is an old group id, which starts with the number
# of the person who made the group: ``<number>-<time>@g.us``. A UUID's first digits stay.
_NUMBER_SLOT_RE = re.compile(r"(?<=:)(\d{7,15})(?:(?![\w-])|(?=-\d+@g\.us))")
# ``<number>:<device>@`` is the same person on a linked device.
_ADDRESS_RE = re.compile(r"(\d{7,15})(?=(?::\d{1,5})?@s\.whatsapp\.net)")


def mask_chat_numbers(text: str, mask: Callable[[re.Match], str]) -> str:
    """Apply ``mask`` (group 1 is the number) to each chat number in log-bound ``text``."""
    if ":whatsapp" in text or ":signal:" in text:
        text = _KEY_IDS_RE.sub(lambda m: m.group(1) + _NUMBER_SLOT_RE.sub(mask, m.group(2)), text)
    if "@s.whatsapp.net" in text:
        text = _ADDRESS_RE.sub(mask, text)
    return text
