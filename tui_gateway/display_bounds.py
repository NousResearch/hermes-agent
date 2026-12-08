"""Display-only bounds. Never write these projections back to model history."""
import re

MAX_INLINE_IMAGE = 262144
MAX_MESSAGE_IMAGES = 1048576
WITHHELD_IMAGE = "[image preview withheld: display size limit; original preserved in session history]"
_DATA_IMAGE = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)


def bounded_display_text(text: str) -> str:
    """Withhold inline ``data:image`` URIs over the per-image cap or the message's remaining budget.

    Runs on one message's flattened display text, so the budget spans every image part. Originals stay in
    session storage; nothing is decoded, written or fetched. Resuming a session full of native-vision
    screenshots otherwise ships multi-megabyte strings to Desktop and can freeze the renderer.
    """
    budget = MAX_MESSAGE_IMAGES

    def keep_or_withhold(match: re.Match) -> str:
        nonlocal budget
        size = len(match[0])
        if size > MAX_INLINE_IMAGE or size > budget:
            return WITHHELD_IMAGE
        budget -= size
        return match[0]

    return _DATA_IMAGE.sub(keep_or_withhold, text)
