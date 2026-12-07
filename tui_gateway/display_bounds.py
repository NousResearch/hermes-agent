"""Display-only bounds. Never write these projections back to model history."""
import re

MAX_TEXT = 262144
MAX_INLINE_IMAGE = 262144
MAX_MESSAGE_IMAGES = 1048576
_DATA_IMAGE = re.compile(r'data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+', re.IGNORECASE)


def bounded_display_text(text: str) -> str:
    """Skip oversized inline attachments before wire serialization; retain captions.

    Originals remain in session storage. No decoding, file writes or URL fetching.
    The placeholder is explicit rather than pretending an attachment was deleted.
    """
    image_budget = MAX_MESSAGE_IMAGES
    pieces = []
    cursor = 0
    text_budget = MAX_TEXT
    truncated = False
    for match in _DATA_IMAGE.finditer(text):
        segment_length = match.start() - cursor
        pieces.append(text[cursor:cursor + min(segment_length, text_budget)])
        truncated |= segment_length > text_budget
        text_budget = max(0, text_budget - segment_length)
        size = match.end() - match.start()
        if size <= MAX_INLINE_IMAGE and size <= image_budget:
            pieces.append(match.group())
            image_budget -= size
        else:
            pieces.append('[image preview withheld: display size limit; original preserved in session history]')
        cursor = match.end()
    segment = text[cursor:cursor + text_budget]
    pieces.append(segment)
    truncated |= len(text) - cursor > text_budget
    if truncated:
        pieces.append('\n[display text truncated; original preserved in session history]')
    return ''.join(pieces)


def display_content(content):
    """Project structured native-vision parts before flattening allocates huge copies."""
    if isinstance(content, str):
        return bounded_display_text(content)
    if isinstance(content, list):
        return [display_content(part) for part in content]
    if not isinstance(content, dict):
        return content
    result = dict(content)
    for key in ('text', 'content', 'image_url', 'url'):
        if key in result:
            result[key] = display_content(result[key])
    return result
