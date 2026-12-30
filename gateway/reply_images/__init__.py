"""Picture tags in a reply: which ones the gateway turns into attachments.

``seen`` holds the tag grammar ``extract_images`` reads and the rule that a picture is fetched
only when the session has already seen its address; any other picture is delivered as that
address in code formatting. ``history`` reads the stored rows that rule is checked against.
"""

from gateway.reply_images.history import every_stored_row
from gateway.reply_images.seen import (
    HTML_IMAGE_TAG_PATTERN, IMAGE_URL_MARKERS, MD_IMAGE_TAG_PATTERN, seen_addresses, send_addresses,
    session_seen, sort_pictures, split_pictures, tag_addresses)

__all__ = [
    "HTML_IMAGE_TAG_PATTERN", "IMAGE_URL_MARKERS", "MD_IMAGE_TAG_PATTERN", "every_stored_row",
    "seen_addresses", "send_addresses", "session_seen", "sort_pictures", "split_pictures", "tag_addresses",
]
