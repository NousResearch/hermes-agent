"""Picture tags in a reply: which ones the gateway turns into attachments.

``seen`` holds the tag grammar ``extract_images`` reads and the rule that a picture is fetched
only when the session has already seen its address; any other picture is delivered as that
address in code formatting.
"""

from gateway.reply_images.seen import (
    HTML_IMAGE_TAG_PATTERN, IMAGE_URL_MARKERS, MD_IMAGE_TAG_PATTERN, seen_addresses, send_addresses,
    session_seen, split_pictures, tag_addresses, unseen_as_text)

__all__ = [
    "HTML_IMAGE_TAG_PATTERN", "IMAGE_URL_MARKERS", "MD_IMAGE_TAG_PATTERN", "seen_addresses",
    "send_addresses", "session_seen", "split_pictures", "tag_addresses", "unseen_as_text",
]
