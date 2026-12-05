"""Image-tag patterns for response parsing, split out of ``base.py``."""

from __future__ import annotations

import re

MD_IMAGE_TAG_PATTERN = r'!\[([^\]]*)\]\((https?://[^\s\)]+)\)'
HTML_IMAGE_TAG_PATTERN = r'<img\s+src=["\']?(https?://[^\s"\'<>]+)["\']?\s*/?>\s*(?:</img>)?'
# An image URL led by the picture emoji. A plain URL in prose stays text: the queued-delivery path
# (and anyone quoting a link) relies on a bare link not being turned into an attachment.
STANDALONE_IMAGE_PATTERN = r'(?:🖼️\s*)(https?://[^\s<>]+\.(?:png|jpg|jpeg|webp|gif)(?:\?[^\s<>]*)?)'


def standalone_image_urls(content: str, existing: list[tuple[str, str]]) -> list[str]:
    """Bare image URLs in *content* that *existing* (url, alt) pairs do not already hold."""
    seen = {url for url, _alt in existing}
    found: list[str] = []
    for match in re.finditer(STANDALONE_IMAGE_PATTERN, content, re.IGNORECASE):
        url = match.group(1)
        if url not in seen:
            seen.add(url)
            found.append(url)
    return found
