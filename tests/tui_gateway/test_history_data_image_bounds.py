"""History display projection bounds oversized inline ``data:image`` payloads; stored rows stay intact."""

import base64
import copy

from tui_gateway import server
from tui_gateway.display_bounds import MAX_INLINE_IMAGE, MAX_MESSAGE_IMAGES, WITHHELD_IMAGE

PREFIX = "data:image/png;base64,"


def uri(size: int, fill: str = "A") -> str:
    return PREFIX + fill * (size - len(PREFIX))


def shown(content, **kw) -> str:
    return server._history_to_messages([{"role": "user", "content": content}], **kw)[0]["text"]


def test_inline_images_are_capped_per_image_and_per_message_without_mutating_history():
    at_cap, over = uri(MAX_INLINE_IMAGE), uri(MAX_INLINE_IMAGE + 1)
    parts = [{"type": "text", "text": "caption"}, {"type": "image_url", "image_url": {"url": over}},
             *({"type": "image_url", "image_url": {"url": at_cap}} for _ in range(MAX_MESSAGE_IMAGES // MAX_INLINE_IMAGE + 1)),
             {"type": "image_url", "image_url": "https://example.com/a.png"}, {"type": "image_url", "image_url": {"url": uri(64, "B")}}]
    stored = copy.deepcopy(parts)
    text = shown(parts)
    assert text.startswith("caption") and over not in text and "https://example.com/a.png" in text
    assert text.count(at_cap) == MAX_MESSAGE_IMAGES // MAX_INLINE_IMAGE  # the budget holds the rest back
    assert text.count(WITHHELD_IMAGE) == 3 and uri(64, "B") not in text  # over-cap, over-budget, and after budget
    assert parts == stored
    assert shown(parts, image_urls=False).count("[image]") == len(parts) - 1


def test_string_content_bounds_embedded_data_uris():
    small, over = uri(64), uri(MAX_INLINE_IMAGE + 1)
    assert shown(f"see {small} done") == f"see {small} done"
    assert shown(f"see {over} done") == f"see {WITHHELD_IMAGE} done"


def test_verified_native_image_still_projects_as_ref_when_over_cap(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\0" * MAX_INLINE_IMAGE)
    url = PREFIX + base64.b64encode(image.read_bytes()).decode()
    parts = [{"type": "text", "text": f"Caption\n@image:{image}"}, {"type": "image_url", "image_url": {"url": url}}]
    assert shown(parts) == f"Caption\n@image:{image}"
