"""History display projection bounds oversized inline ``data:image`` payloads; stored rows stay intact."""

import base64
import copy
import time

from session_rules.turns import (
    PRE_LLM_BLOCK_WITHHELD_PROMPT,
    STEER_DISPLAY_KIND,
    STEER_MARKER_CLOSE,
    STEER_MARKER_OPEN,
)
from tui_gateway import server
from tui_gateway.display_bounds import MAX_INLINE_IMAGE, MAX_MESSAGE_IMAGES, WITHHELD_IMAGE, bounded_display_text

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
    assert shown(f"check {over} now") == f"check {WITHHELD_IMAGE} now"


def test_verified_native_image_still_projects_as_ref_when_over_cap(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\0" * MAX_INLINE_IMAGE)
    url = PREFIX + base64.b64encode(image.read_bytes()).decode()
    over = uri(MAX_INLINE_IMAGE + 1)
    parts = [{"type": "text", "text": f"Caption {over}\n@image:{image}"}, {"type": "image_url", "image_url": {"url": url}}]
    assert shown(parts) == f"Caption {WITHHELD_IMAGE}\n@image:{image}"


def test_steer_withheld_prompt_and_display_metadata_are_bounded_without_mutating_rows():
    over = uri(MAX_INLINE_IMAGE + 1)

    def steer_wrap(body: str) -> str:
        return f"{STEER_MARKER_OPEN}\n{body}\n{STEER_MARKER_CLOSE}"

    rows = [
        {"role": "user", "content": steer_wrap(f"steer {over} now"), "display_kind": STEER_DISPLAY_KIND},
        {"role": "user", "content": "turn prompt", "api_content": steer_wrap(f"sidecar {over} ok"),
         "display_kind": STEER_DISPLAY_KIND},
        {"role": "user", "content": PRE_LLM_BLOCK_WITHHELD_PROMPT,
         "display_metadata": {"withheld_prompt": f"blocked {over} end", "typed_ask": f"typed {over} end", "tag": "keep"}},
    ]
    stored = copy.deepcopy(rows)
    projected = server._history_to_messages(rows)
    assert [m["text"] for m in projected] == [
        f"steer {WITHHELD_IMAGE} now",
        f"sidecar {WITHHELD_IMAGE} ok",
        f"blocked {WITHHELD_IMAGE} end",
    ]
    assert projected[2]["display_metadata"] == {
        "withheld_prompt": f"blocked {WITHHELD_IMAGE} end",
        "typed_ask": f"typed {WITHHELD_IMAGE} end",
        "tag": "keep",
    }
    assert rows == stored


def test_line_wrapped_base64_is_bounded_linear_time_without_swallowing_prose():
    small, over = uri(64), uri(MAX_INLINE_IMAGE + 1)
    body_5m = "A" * (5 * 1024 * 1024)
    wrapped_lf = PREFIX + "\n".join(body_5m[i:i + 76] for i in range(0, len(body_5m), 76))
    wrapped_crlf = PREFIX + "\r\n".join(body_5m[i:i + 76] for i in range(0, len(body_5m), 76))
    wrapped_space = PREFIX + " ".join(["A" * 76] * 4000)
    assert bounded_display_text(f"see {small}\nhello world") == f"see {small}\nhello world"
    assert bounded_display_text(f"see {over}\nhello world") == f"see {WITHHELD_IMAGE}\nhello world"
    assert bounded_display_text(f"see {over}\nDone") == f"see {WITHHELD_IMAGE}\nDone"
    assert bounded_display_text(f"pre\n{wrapped_lf}\nhello world") == f"pre\n{WITHHELD_IMAGE}\nhello world"
    assert bounded_display_text(wrapped_crlf) == WITHHELD_IMAGE
    assert bounded_display_text(f"{wrapped_space} now") == f"{WITHHELD_IMAGE} now"

    # Linear-time ReDoS check on 5 MB adversarial inputs (wrapped + non-terminating spaces/lines).
    t0 = time.monotonic()
    assert bounded_display_text(wrapped_lf) == WITHHELD_IMAGE
    assert bounded_display_text(PREFIX + "A" + " " * (5 * 1024 * 1024) + "!").endswith("!")
    assert bounded_display_text(PREFIX + "A\n" + "B" * (5 * 1024 * 1024) + "!").endswith("!")
    assert time.monotonic() - t0 < 2.0
