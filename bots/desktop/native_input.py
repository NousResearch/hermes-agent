"""Small, bounded viewer input vocabulary; coordinates come from the captured window image."""
import math


def native_point(message: dict, image_size) -> tuple[int, int]:
    if not image_size:
        raise ValueError("Window geometry is unavailable; refresh before pointing")
    x, y = message.get("x"), message.get("y")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or not 0 <= v <= 1 for v in (x, y)):
        raise ValueError("Pointer coordinates must be normalized to the captured window")
    return round(x * (image_size[0] - 1)), round(y * (image_size[1] - 1))


def perform_input(backend, message: dict, image_size, bounds=None, elements=()):
    # Viewer input must never interrupt the person using the Mac. Unsupported actions fail visibly.
    delivery = {"delivery_mode": "background", "bring_to_front": False}
    kind = message.get("type")
    if kind == "click":
        x, y = native_point(message, image_size)
        button = message.get("button", "left")
        if button not in ("left", "middle", "right"):
            raise ValueError("Invalid mouse button")
        # Finder's background adapter resolves one exact folder and verifies the result.
        if message.get("double") is True and button == "left" and getattr(backend, "_last_app", "") == "Finder":
            return backend.click(x=x, y=y, button=button, click_count=2, **delivery)
        # Prefer exact accessibility actions on controls that support them.
        if message.get("double") is True and button == "left" and bounds:
            gx, gy = bounds[0] + message["x"] * bounds[2], bounds[1] + message["y"] * bounds[3]
            hits = [e for e in elements if e.role not in ("AXWindow", "AXGroup", "AXScrollArea", "AXSplitGroup")
                    and e.bounds[2] > 0 and e.bounds[3] > 0
                    and e.bounds[0] <= gx < e.bounds[0] + e.bounds[2]
                    and e.bounds[1] <= gy < e.bounds[1] + e.bounds[3]]
            if hits:
                hit = min(hits, key=lambda e: e.bounds[2] * e.bounds[3])
                return backend.click(element=hit.index, button=button, click_count=2 if message.get("double") is True else 1, **delivery)
        return backend.click(x=x, y=y, button=button, click_count=2 if message.get("double") is True else 1, **delivery)
    if kind == "scroll":
        direction = message.get("direction")
        if direction not in ("up", "down", "left", "right"):
            raise ValueError("Invalid scroll direction")
        amount = message.get("amount", 3)
        if isinstance(amount, bool) or not isinstance(amount, int) or not 1 <= amount <= 30:
            raise ValueError("Scroll amount must be between 1 and 30")
        return backend.scroll(direction=direction, amount=amount, x=image_size[0] // 2, y=image_size[1] // 2, **delivery)
    if kind == "key":
        key = message.get("key")
        if not isinstance(key, str) or not 1 <= len(key) <= 80:
            raise ValueError("Invalid key chord")
        return backend.key(key, **delivery)
    if kind == "text":
        text = message.get("text")
        if not isinstance(text, str) or len(text) > 16384:
            raise ValueError("Text must be at most 16,384 characters")
        return backend.type_text(text, **delivery)
    raise ValueError("Unknown native screen message")
