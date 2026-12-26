"""Native image history projection regression for #120083."""

import base64

from tui_gateway import server


def test_verified_native_image_history_reconciles_without_inline_payload(tmp_path):
    image = tmp_path / "sample shot.png"
    image.write_bytes(b"image bytes")
    url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    path = str(image)
    parts = [{"type": "image_url", "image_url": {"url": url}}]
    legacy = [{"type": "text", "text": f"Caption\n\n[Image attached at: {path}]"}, *parts,
              {"type": "text", "text": "<memory-context>private recall</memory-context>"}]
    current = [{"type": "text", "text": f"Caption\n@image:`{path}`"}, *parts]
    history = [{"role": "user", "content": legacy}, {"role": "assistant", "content": "Done"},
               {"role": "user", "content": current}]

    displayed = server._history_to_messages(history)
    assert displayed == [{"role": "user", "text": f"Caption\n\n@image:`{path}`"},
                         {"role": "assistant", "text": "Done"},
                         {"role": "user", "text": f"Caption\n@image:`{path}`"}]
    assert history[0]["content"] is legacy
    assert history[2]["content"] is current


def test_flattened_screenshot_placeholder_still_projects(tmp_path):
    """The store's text-only projection appends one `[screenshot]` per image part; those rows must project too."""
    image = tmp_path / "sample shot.png"
    image.write_bytes(b"image bytes")
    url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    path = str(image)
    parts = [{"type": "image_url", "image_url": {"url": url}}]
    legacy = [{"type": "text", "text": f"Caption\n\n[Image attached at: {path}]\n[screenshot]"}, *parts]
    current = [{"type": "text", "text": f"Caption\n@image:`{path}`\n[screenshot]"}, *parts]
    history = [{"role": "user", "content": legacy}, {"role": "user", "content": current}]

    displayed = server._history_to_messages(history)
    assert displayed == [{"role": "user", "text": f"Caption\n\n@image:`{path}`"},
                         {"role": "user", "text": f"Caption\n@image:`{path}`"}]


def test_screenshot_placeholder_without_image_part_stays_unprojected(tmp_path):
    """Text-only rows carry no inline payload to verify against, so they keep whatever was stored."""
    image = tmp_path / "shot.png"
    image.write_bytes(b"image bytes")
    row = {"role": "user", "content": [{"type": "text", "text": f"Caption\n@image:{image}\n[screenshot]"}]}
    assert server._history_to_messages([row])[0]["text"] == f"Caption\n@image:{image}\n[screenshot]"


def test_unavailable_or_mismatched_image_keeps_inline_payload(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"new bytes")
    url = "data:image/png;base64," + base64.b64encode(b"old bytes").decode()
    parts = [{"type": "text", "text": f"Caption\n@image:{image}"},
             {"type": "image_url", "image_url": {"url": url}}]
    row = {"role": "user", "content": parts}
    assert url in server._history_to_messages([row])[0]["text"]
    image.unlink()


def test_flattened_hint_row_projects_to_image_refs(tmp_path):
    """A row flattened by the text-only projection keeps the model-facing hint and no image part.

    The desktop renders ``@image:`` directives as thumbnails, so a hint whose file is still on disk
    lifts there instead of showing up as raw text in the bubble.
    """
    image = tmp_path / "shot.png"
    image.write_bytes(b"image bytes")
    row = {"role": "user", "content": f"Caption\n\n[Image attached at: {image}]\n[screenshot]"}

    assert server._history_to_messages([row])[0]["text"] == f"Caption\n\n@image:{image}"


def test_flattened_hint_row_with_missing_file_stays_text(tmp_path):
    """Nothing to render once the cached file is gone, so the hint text survives, not a broken ref."""
    gone = tmp_path / "gone.png"
    row = {"role": "user", "content": f"Caption\n\n[Image attached at: {gone}]"}

    assert server._history_to_messages([row])[0]["text"] == f"Caption\n\n[Image attached at: {gone}]"


def test_flattened_hint_projection_is_idempotent(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"image bytes")
    once = server._history_to_messages(
        [{"role": "user", "content": f"Caption\n\n[Image attached at: {image}]\n[screenshot]"}]
    )[0]["text"]
    twice = server._history_to_messages([{"role": "user", "content": once}])[0]["text"]

    assert once == twice == f"Caption\n\n@image:{image}"


def test_each_flattened_hint_projects(tmp_path):
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    content = f"Compare\n\n[Image attached at: {first}]\n[screenshot]\n[Image attached at: {second}]\n[screenshot]"

    assert server._history_to_messages([{"role": "user", "content": content}])[0]["text"] == (
        f"Compare\n\n@image:{first}\n@image:{second}"
    )
