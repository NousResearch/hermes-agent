"""Native image history projection regression for #120083."""

import base64

import pytest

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
    assert url in server._history_to_messages([row])[0]["text"]


@pytest.mark.parametrize("taken", ["by the running turn", "as the next prompt"])
def test_a_steer_reads_as_the_words_and_image_everywhere_but_the_model(tmp_path, taken):
    """The gateway's own id says a steer came with images. Every reader then shows the ``@image:`` ref an
    ordinary turn has; the same note pasted into a text steer stays the user's words."""
    from agent.prompt_builder import steer_user_row
    from gateway.session_busy_controls import steer_media_text
    from hermes_cli.session_export import iter_user_prompt_records
    from hermes_cli.web_routers.sessions import _project_for_display
    from hermes_state import SessionDB
    from session_rules.steer_media import steer_submission_id
    from session_rules.turns import typed_prompt_content

    path = "/home/u/native inputs/shot.png"
    note = steer_media_text("match this palette", [path], ["image/png"])
    with SessionDB(tmp_path / "state.db") as db:
        def read(images):
            sid = db.create_session(f"s-{images}", source="desktop")
            row = steer_user_row(note) if taken == "by the running turn" else {"role": "user", "content": note}
            db.append_message(sid, **row, display_metadata={"submission_id": steer_submission_id(images=images)})
            [stored] = db.get_messages(sid)
            assert note in stored["content"]  # what the model reads
            hit = next(hit for hit in db.search_messages("palette") if hit["session_id"] == sid)
            db.append_message(sid, role="assistant", content="ok")
            return [
                server._history_to_messages(db.get_messages_as_conversation(sid))[0]["text"],
                _project_for_display([stored])[0].get("display_content", stored["content"]),
                typed_prompt_content(stored["content"], stored),  # /undo, /retry
                next(iter_user_prompt_records([{"id": sid, "messages": [stored]}]))["text"],
            ], hit["snippet"]

        texts, snippet = read(images=True)
        assert texts == [f"match this palette\n@image:`{path}`"] * 4
        assert snippet.startswith("match this >>>palette<<<") and "vision_analyze" not in snippet
        assert read(images=False)[0] == [note] * 4
