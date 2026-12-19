"""Emoji outside the pictograph blocks are not spoken."""

from speech.synthesis.text_normalize import prepare_spoken_text


def test_prepare_spoken_text_drops_emoji_outside_the_pictograph_blocks():
    # Voices named these ("stopwatch", "star", "upwards black arrow").
    spoken = prepare_spoken_text("⏱️ Request timed out. ⭐ Starred. ⬆ Up. ▶ Play.")
    assert spoken == "Request timed out. Starred. Up. Play."
    # emoji punctuation keeps the sentence end; math in the same Unicode blocks stays
    assert prepare_spoken_text("Done‼ Next⁉") == "Done! Next?"
    assert "⌈x⌉" in prepare_spoken_text("Round up: ⌈x⌉")
