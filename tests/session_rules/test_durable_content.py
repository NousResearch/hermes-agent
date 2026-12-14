"""Saved-history projection of multimodal user content (``session_rules.turns.durable_content``).

Regression for #168365: the saved row dropped an audio clip without a trace, so a resumed session
read the turn as if no clip had been sent.
"""

from session_rules.turns import durable_content


def test_saved_history_marks_the_audio_clip_it_does_not_keep():
    content = [
        {"type": "text", "text": "Describe this."},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    assert durable_content(content) == "Describe this.\n[audio omitted: not kept in saved history]\n[screenshot]"
