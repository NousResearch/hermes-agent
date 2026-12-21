"""Compaction keeps what the user said aloud before a GPT-Live delegation (#160155)."""

from agent.context_compressor import ContextCompressor, _build_verbatim_user_section
from agent.turn_context import compose_user_api_content
from gateway.session_surface import admit_surface, surface_note


def _voice_row(said: str, transcript: str) -> dict:
    """A user row in the shape admission stores: the last words in content, the call in the note."""
    committed = admit_surface({"surface": "voice-live", "voice_context": transcript})["surface_v1"]
    return {"role": "user", "content": said, "api_content": compose_user_api_content(said, "", surface_note(committed))}


_CALL = "User: leave on the fourteenth\nVoice assistant: The fourteenth it is.\nUser: under two thousand dollars"


def test_summary_input_and_fallback_see_the_spoken_constraints():
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    # A blank line after a bracket inside the transcript must not end it early.
    turns = [_voice_row("yes", f"User: see my note [draft]\n\n{_CALL}\nUser: yes"), {"role": "assistant", "content": "Searching."}]

    assert "under two thousand dollars" in compressor._serialize_for_summary(turns)
    assert "under two thousand dollars" in "\n".join(compressor._fallback_anchors(turns)["user_asks"])
    assert "spoken aloud" not in compressor._serialize_for_summary(turns)  # the reply-format note stays out


def test_verbatim_block_quotes_the_users_spoken_lines_once_and_labelled():
    turns = [_voice_row("yes", f"{_CALL}\nUser: yes"), _voice_row("go", f"{_CALL}\nUser: yes\nUser: go")]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block
    assert block.count("User: under two thousand dollars") == 1
    assert "Voice assistant:" not in block
