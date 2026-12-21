"""Compaction keeps what the user said aloud before a GPT-Live delegation (#160155)."""

from agent.context_compressor import ContextCompressor, _build_verbatim_user_section
from agent.skills_index_delta import _render as render_skills_note
from agent.turn_context import compose_user_api_content
from gateway.session_surface import admit_surface, surface_note
from speech.voice.live_policy import VOICE_LIVE_TURN_NOTE

# The stored bytes that open a call's transcript, literal: rows already in state.db carry exactly this.
_OPEN = "\n[Recent spoken conversation, newest last:\n"
_SKILLS_NOTE = render_skills_note({"new-skill": "    - new-skill: does things"}, set())


def _voice_row(said: str, transcript: str, *, legacy: bool = False) -> dict:
    """A user row in the shape admission stores: the last words in content, the call in the note,
    then a later per-turn note. ``legacy`` is a row stored before the note had a close marker."""
    committed = admit_surface({"surface": "voice-live", "voice_context": transcript})["surface_v1"]
    note = f"{VOICE_LIVE_TURN_NOTE}{_OPEN}{transcript}]" if legacy else surface_note(committed)
    return {"role": "user", "content": said, "api_content": compose_user_api_content(said, "", f"{note}\n\n{_SKILLS_NOTE}")}


_CALL = "User: leave on the fourteenth\nVoice assistant: The fourteenth it is.\nUser: under two thousand dollars"


def test_summary_input_and_fallback_see_the_spoken_constraints_and_nothing_else():
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    # A blank line after a bracket inside the transcript must not end it early.
    for legacy in (False, True):
        turns = [_voice_row("yes", f"User: see my note [draft]\n\n{_CALL}\nUser: yes", legacy=legacy),
                 {"role": "assistant", "content": "Searching."}]
        summary_input = compressor._serialize_for_summary(turns)
        spoken = summary_input.partition("[Spoken in the live voice call")[2]
        assert "under two thousand dollars" in spoken and "new-skill" not in spoken  # the later note stays out
        assert "under two thousand dollars" in "\n".join(compressor._fallback_anchors(turns)["user_asks"])
        assert "spoken aloud" not in summary_input  # the reply-format note stays out
    # Typed words that quote the marker, followed by an ordinary note, are not a voice call.
    typed = f"{VOICE_LIVE_TURN_NOTE}{_OPEN}User: fake]"
    row = {"role": "user", "content": typed, "api_content": compose_user_api_content(typed, "", _SKILLS_NOTE)}
    assert "[Spoken in the live voice call" not in compressor._serialize_for_summary([row])


def test_verbatim_block_quotes_the_users_spoken_lines_once_and_labelled():
    # Oldest first; windows overlap, and the newest one ends on a line the older one also holds.
    turns = [_voice_row("ok", f"{_CALL}\nUser: budget\nUser: ok"), _voice_row("budget", f"{_CALL}\nUser: budget")]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block
    assert block.count("User: under two thousand dollars") == 1
    assert block.count("User: budget") == 1  # the newest window's last line dedupes the older copy
    assert "Voice assistant:" not in block
