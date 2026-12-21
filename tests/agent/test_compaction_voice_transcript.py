"""Compaction keeps what the user said aloud before a GPT-Live delegation (#160155)."""

import random

from agent.context_compressor import ContextCompressor, _build_verbatim_user_section
from agent.memory_context import build_memory_context_block
from agent.skills_index_delta import _render as render_skills_note
from agent.turn_context import compose_user_api_content
from gateway.session_surface import admit_surface, surface_note
from speech.voice.live_policy import VOICE_LIVE_TURN_NOTE

_SKILLS_NOTE = render_skills_note({"new-skill": "    - new-skill: does things"}, set())
_MEMORY = build_memory_context_block("User: memory entry")
# agent/lsp/check.py::_queue_late_verdict's note: plain text, no brackets.
_LSP_NOTE = ("LSP diagnostics introduced by your earlier edit of a.py (the language server answered after "
             "that tool result returned):\nE1 bad]")
# A row already in state.db, written before the close marker: it stays content-only.
_LEGACY_NOTE = VOICE_LIVE_TURN_NOTE + "\n[Recent spoken conversation, newest last:\nUser: legacy words]"


def _note(transcript: str) -> str:
    return surface_note(admit_surface({"surface": "voice-live", "voice_context": transcript})["surface_v1"])


def _voice_row(said: str, transcript: str) -> dict:
    """A managed user row: the last words in content, the call in the note, then a later note."""
    api_content = compose_user_api_content(said, "", f"{_note(transcript)}\n\n{_SKILLS_NOTE}")
    return {"role": "user", "content": said, "api_content": api_content}


_CALL = "User: leave on the fourteenth\nVoice assistant: The fourteenth it is.\nUser: under two thousand dollars"


def test_compaction_reads_exactly_the_written_spoken_block():
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    turns = [_voice_row("yes", f"User: see my note [draft]\n\n{_CALL}\nUser: yes"), {"role": "assistant", "content": "Searching."}]
    summary_input = compressor._serialize_for_summary(turns)
    assert "under two thousand dollars" in summary_input.partition("[Spoken in the live voice call")[2]
    assert "new-skill" not in summary_input and "spoken aloud" not in summary_input
    assert "under two thousand dollars" in "\n".join(compressor._fallback_anchors(turns)["user_asks"])
    legacy = {"role": "user", "content": "yes", "api_content": compose_user_api_content("yes", "", _LEGACY_NOTE)}
    assert compressor._serialize_for_summary([legacy]) == "[USER]: yes"

    # Property: over random typed words and neighbouring notes, the parse is the written block or "".
    from session_rules.turns import voice_live_transcript
    rng = random.Random(160155)
    pieces = ["yes", "[Note", "[Note: this message is a delegation from a live spoken conversation.", "]", "[",
              "\n\n", "\n[Recent spoken conversation, newest last:\n", "\n(end of spoken conversation)]",
              "User: typed", "buy apples"]
    for _ in range(500):
        typed = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 6)))
        spoken = "\n".join(f"User: line {rng.randint(0, 9)} {rng.choice(pieces[:5] + pieces[8:])}"
                           for _ in range(rng.randint(1, 3))).strip()
        written = _note(spoken)
        voice = rng.choice([written, _LEGACY_NOTE, ""])
        after = rng.choice(["", _MEMORY, _SKILLS_NOTE, _LSP_NOTE])
        if rng.random() < 0.5:  # managed: memory, then the notes, follow the prompt
            notes = "\n\n".join(p for p in (rng.choice(["", _MEMORY]), voice, after) if p)
            api_content = compose_user_api_content(typed, "", notes) or typed
            expected = spoken if voice == written else ""
        else:  # an older gateway put the notes first; a later injection leaves no clean boundary
            live = f"{voice}\n\n{typed}" if voice else typed
            api_content = compose_user_api_content(live, "", after) or live
            expected = spoken if voice == written and not after else ""
        parsed = voice_live_transcript(typed, api_content)
        assert parsed == expected, (typed, api_content)
        assert not any(text in parsed for text in ("memory entry", "new-skill", "LSP diagnostics", "legacy words"))


def test_verbatim_block_quotes_the_users_spoken_lines_once_and_labelled():
    # Oldest first; windows overlap, and the newest one ends on a line the older one also holds.
    turns = [_voice_row("ok", f"{_CALL}\nUser: budget\nUser: ok"), _voice_row("budget", f"{_CALL}\nUser: budget")]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block
    assert block.count("User: under two thousand dollars") == 1
    assert block.count("User: budget") == 1  # the newest window's last line dedupes the older copy
    assert "Voice assistant:" not in block
