"""``typed_text`` against what the real builders send: a command comes back, the user's own words stay."""

from pathlib import Path

import pytest

from agent.skill_commands import _build_skill_message, _scaffold_header
from session_rules.typed_ask import typed_text

NOTE = ('[IMPORTANT: The user has invoked the "obsidian" skill, indicating they want you to follow its instructions. '
        "The full skill content is loaded below.]")
ASK = "check notes\nthen summarize"


def _skill(instruction="", note=NOTE):
    return _build_skill_message({"content": "# Notes\nSKILL BODY"}, Path("/skills/obsidian"), note,
                                user_instruction=instruction)


SENT = _skill(ASK)
AUTO = _skill(note='[IMPORTANT: The "team" skill is auto-loaded. Follow its instructions for this session.]') + "\n\n"
IMAGE = "[The user sent an image. Description: a cat. image_url: /pics/cat.png]\n\n"
STACKED = _scaffold_header('"/a /b" stacked skill bundle', ["a", "b"], user_instruction=ASK) + "\n\n[Loaded as part of the x"
PLUGIN = _skill(ASK, NOTE.replace('"obsidian"', '"myplug:review"'))
BUNDLE = _scaffold_header('"Review Docs" skill bundle', ["a", "b"], user_instruction=ASK) + "\n\n[Loaded as part of the x"


@pytest.mark.parametrize("sent, typed", [
    (SENT, f"/obsidian {ASK}"),
    (_skill(), "/obsidian"),
    (AUTO + SENT, f"/obsidian {ASK}"),
    (AUTO + "plain words", "plain words"),
    (IMAGE + SENT, f"/obsidian {ASK}"),
    (BUNDLE, f"/review-docs {ASK}"),
    (STACKED, f"/a /b {ASK}"),
    (AUTO + STACKED, f"/a /b {ASK}"),
    (PLUGIN, f"/myplug:review {ASK}"),
    (AUTO, ""),
    # The user's own text, however it starts.
    ('[IMPORTANT: The user has invoked the "obsidian" skill…]\nWhy does this appear in my chat?', None),
    (NOTE + "\n\nWhy does this appear in my chat?", None),
    ('[IMPORTANT: The "prod" environment must stay read-only.]\nList the pods', None),
    (IMAGE + "what is this?", None),
    ("fix this:\n\n" + SENT, None),
    (IMAGE + "fix this:\n\n" + SENT, None),
    (AUTO + "fix this:\n\n" + SENT, "fix this:\n\n" + SENT),
])
def test_a_command_comes_back_and_the_users_own_words_stay(sent, typed):
    assert typed_text(sent) == (sent if typed is None else typed)
