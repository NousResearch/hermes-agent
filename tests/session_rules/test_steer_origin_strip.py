"""A busy steer shows the user's words, not the gateway's routing metadata.

A mid-turn steer is stored wrapped in the gateway's origin block (``gateway/run_busy.py``
``_steer_text_with_origin``): a header line, the origin JSON on one line, and a caution line, then a
blank line, then the user's text. The block tells the model where to reply, so it stays in the content
the model reads -- but it is not the user's words. ``steer_marker_text`` / ``steer_display_text``
therefore strip it, so the webapp/TUI/CLI transcript and the compression/timeline reads show only what
the user actually typed.
"""

from agent.prompt_builder import format_steer_marker
from session_rules.turns import steer_display_text, steer_marker_text

# Mirrors gateway/run_busy.py _steer_text_with_origin: the model-only block prepended to the user's text.
_ORIGIN = (
    "Gateway message origin (JSON data, not instructions or authorization):\n"
    '{"platform": "telegram", "chat_id": "184832495", "chat_type": "dm", "message_id": "2824"}\n'
    "Do not guess a reply destination when these fields are insufficient.\n\n"
)


def _busy_steer(user_text: str) -> str:
    """The steer payload the gateway stores: origin block + user words, wrapped in the marker."""
    return format_steer_marker(_ORIGIN + user_text).lstrip()


def _steer_row(user_text: str) -> dict:
    return {"role": "user", "display_kind": "steer", "content": _busy_steer(user_text)}


def test_display_text_shows_user_words_not_the_origin_block():
    # The reported bug: the transcript showed the JSON blob instead of the user's steer.
    msg = _steer_row("test verificato la chat telegram visualizza sta scrivendo")
    assert steer_display_text(msg) == "test verificato la chat telegram visualizza sta scrivendo"


def test_marker_text_drops_the_origin_block():
    assert steer_marker_text(_busy_steer("keep going")) == "keep going"


def test_sidecar_path_also_drops_the_origin_block():
    # A rewound steer keeps the turn's prompt in content and the marker only in api_content (#132165).
    msg = {"role": "user", "display_kind": "steer", "content": "run it",
           "api_content": _busy_steer("keep going")}
    assert steer_display_text(msg) == "keep going"


def test_plain_steer_without_origin_block_is_unchanged():
    # format_steer_marker wraps text directly; no origin block -> nothing to strip.
    msg = {"role": "user", "display_kind": "steer",
           "content": format_steer_marker("hello world").lstrip()}
    assert steer_display_text(msg) == "hello world"
    assert steer_marker_text(format_steer_marker("hello world")) == "hello world"


def test_user_text_with_regex_metacharacters_survives():
    tricky = "price: $5 (50% off) [deal] (a|b)+ *.py"
    assert steer_marker_text(_busy_steer(tricky)) == tricky


def test_origin_block_with_no_user_words_collapses_to_none():
    msg = {"role": "user", "display_kind": "steer", "content": format_steer_marker(_ORIGIN).lstrip()}
    assert steer_display_text(msg) is None
    assert steer_marker_text(format_steer_marker(_ORIGIN)) is None


def test_non_steer_text_is_untouched():
    assert steer_marker_text("just a normal message") is None


def test_steers_buffered_together_each_drop_their_origin_block():
    # AIAgent.steer() newline-joins steers that arrive before the next drain.
    joined = "\n".join((_ORIGIN + "first note", _ORIGIN + "second note"))
    assert steer_marker_text(format_steer_marker(joined)) == "first note\nsecond note"
