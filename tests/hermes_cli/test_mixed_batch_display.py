"""A queued message that shares its turn with a background result shows only what the person wrote."""

import pytest

from session_rules.mixed_batches import INTERNAL_NOTIFICATION_FOOTER as FOOTER, joined_batch

RESULT = (
    "[Internal notification, not user input]\n[IMPORTANT: Background process proc_a completed normally (exit code 0).\n"
    "Output:\nlog\n]\n\n" + FOOTER
)
# The command printed a label: it is its output, not a person's message.
PRINTED = RESULT.replace("log", "log\n\n[User message]\nprinted by the command")
QUOTED = "[User message]\nExplain this\n\n[Internal notification, not user input]\nWhy does this line appear?"
ALONE = {"submission_id": "s1"}


def _joined(text, *typed):
    return {**ALONE, "submission_ids": ["s1"], "mixed_batch": joined_batch(text, list(typed))}


_OLD = {
    "message first": (f"[User message]\nwhy is it slow?\n\n{RESULT}", "why is it slow?"),
    "several of each": (
        f"{RESULT}\n\n[User message]\none\n\nmore\n\n[User message]\ntwo\n\n{RESULT}\n\n[User message]\nthree",
        "one\n\nmore\n\ntwo\n\nthree"),
}
_WHOLE = {
    "quoted labels": QUOTED,
    "quoted labels and a real result": f"{QUOTED}\n\n{RESULT}",
    "a quoted result, then a question": f"[User message]\nhi\n\n{RESULT}\n\nWhat is this?",
    "a result that printed a label": f"[User message]\nhi\n\n{PRINTED}",
}
_MIXED = f"[User message]\n{QUOTED}\n\n{PRINTED}"
_ROWS = {
    **{f"old row, {name}": (stored, typed, None) for name, (stored, typed) in _OLD.items()},
    **{f"old row in doubt, {name}": (stored, stored, None) for name, stored in _WHOLE.items()},
    "a whole mixed message pasted and sent alone": (_OLD["message first"][0], _OLD["message first"][0], ALONE),
    "recorded": (_MIXED, QUOTED, _joined(_MIXED, QUOTED)),
    "recorded, after a merged message": (f"before\n\n{_MIXED}", f"before\n\n{QUOTED}", _joined(_MIXED, QUOTED)),
}


@pytest.mark.parametrize("name", _ROWS)
def test_every_transcript_shows_the_persons_words_and_nothing_less(name):
    from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
    from hermes_cli.cli_backtrack import CLIBacktrackMixin
    from hermes_cli.cli_session_mixin import CLISessionMixin
    from hermes_cli.web_routers.sessions import _project_for_display
    from session_rules.turns import history_before_user_originated_turn
    from tui_gateway import server

    stored, typed, recorded = _ROWS[name]
    row = {"role": "user", "content": stored, **({"display_metadata": recorded} if recorded else {})}
    [page_row] = _project_for_display([row])
    assert page_row["content"] == stored  # the model still replays the result

    class Shell(CLIBacktrackMixin, CLISessionMixin):
        conversation_history = [row]

    session: dict = {}
    server._start_inflight_turn(session, stored, display_metadata=recorded)
    undone = history_before_user_originated_turn([row], 0)[1]
    recap = _collect_resume_entries([row], {}, str)[0][0][1]
    assert typed.startswith(recap.removesuffix("..."))  # the recap clips a long message
    assert {
        "Desktop, Webapp": page_row.get("display_content", page_row["content"]),
        "TUI": server._history_to_messages([row])[0]["text"],
        "running turn": server._inflight_snapshot(session)["user"],
        "shell /rewind": Shell._backtrack_prompts(Shell.__new__(Shell))[0],
        "/undo": undone.get("display_content", undone["content"]),
    } == dict.fromkeys(("Desktop, Webapp", "TUI", "running turn", "shell /rewind", "/undo"), typed)


@pytest.mark.parametrize("typed", ["look at this", ""])
def test_an_attachment_stays_when_the_result_comes_last(tmp_path, typed):
    """Images and clips are stored after the whole text, so behind the result; an image turn the model saw as
    parts also carries its text as a stamp."""
    from hermes_cli.web_routers.sessions import _project_for_display
    from session_rules.turns import durable_content
    from tui_gateway import server

    def shown(content, **fields):
        [row] = _project_for_display([{"role": "user", "content": content, **fields}])
        return row.get("display_content", row["content"])

    mixed = f"[User message]\n{typed}\n\n{RESULT}"
    image = tmp_path / "shot.png"
    image.write_bytes(b"png")
    with_image = server._build_persist_message_with_image_refs
    assert shown(with_image(mixed, [str(image)])) == with_image(typed, [str(image)])

    def clip(text):
        note = {"type": "text", "text": f"{text}\n\n[Audio attached at: /m/a.ogg | 0m03s]"}
        return durable_content([note, {"type": "input_audio", "input_audio": {"data": "AA==", "format": "ogg"}}])

    assert shown(clip(mixed)) == clip(typed).lstrip("\n")

    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    parts = [{"type": "text", "text": mixed}, picture, {"type": "text", "text": "recalled memory"}]
    kept = [{"type": "text", "text": typed}, picture] if typed else [picture]
    assert shown(parts, display_metadata={"typed_ask": mixed}) == kept
