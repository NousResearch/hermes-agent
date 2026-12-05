"""Display defaults for the recap on session resume."""

RESUME_DISPLAY_DEFAULTS = {
    "resume_display": "full",
    "resume_exchanges": 10,  # Maximum user and assistant pairs to recap.
    "resume_max_user_chars": 300,
    "resume_max_assistant_chars": 200,
    "resume_max_assistant_lines": 3,
    # False shows assistant entries that only contain tool calls.
    "resume_skip_tool_only": True,
}
