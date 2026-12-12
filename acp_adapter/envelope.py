"""ACP editor envelopes. Keep gateway admission independent of the optional ACP SDK."""


def _transcript_text(client_name: str | None, text: str) -> str:
    """Keep T3's editor context in the model input, not the user's transcript.

    This is display metadata, not authentication. Never route commands or grant
    privileges based on the client name or the contents of the envelope.
    """
    return (t3_request(text) or text) if client_name == "t3-code" else text


def t3_request(text: str) -> str | None:
    """Return the exact request only for an unambiguous T3 envelope."""
    if not text.startswith("<t3_code_instructions>\n"):
        return None
    # Require one unambiguous outer request. Pasted envelopes, new block types
    # and extra attachment text must not be silently truncated.
    if any(text.count(marker) != 1 for marker in (
        "<t3_code_instructions>", "</t3_code_instructions>", "<user_request>", "</user_request>",
    )):
        return None
    _, boundary, body = text.partition("\n</t3_code_instructions>\n\n<user_request>\n")
    request, end, tail = body.partition("\n</user_request>")
    if not boundary or not end or not request.strip():
        return None
    tail = tail.strip()
    for tag in ("runtime_info", "pull_request_linking", "workspace_folders"):
        if tail.startswith(f"<{tag}>"):
            block, close, tail = tail.partition(f"</{tag}>")
            if not close or block.count(f"<{tag}>") != 1:
                return None
            tail = tail.strip()
    return None if tail else request
