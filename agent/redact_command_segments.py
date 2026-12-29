"""Quote-aware pipeline/sequence splitting for agent.redact's command classifiers (moved from agent.redact)."""


def _command_segments(command: str) -> list[str]:
    """Pipeline/sequence segments, split only on unquoted ``| ; &`` so an
    ``awk '{print $1; print $2}'`` program or ``grep 'foo|bar'`` pattern stays one
    segment. Backslash is not an escape (Windows ``C:\\Users\\...``)."""
    return [seg for _, seg in _piped_command_segments(command)]


def _piped_command_segments(command: str) -> list[tuple[bool, str]]:
    """``_command_segments`` with, per segment, whether a pipe (``|`` or ``|&``) feeds its stdin."""
    segments: list[tuple[bool, str]] = []
    buf: list[str] = []
    quote: str | None = None
    piped = False
    separators = ""  # the unquoted ``| ; &`` run since the last segment's text

    def _flush() -> None:
        seg = "".join(buf).strip()
        if seg:
            segments.append((piped, seg))
        buf.clear()

    for ch in command:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "|;&":
            _flush()
            separators += ch
            continue
        if separators and not ch.isspace():
            piped, separators = separators in ("|", "|&"), ""
        if ch in "'\"":
            quote = ch
        buf.append(ch)
    _flush()
    return segments
