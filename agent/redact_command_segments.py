"""Quote-aware pipeline/sequence splitting for agent.redact's command classifiers (moved from agent.redact)."""

import re

# Heredoc operator (``<<EOF``, ``<<-'EOF'``, ``<< "END"``). ``<<<`` here-strings are excluded by
# the lookbehind; shifts (``1 << 2``) by requiring an identifier delimiter followed by a boundary.
_HEREDOC_OP_RE = re.compile(r"(?<!<)<<(-?)[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2(?=[\s;|&>)]|$)")


def _strip_heredoc_bodies(command: str) -> str:
    """Drop heredoc bodies and their terminator lines, keeping the operator line.

    A body is data, not shell: an apostrophe in it (``print("it's")``) left the quote
    tracker in ``_command_segments`` open for the rest of the command, so an
    ``env | grep`` issued after the heredoc was never seen as a segment."""
    if "<<" not in command:
        return command
    out: list[str] = []
    pending: list[tuple[str, bool]] = []  # (delimiter, <<- strips leading tabs)
    for line in command.split("\n"):
        if pending:
            delim, dash = pending[0]
            if (line.lstrip("\t") if dash else line).rstrip("\r") == delim:
                pending.pop(0)
            continue
        out.append(line)
        pending.extend((m.group(3), bool(m.group(1))) for m in _HEREDOC_OP_RE.finditer(line))
    return "\n".join(out)


def _command_segments(command: str) -> list[str]:
    """Pipeline/sequence segments, split only on unquoted ``| ; &`` and newlines so an
    ``awk '{print $1; print $2}'`` program or ``grep 'foo|bar'`` pattern stays one
    segment. Heredoc bodies are dropped first (``_strip_heredoc_bodies``).
    Backslash is not an escape (Windows ``C:\\Users\\...``)."""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for ch in _strip_heredoc_bodies(command):
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            continue
        if ch in "|;&\n":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            continue
        buf.append(ch)
    seg = "".join(buf).strip()
    if seg:
        segments.append(seg)
    return segments
