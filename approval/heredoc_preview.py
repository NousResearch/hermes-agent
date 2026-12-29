"""Shorten the text a command only copies, so a cut approval preview keeps the commands after it."""

from approval.detection.parser_budget import _scan_shell
from approval.detection.wrappers import _blank_literal_heredoc_bodies, literal_heredoc_bodies

# What stays of a heredoc body: its first lines, each cut to this many characters.
_KEEP_LINES, _KEEP_CHARS = 2, 80


def elide_heredoc_bodies(command: str) -> str:
    """``command`` for a shortened preview: the start of each long heredoc body and ``…`` in place of the
    rest. Only bodies ``cat`` or ``tee`` copy as they are (quoted delimiter, not piped on): a body a shell
    runs or expands is part of what is being approved. Display only: the caller still treats any difference
    from ``command`` as a cut preview."""
    spans = literal_heredoc_bodies(command)
    openers = {command.rfind("<<", 0, start) for start, _end in spans}
    # An opener inside a quoted string is text, and so are the "body" lines after it: leave them all in view.
    # One inside a substitution (``--body "$(cat <<'EOF'``) is read as part of that and never reported here.
    if any(quote and i in openers and kind != "subst"
           for kind, i, _j, quote in _scan_shell(_blank_literal_heredoc_bodies(command), subst="uq", comments=True)):
        return command
    for start, end in reversed(spans):
        if end == len(command):
            continue  # no end line: everything after the opener is body
        body = command[start:end]
        kept = "".join(line[:_KEEP_CHARS] + "\n" for line in body.split("\n")[:_KEEP_LINES]) + "…\n"
        if len(kept) < len(body):
            command = command[:start] + kept + command[end:]
    return command
