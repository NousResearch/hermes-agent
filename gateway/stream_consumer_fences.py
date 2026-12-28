"""Code-fence helpers shared by the stream consumer and the gateway final send."""

from __future__ import annotations

import re


def escape_code_fences_for_display(text: str) -> str:
    """Replace each ``` with \\`\\`\\` so text can be wrapped in an outer ``` block.

    Reasoning content that quotes code would otherwise break the outer fence.
    """
    return text.replace("```", "\\`\\`\\`") if isinstance(text, str) else text


def open_code_fence_span(text: str, upto: int) -> tuple[int, int] | None:
    """(start, end) of the opening ``` line of a code block ``text[:upto]`` leaves open. The line
    is read from the whole ``text``: a cut inside the language tag still yields the full tag."""
    head = text[:upto]
    if head.count("```") % 2 == 0:
        return None
    start = head.rfind("```")
    end = text.find("\n", start)
    return start, len(text) if end < 0 else end


def ensure_closed_code_fences(text: str) -> str:
    """Append a closing ``` and/or ` if the text has orphaned code markers.

    Output truncated mid-code-block (finish_reason="length") would otherwise render
    everything after the orphan as one code block / inline span; a spurious close is
    far less harmful.  Odd ``` count → fence on its own line; then, with complete
    ```…``` regions stripped, odd ` count → a backtick.
    """
    if not isinstance(text, str) or not text:
        return text

    if "````" in text:
        # A longer fence holds ``` lines as content, so counting runs misreads it. The (N/M) marker
        # a split adds shares the closing fence's line; it does not make that fence unclosed.
        from gateway.platforms.helpers import fence_opener_after, fence_run
        opener = fence_opener_after(re.sub(r" \(\d+/\d+\)\Z", "", text))
        close = fence_run(opener) if opener else ""
    else:
        close = "```" if text.count("```") % 2 == 1 else ""
    if close:
        text = text.rstrip("\n") + "\n" + close

    # Strip complete fenced regions (and any trailing unclosed ``` that leaks
    # through) so their internal backticks don't pollute the standalone count.
    without_fences = re.sub(r"(`{3,}).*?\1`*", "", text, flags=re.DOTALL)
    without_fences = re.sub(r"```[^`]*$", "", without_fences)

    if without_fences.count("`") % 2 == 1:
        text = text + "`"

    return text


def grow_shown_text(shown: str, text: str) -> str | None:
    """``text`` as a continuation of ``shown``, or None if it is another text. Whitespace may differ (removing a
    MEDIA line collapses blank lines above it); the part already shown keeps its own."""
    if text.startswith(shown):
        return text
    at = 0
    for char in shown:
        if char.isspace():
            continue
        while at < len(text) and text[at].isspace():
            at += 1
        if at == len(text) or text[at] != char:
            return None
        at += 1
    return shown.rstrip() + text[at:] if text[at:].strip() else shown
