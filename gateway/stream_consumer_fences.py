"""Code-fence helpers shared by the stream consumer and the gateway final send."""

from __future__ import annotations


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


def _strip_complete_fenced_regions(text: str) -> str:
    """Remove complete fenced regions. A region closes only on a backtick run
    at least as long as its opening run, so a ```` fence wrapping ``` lines
    is consumed whole instead of leaving a residual backtick behind."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "`":
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < n and text[j] == "`":
            j += 1
        run = j - i
        if run < 3:
            out.append(text[i:j])
            i = j
            continue
        k = j
        end = None
        while k < n:
            if text[k] == "`":
                m = k
                while m < n and text[m] == "`":
                    m += 1
                if m - k >= run:
                    end = m
                    break
                k = m
            else:
                k += 1
        if end is None:
            out.append(text[i:j])
            i = j
        else:
            i = end
    return "".join(out)


def ensure_closed_code_fences(text: str) -> str:
    """Append a closing ``` and/or ` if the text has orphaned code markers.

    Output truncated mid-code-block (finish_reason="length") would otherwise render
    everything after the orphan as one code block / inline span; a spurious close is
    far less harmful.  Odd ``` count → fence on its own line; then, with complete
    ```…``` regions stripped, odd ` count → a backtick.
    """
    if not isinstance(text, str) or not text:
        return text

    if text.count("```") % 2 == 1:
        text = text.rstrip("\n") + "\n```"

    # Strip complete fenced regions so their internal backticks don't pollute
    # the standalone count.
    without_fences = _strip_complete_fenced_regions(text)

    if without_fences.count("`") % 2 == 1:
        text = text + "`"

    return text
