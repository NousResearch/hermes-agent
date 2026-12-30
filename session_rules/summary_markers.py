"""Where a stored compaction summary ends.

The writer puts each marker in a paragraph of its own. A summary or a request can quote one too (a code span, a
fenced log excerpt), so a marker is a boundary only where it stands the way the writer puts it (#165277). Code fences
are not parsed: one the summary never closed would pair with a fence in the request and hide the real boundary."""

import re

# Explicit end boundary: weak models otherwise read quoted headers as fresh
# user input or replay an assistant-role summary as their own output.
_SUMMARY_END_MARKER = "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"

# Merged-into-tail case: prior tail content is kept BEFORE the summary inside
# these delimiters, so the summary prefix is not at content start.
_MERGED_PRIOR_CONTEXT_HEADER = "[PRIOR CONTEXT — for reference only; not a new message]"
_MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"


_END = re.escape(_SUMMARY_END_MARKER)
# Per marker, the shapes that make it a boundary; a later one counts only when no earlier one is found.
_BOUNDARY = {
    # Behind a blank line, as written; else in front of one or last, in a row that lost the blank line.
    _SUMMARY_END_MARKER: (re.compile(r"(?:\A|(?<=\n\n))" + _END), re.compile("^" + _END + r"(?=\s*(?:\n\n|\Z))", re.MULTILINE)),
    # Every handoff prefix opens with "[CONTEXT ".
    _MERGED_SUMMARY_DELIMITER: (re.compile("^" + re.escape(_MERGED_SUMMARY_DELIMITER) + r"(?=\s*\[CONTEXT )", re.MULTILINE),),
}


def _boundaries(text: str, marker: str) -> list[int]:
    if marker not in text:
        return []
    return next((found for shape in _BOUNDARY[marker] if (found := [m.start() for m in shape.finditer(text)])), [])


def after_marker(text: str, marker: str) -> str | None:
    """Text after the first boundary *marker*, or None without one."""
    found = _boundaries(text, marker)
    return text[found[0] + len(marker):] if found else None


def before_marker(text: str, marker: str) -> str | None:
    """Text before the first boundary *marker*, or None without one."""
    found = _boundaries(text, marker)
    return text[:found[0]] if found else None


def live_text_start(text: str) -> int | None:
    """Where the text behind a carrier's own summary starts, or None without a boundary.

    Past the FIRST end marker of the LAST summary: a carrier can keep an older one in its prior context, and a
    request behind the marker can quote it."""
    ends = _boundaries(text, _SUMMARY_END_MARKER)
    if not ends:
        return None
    summary = max((at for at in _boundaries(text, _MERGED_SUMMARY_DELIMITER) if at < ends[-1]), default=0)
    return next(at for at in ends if at >= summary) + len(_SUMMARY_END_MARKER)


def starts_with_lcm_summary(text: str) -> bool:
    """True when *text* opens as an LCM summary carrier, not a human turn.

    The host reinsert of the last real prompt keys off this. LCM stores the
    fold as a user-role row, so these openings must not count as that prompt.
    """
    if text.startswith((
        "[Session Arc Summary",
        "[Recent Summary",
        "[Durable Summary",
        "[Current user objective preserved from compacted history]",
        "The only task is the user message after this summary.",
    )):
        return True
    first_line = text.split("\n", 1)[0]
    return first_line.startswith("[Depth-") and " Summary" in first_line
