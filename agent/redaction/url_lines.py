"""Runs a redaction pass on the lines of a text that hold no URL.

A web URL may carry ``token=`` / ``key=`` parameters a user has to follow (sign-in links, pre-signed
downloads), so the lower-case and YAML assignment passes of ``agent.redact`` must not touch it. That is a
property of the URL's own line: a ``password=`` line above or below it is masked as in any other text.
"""

import re
from collections.abc import Callable

# How the next line shows that a link was wrapped into it. ``name=value`` alone does not: below a URL that is
# far more often a setting. Parameters or a query have to follow: ``pe=a&auth_token=x``, ``report.pdf?sig=x``.
_REST_OF_LINK_RE = re.compile(r"\s*(?:[^\s&]*&(?:[\w.%\[\]-]+=|$)|[^\s=&:?]*\?)")
_OPEN_NAME_RE = re.compile(r"[?&#][\w.%-]+$")
_WRAP_WIDTH = 60  # a shorter line was not wrapped by a terminal in the middle of a word


def _continues_link(before: str, line: str) -> bool:
    """True when *line* is the rest of the link that *before* ends with."""
    word = before.rsplit(None, 1)[-1]
    return (word.endswith("&") or _REST_OF_LINK_RE.match(line) is not None
            or (len(before) >= _WRAP_WIDTH and _OPEN_NAME_RE.search(word, max(0, len(word) - 100)) is not None))


def outside_url_lines(text: str, redact: Callable[[str], str], *, all_or_nothing: bool = False) -> str:
    """*redact* applied to each run of consecutive lines of *text* without a URL, so that a rule which
    spans lines still sees them together. Lines with ``://`` stay as they are, and so does the next line of a
    link that is recognised as wrapped. ``all_or_nothing``: a URL anywhere leaves all of *text* as it is."""
    if "://" not in text:
        return redact(text)
    if all_or_nothing:
        return text
    out: list[str] = []
    run: list[str] = []
    link = ""  # the previous line, while a link may go on in this one
    for line in text.split("\n"):
        shown = line.rstrip("\r")
        is_link = "://" in shown
        if not is_link and not (link and _continues_link(link, shown)):
            link = ""
            run.append(line)
            continue
        if run:
            out.append(redact("\n".join(run)))
            run = []
        out.append(line)
        last = shown.rsplit(None, 1)[-1] if shown.strip() else ""
        # A link at the end of its line, or a wrapped piece that is the whole line.
        goes_on = "://" in last if is_link else last == shown.strip()
        link = shown if goes_on and last and not shown[-1].isspace() else ""
    if run:
        out.append(redact("\n".join(run)))
    return "\n".join(out)
