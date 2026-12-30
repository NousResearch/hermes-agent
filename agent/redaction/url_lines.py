"""Runs a redaction pass on the lines of a text that hold no URL.

A web URL may carry ``token=`` / ``key=`` parameters a user has to follow (sign-in links, pre-signed
downloads), so the lower-case and YAML assignment passes of ``agent.redact`` must not touch it. That is a
property of the URL's own line: a ``password=`` line above or below it is masked as in any other text.
"""

import re
from collections.abc import Callable

# A link with a query that runs to the end of its line: a terminal may have wrapped it there.
_OPEN_LINK_RE = re.compile(r"://\S*\?\S*$")
_WRAPPED_QUERY_RE = re.compile(r"[^\s&]*&")


def _continues_link(before: str, line: str) -> bool:
    """True when *line* is the rest of a wrapped link: the break stands at a separator, or parameters follow."""
    return before[-1:] in ("?", "&", "=", "%") or _WRAPPED_QUERY_RE.match(line) is not None


def outside_url_lines(text: str, redact: Callable[[str], str], *, all_or_nothing: bool = False) -> str:
    """*redact* applied to each run of consecutive lines of *text* without a URL, so that a rule which
    spans lines still sees them together. Lines with ``://`` and the wrapped rest of a link stay as they are.
    ``all_or_nothing``: a URL anywhere leaves all of *text* as it is."""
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
        wrapped = not is_link and bool(link) and _continues_link(link, shown)
        if not is_link and not wrapped:
            link = ""
            run.append(line)
            continue
        if run:
            out.append(redact("\n".join(run)))
            run = []
        out.append(line)
        link = shown if (_OPEN_LINK_RE.search(shown) if is_link else not re.search(r"\s", shown)) else ""
    if run:
        out.append(redact("\n".join(run)))
    return "\n".join(out)
