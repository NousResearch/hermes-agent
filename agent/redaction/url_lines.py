"""Runs a redaction pass on the lines of a text that hold no URL.

A web URL may carry ``token=`` / ``key=`` parameters a user has to follow (sign-in links, pre-signed
downloads), so the lower-case and YAML assignment passes of ``agent.redact`` must not touch it. That is a
property of the URL's own line: a ``password=`` line above or below it is masked as in any other text.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

# How a line shows that it is the rest of a link that was wrapped above it. A ``name=value`` line alone does not:
# below a URL that is far more often a setting, so the link has to be open there: broken behind an ``&`` or inside
# a parameter name.
_NAME = r"[\w.%\[\]-]"
_SETTING_RE = re.compile(rf"\s*{_NAME}+=[^\s=&]")
_KEY_RE = re.compile(rf"(?<!{_NAME}){_NAME}++(?=[\"']?(?:=|:(?!\d{{1,5}}/)))")  # ``auth.example:8443/`` is a host
_CREDENTIAL_WORD_RE = re.compile(r"key|token|secret|pass|pw|credential|auth", re.IGNORECASE)
# No dot in these two: ``spring.datasource.password=`` is a setting.
_NEXT_PARAMETER_RE = re.compile(r"\s*[\w%\[\]-]+(?:[=&]|$)")
_REST_OF_NAME_RE = re.compile(r"\s*[\w%\[\]-]*=")
_MORE_PARAMETERS_RE = re.compile(rf"\s*[^\s&]*&(?:{_NAME}+[=&]|$)")
_QUERY_RE = re.compile(rf"\s*[^\s&?#]*(?:\?{_NAME}|#{_NAME}+=|#[/!][^\s&?#]*\?{_NAME})")
_OPEN_NAME_RE = re.compile(rf"[?&]{_NAME}*$")
_PARAMETERS_START_RE = re.compile(r"[?&]|(?<=[\w/])#")  # not the ``#`` of a comment
_COLOUR_RE = re.compile(r"\x1b\[[0-9;]*m")
_WRAP_WIDTH = 60  # one shorter line does not show that a terminal broke it in the middle of a word


def _names_a_credential(line: str) -> bool:
    """True when a credential's name stands before the first parameter: ``+db_password=x``, ``a.env:3:api_key=x``."""
    return any(_CREDENTIAL_WORD_RE.search(key) for key in _KEY_RE.findall(_PARAMETERS_START_RE.split(line, maxsplit=1)[0]))


@dataclass(frozen=True)
class _Link:
    """A link that may go on in the next line."""

    end: str  # its last characters, across the lines that hold its parameters
    has_query: bool  # or a fragment, which can hold parameters too
    width: int  # of its last line
    full: bool  # that line is as wide as a terminal, or as the piece above it

    def goes_on_in(self, line: str) -> bool:
        """True when *line* holds more of this link's parameters."""
        if self.has_query and self.end.endswith("&") and _NEXT_PARAMETER_RE.match(line):
            return True
        in_name = _OPEN_NAME_RE.search(self.end) is not None and _REST_OF_NAME_RE.match(line) is not None
        if in_name and self.full and self.end[-1] not in "?&":
            return True
        is_credential = _names_a_credential(line)
        if self.has_query and (in_name or not (is_credential or _SETTING_RE.match(line))) and _MORE_PARAMETERS_RE.match(line):
            return True
        return not is_credential and _QUERY_RE.match(line) is not None


def _link_after(line: str, link: _Link | None, *, goes_on: bool) -> _Link | None:
    """The link that may go on below *line*: one that ends it, or *link* when all of *line* can be a piece of it.
    A piece without a parameter (a path, a long value) keeps the link open; a setting ends it."""
    words = line.split()
    if not words:
        return None
    if not goes_on and "://" in words[-1]:
        link = None
    elif link is None or len(words) > 1 or not goes_on and (_SETTING_RE.match(line) or _names_a_credential(line)):
        return None
    piece = words[-1]
    return _Link(end=((link.end if link and goes_on else "") + piece)[-100:],
                 has_query=(link is not None and link.has_query) or "?" in piece or "#" in piece,
                 width=len(line), full=len(line) >= _WRAP_WIDTH or (link is not None and link.width == len(line)))


def outside_url_lines(text: str, redact: Callable[[str], str], *, all_or_nothing: bool = False) -> str:
    """*redact* applied to each run of consecutive lines of *text* without a URL, so that a rule which
    spans lines still sees them together. Lines with ``://`` stay as they are, and so do the lines below that
    hold more parameters of a wrapped link. ``all_or_nothing``: a URL anywhere leaves all of *text* as it is."""
    if "://" not in text:
        return redact(text)
    if all_or_nothing:
        return text
    out: list[str] = []
    run: list[str] = []
    link: _Link | None = None
    for line in text.split("\n"):
        shown = (_COLOUR_RE.sub("", line) if "\x1b" in line else line).rstrip()
        goes_on = link is not None and link.goes_on_in(shown)
        link = _link_after(shown, link, goes_on=goes_on)
        if not goes_on and "://" not in shown:
            run.append(line)
            continue
        if run:
            out.append(redact("\n".join(run)))
            run = []
        out.append(line)
    if run:
        out.append(redact("\n".join(run)))
    return "\n".join(out)
