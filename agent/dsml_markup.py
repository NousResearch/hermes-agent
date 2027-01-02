"""Removes DeepSeek's native DSML tool-call markup from assistant text.

Some hosts fail to parse DeepSeek's own call serialization and pass it on as reply text:
``<｜DSML｜invoke name="terminal">…</｜DSML｜invoke>``, with or without a ``tool_calls`` /
``function_calls`` / ``calls`` wrapper, with one or two (fullwidth or ASCII) bars, sometimes with a
space before the tag name. The call is removed, never parsed or run: extracting calls is the
endpoint's job. One scanner serves the live stream and the finished text, so both show the same.

Text that talks about the markup stays: anything inside a code span or fence, and a tag that does
not open a call (an ``invoke`` without a name, a wrapper with no call after it).
"""

from __future__ import annotations

import re

__all__ = ["StreamingDsmlScrubber", "strip_dsml_markup"]

_WRAPPER = r"(?:tool_calls|function_calls|calls)"
_PREFIX = r"[|\uFF5C]{1,2}DSML[|\uFF5C]{1,2}[ \t]*"
_TAG_RE = re.compile(rf"<(?P<close>/?){_PREFIX}(?P<kind>{_WRAPPER}|invoke|parameter)\b(?P<attrs>[^<>]*)>")
_NAMED_RE = re.compile(r"\bname\s*=")
# The start of a tag at the end of the text so far.
_PARTIAL_TAG_RE = re.compile(
    r"</?(?:[|\uFF5C]{1,2}(?:D(?:S(?:M(?:L(?:[|\uFF5C]{1,2}[ \t]*"
    rf"(?:[a-z_]{{0,14}}|(?:{_WRAPPER}|invoke|parameter)\b[^<>]{{0,400}}))?)?)?)?)?)?\Z"
)
# What ends a call: its own closer, or the wrapper's when the call's own closer is missing.
_CALL_END = {
    kind: re.compile(rf"</{_PREFIX}(?:{kind}|{_WRAPPER})>") for kind in ("invoke", "parameter")
}
_MAX_CLOSER = 40
_QUOTE_RE = re.compile(r" {0,3}> ?")
_LIST_RE = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
_FENCE_RE = re.compile(r"(\s*)(`{3,}(?!.*`)|~{3,})")
_SPAN_START_RE = re.compile(r"\\.|(`+)")  # an escaped character opens nothing


def _unquote(line: str, limit: int | None = None) -> tuple[int, str]:
    """``(quote depth, rest)`` of a Markdown line, removing at most *limit* ``>`` markers."""
    depth = 0
    while (limit is None or depth < limit) and (marker := _QUOTE_RE.match(line)):
        line, depth = line[marker.end():], depth + 1
    return depth, line


def _open_span(text: str, span: str) -> str:
    """The backtick run still open after *text*, given the one open before it ("" for none)."""
    pos = 0
    while run := (re.compile(rf"(?<!`){span}(?!`)") if span else _SPAN_START_RE).search(text, pos):
        span, pos = "" if span else run[1] or "", run.end()
    return span


def _ends_in_code(text: str) -> bool:
    """True when a tag right after *text* sits inside a Markdown code fence or an open code span."""
    fence, fence_indent, fence_depth, span, in_list = "", 0, 0, "", False
    quoted = 0
    for line in f"{text}<".split("\n"):
        if fence:
            depth, body = _unquote(line, fence_depth)
            if depth == fence_depth:
                run = body.strip()
                if set(run) == {fence[0]} and len(run) >= len(fence) and (
                        len(body) - len(body.lstrip()) <= fence_indent + 3):
                    fence = ""
                continue
            fence = ""  # leaving the quote ends a fence opened in it
        previous, (quoted, body) = quoted, _unquote(line)
        item = _LIST_RE.match(body)
        if item or quoted > previous or not body.strip():  # the paragraph ended, and its span with it
            span = ""
        in_list = bool(item) or in_list and body[:1] in ("", " ", "\t")
        opener = _FENCE_RE.match(body, item.end() if item else 0)
        if opener and (in_list or len(opener[1]) <= 3):
            fence, fence_indent, fence_depth, span = opener[2], opener.start(2), quoted, ""
        else:
            span = _open_span(body, span)
    return bool(fence or span)


class StreamingDsmlScrubber:
    """Feed reply text piece by piece; each call returns the part that may be shown.

    Only text that can still turn out to be markup is held back, so ordinary replies pass through
    unchanged. ``flush()`` ends the reply: a call that was cut off is dropped.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._held = ""
        self._shown: list[str] = []  # decides whether a tag sits in code; joined only when one appears
        self._call_end: re.Pattern[str] | None = None  # set while inside a call
        self._after_tag = False  # whitespace between two tags belongs to the markup

    def feed(self, text: str) -> str:
        return self._scan(self._held + text, final=False)

    def flush(self) -> str:
        shown = self._scan(self._held, final=True)
        self.reset()
        return shown

    def _scan(self, buf: str, *, final: bool) -> str:
        self._held = ""
        out: list[str] = []

        def show(text: str) -> None:
            if text:
                out.append(text)
                self._shown.append(text)

        while buf:
            if self._call_end is not None:
                end = self._call_end.search(buf)
                if end is None:
                    self._held = "" if final else buf[-_MAX_CLOSER:]
                    break
                buf, self._call_end, self._after_tag = buf[end.end():], None, True
                continue
            if self._after_tag:
                rest = buf.lstrip()
                if not final and _PARTIAL_TAG_RE.match(rest) or not rest and not final:
                    self._held = buf
                    break
                self._after_tag = False
                if _TAG_RE.match(rest):
                    buf = rest
            tag = _TAG_RE.search(buf)
            if tag is None:
                partial = _PARTIAL_TAG_RE.search(buf)
                if partial is None:
                    show(buf)
                    break
                show(buf[:partial.start()])
                tail = partial.group()
                if not final:
                    self._held = tail
                elif "DSML" not in tail or self._in_code():
                    show(tail)
                break
            show(buf[:tag.start()])
            buf = buf[tag.end():]
            if self._in_code():
                show(tag.group())
            elif tag["close"]:
                self._after_tag = True
            elif tag["kind"] in _CALL_END:
                if _NAMED_RE.search(tag["attrs"]):
                    self._call_end = _CALL_END[tag["kind"]]
                else:
                    show(tag.group())
            else:
                rest = buf.lstrip()
                if not final and (not rest or _PARTIAL_TAG_RE.match(rest)):
                    self._held = tag.group() + buf  # a wrapper only if a call follows
                    break
                if rest and not _TAG_RE.match(rest) and not ("DSML" in rest and _PARTIAL_TAG_RE.match(rest)):
                    show(tag.group())
                else:
                    buf = rest
        return "".join(out)

    def _in_code(self) -> bool:
        return _ends_in_code("".join(self._shown))


def strip_dsml_markup(text: str) -> str:
    """*text* without leaked DSML tool calls."""
    if "DSML" not in text:
        return text
    scrubber = StreamingDsmlScrubber()
    return scrubber.feed(text) + scrubber.flush()
