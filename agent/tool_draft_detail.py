"""What a tool call is about, read from its arguments while the model is still writing them.

A call's short argument (path, goal, query) is complete seconds before its long one (file content, prompt).
``ToolDraftDetails`` follows each call's JSON until that one string closes, then reports it once.
"""
from __future__ import annotations

import json
import re
from collections.abc import Hashable
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from agent.display import _PRIMARY_ARGS, build_tool_preview, redact_tool_args_for_display
from agent.redact import redact_sensitive_text

# A call whose short argument has not closed by here leads with its long one; it keeps the plain label.
_SCAN_CHARS = 4096
_PREVIEW_CHARS = 80  # the finished row's ``context`` length


class _ArgumentScan:
    """One call's progress through its JSON. Each character is looked at once."""

    def __init__(self, tool_name: str) -> None:
        # Anthropic OAuth streams a registered tool as ``mcp__<name>``.
        self.tool = tool_name if tool_name in _PRIMARY_ARGS else tool_name.removeprefix("mcp__")
        self.argument = _PRIMARY_ARGS.get(self.tool)
        self.done = self.argument is None
        self.left = _SCAN_CHARS
        self.keys: list[str | None] = []  # the open containers: an object's current key, None for an array
        self.string: list[str] | None = None  # the open string's raw characters
        self.escaped = False
        self.expects_key = False

    def feed(self, fragment: str) -> str | None:
        """The wanted argument's value, once, when its string closes."""
        if self.done:
            return None
        for char in fragment[:self.left]:
            if self.string is None:
                self._structure(char)
            elif self.escaped or char != '"':
                self.string.append(char)
                self.escaped = char == "\\" and not self.escaped
            elif (value := self._close_string()) is not None:
                self.done = True
                return value
        self.left -= len(fragment)
        self.done = self.left <= 0
        return None

    def _structure(self, char: str) -> None:
        if char == '"':
            self.string = []
        elif char in "{[":
            self.keys.append("" if char == "{" else None)
            self.expects_key = char == "{"
        elif char in "}]" and self.keys:
            self.keys.pop()
        elif char == ":":
            self.expects_key = False
        elif char == ",":
            self.expects_key = bool(self.keys) and self.keys[-1] is not None

    def _close_string(self) -> str | None:
        raw, self.string = "".join(self.string or ()), None
        try:
            text = json.loads(f'"{raw}"', strict=False)
        except ValueError:
            return None
        if self.expects_key and self.keys:
            self.keys[-1] = text
            return None
        path = [key for key in self.keys if key is not None]
        wanted = path == [self.argument] or (self.tool == "delegate_task" and path == ["tasks", self.argument])
        return text if wanted and text.strip() else None


# One link up to the next space, quotes, brackets and further links included: its query can hold those too.
_LINK_RE = re.compile(r"[a-z][a-z0-9+.-]{0,15}://\S*", re.IGNORECASE)


def _host_and_path(link: str) -> str:
    """What a finished row shows of a link. Its user name, password, query and fragment can each grant access,
    and so can those of a link written inside it or right behind it: only the first one is named."""
    first = re.split(r"[?#]", link, maxsplit=1)[0]
    scheme, _, rest = first.partition("://")
    try:
        url = urlsplit(f"{scheme}://{_LINK_RE.split(rest, maxsplit=1)[0]}")
        return f"{url.hostname or ''}{url.path if url.path != '/' else ''}"
    except ValueError:
        return ""


def _detail(tool: str, argument: str, value: str) -> str:
    """The finished row's preview of this one argument, with secrets masked and then links cut to host and path;
    a file is named by its last path part. Masking comes first: it knows a webhook by its whole link, and typed
    browser text by code that still parses."""
    value = str((redact_tool_args_for_display(tool, {argument: value}) or {}).get(argument, ""))
    value = redact_sensitive_text(value, force=True, command=tool == "terminal", redact_url_credentials=True,
                                  keep_phone_numbers=True)
    if argument in ("url", "urls"):  # the whole value is one link, spaces included
        if not re.match(r"https?://", value.strip(), re.IGNORECASE):
            return ""  # the finished row names no target either
        value = _host_and_path(value.strip())
    elif tool != "terminal":  # its finished row shows the command as written
        value = _LINK_RE.sub(lambda link: _host_and_path(link.group()), value)
        if re.search(r"[?&][\w.~-]+=", value):
            return ""  # the query of a link with a space in it, or of one without a scheme: no telling where it ends
    if argument == "path":
        value = PurePosixPath(value.replace("\\", "/")).name or value
    return build_tool_preview(tool, {argument: value}, max_len=_PREVIEW_CHARS) or ""


class ToolDraftDetails:
    """The calls of one streamed reply, each under the key its wire identifies it by."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._scans: dict[Hashable, _ArgumentScan] = {}

    def feed(self, call: Hashable, tool_name: str, fragment: Any) -> None:
        if not tool_name or not fragment or not isinstance(fragment, str):
            return
        scan = self._scans.get(call)
        if scan is None:
            scan = self._scans[call] = _ArgumentScan(tool_name)
        value = scan.feed(fragment)
        if value is not None and scan.argument and (detail := _detail(scan.tool, scan.argument, value)):
            self._agent._fire_tool_gen_detail(tool_name, detail)

    def observe_anthropic(self, event: Any, announced: list[str]) -> None:
        """Follow a Messages API stream. Its argument events name no tool: they belong to the last of
        ``announced``, the names shown for this reply's calls so far, so both frames carry the same name."""
        delta = getattr(event, "delta", None)
        if announced and getattr(delta, "type", None) == "input_json_delta":
            self.feed(len(announced), announced[-1], getattr(delta, "partial_json", ""))
