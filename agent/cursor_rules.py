"""Cursor project rules (``.cursor/rules/*.mdc``) loaded by the rule type their front matter declares.

https://cursor.com/docs/rules: ``alwaysApply`` rules are always in context, ``globs`` rules attach when the agent
works on a matching file, ``description`` rules are fetched when the description fits the task, the rest are manual.
The system prompt gets the always-apply bodies plus one index line per other rule (``startup_sections``); a glob
rule's body is appended to the first tool result naming a matching file (``subdirectory_hints``), so the prompt, and
its cache, never change mid-session.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CursorRule:
    label: str  # ".cursor/rules/react.mdc"
    body: str  # markdown after the front matter
    description: str = ""
    globs: tuple[str, ...] = ()
    always: bool = True

    def matches(self, rel_path: str) -> bool:
        """Whether a pattern covers *rel_path* (POSIX, relative to the project); one without a slash matches basenames."""
        name = rel_path.rsplit("/", 1)[-1]
        return any(re.fullmatch(_glob_regex(g), rel_path if "/" in g else name) for g in self.globs)


# A quoted value: the quote opens at the start or after a space, comma or bracket, so "What's New" holds none.
_QUOTED = r"""(?<![^\s,\[])(?:"((?:[^"\\]|\\.)*)"|'((?:[^']|'')*)')"""
_COMMENT = r"(?:^|\s)#.*"


def _unquoted(match: re.Match[str]) -> str:
    """The text inside a ``_QUOTED`` match; "" for a comment."""
    if match[1] is not None:
        return re.sub(r'\\(["\\])', r"\1", match[1])
    return (match[2] or "").replace("''", "'")


def _scalar(text: str) -> str:
    """One value on one line: a ``|`` or ``>`` block as written, else without its quotes, or without comments."""
    if block := re.match(r"[|>][-+\d]*[ \t]*(?:#.*)?\n", text):
        text = text[block.end():]
    elif quoted := re.fullmatch(_QUOTED + r"\s*(?:#.*)?", text):
        text = _unquoted(quoted)
    else:
        text = re.sub(_COMMENT, "", text)
    return " ".join(text.split())


def _front_matter(block: str) -> dict[str, str]:
    """Cursor's dialect, not YAML (``globs: *.tsx`` is a YAML alias error): ``key: value`` lines, each value raw with
    its ``- item`` or indented continuation lines."""
    meta: dict[str, str] = {}
    key = ""
    for line in block.splitlines():
        text = line.strip()
        if line[:1].isspace() or text.startswith(("- ", "]")):
            meta[key] = f"{meta.get(key, '')}\n{text}"
        elif found := re.match(r"(\w+)\s*:(.*)", text):
            key = found[1]
            meta[key] = found[2].strip()
    return meta


def parse_rule(label: str, content: str) -> CursorRule:
    """A rule from one ``.mdc`` file; without front matter it always applies. A leading ``---`` block naming no Cursor
    key is text between two horizontal rules."""
    content = content.lstrip("\ufeff")
    fenced = re.match(r"---[ \t]*\n(.*?)^---[ \t]*(?:\n|\Z)", content, re.DOTALL | re.MULTILINE)
    meta = _front_matter(fenced[1]) if fenced else {}
    if not fenced or not meta.keys() & {"description", "globs", "alwaysApply"}:
        return CursorRule(label, content)
    # Reads ``"*.ts, *.tsx"``, ``"*.ts", "*.tsx"``, ``["*.ts"]`` and list items alike.
    globs = re.sub(r"(?m)^- +|^[|>][-+]?$", "", meta.get("globs", ""))
    globs = re.sub(f"{_QUOTED}|{_COMMENT}", _unquoted, globs).strip()
    if globs.startswith("[") and globs.endswith("]"):
        globs = globs[1:-1]
    parts = re.split(r"[,\n](?![^{}]*\})", globs)
    patterns = tuple(g for part in parts if (g := part.strip().removeprefix("./").lstrip("/")))
    description = _scalar(meta.get("description", ""))
    always = _scalar(meta.get("alwaysApply", "" if description or patterns else "true")).lower() == "true"
    body = re.sub(r"\A(?:[ \t]*\n)+", "", content[fenced.end():]).rstrip()
    return CursorRule(label, body, description, patterns, always)


_GLOB_TOKENS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]", "{": "(?:", "}": ")", ",": "|"}


def _glob_regex(pattern: str) -> str:
    """``**`` spans directories, ``*`` and ``?`` stay inside one segment, ``{a,b}`` is either."""
    if pattern.count("{") != pattern.count("}"):
        return re.escape(pattern)
    return "".join(_GLOB_TOKENS.get(t) or re.escape(t) for t in re.findall(r"\*\*/|\*\*|.", pattern))


def startup_sections(found: list[tuple[str, str]], root: Path) -> list[tuple[str, str]]:
    """``(label, text)`` prompt sections for the ``(label, content)`` files of *root*: a plain ``.cursorrules`` as it
    is, always-apply rule bodies, then an index of every other rule so each stays reachable. *content* is already
    scanned per file: a blocked file is only its notice, which reads as an always-apply rule."""
    sections, index = [], []
    for label, content in found:
        rule = parse_rule(label, content) if label.endswith(".mdc") else CursorRule(label, content)
        if rule.always:
            sections.append((label, rule.body or rule.description))
        elif rule.body or rule.description:
            about = f": {rule.description}" if rule.description else "" if rule.globs else ": manual, read it when asked"
            index.append(f"- {label}{about}" + (f" (files: {', '.join(rule.globs)})" if rule.globs else ""))
    if index:
        sections.append((".cursor/rules (not loaded yet)", (
            "Read one of these with read_file when its description fits the task. A rule with a files pattern applies "
            "to work on matching files: it is usually added to the first tool result naming one; if it was not, read it. "
            f"Paths are relative to {root}.\n") + "\n".join(index)))
    return [(label, text) for label, text in sections if text]
