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


def _front_matter(block: str) -> dict[str, list[str]]:
    """Cursor's dialect, not YAML (``globs: *.tsx`` is a YAML alias error): ``key: value`` lines, then ``- item`` or
    indented continuation lines. A ``# comment`` after whitespace is dropped, as Cursor does."""
    meta: dict[str, list[str]] = {}
    values: list[str] = []
    for line in block.splitlines():
        text = re.sub(r"(^|\s)#.*", "", line).strip()
        if line[:1].isspace() or text.startswith("- "):
            values.append(text.removeprefix("- "))
        elif ":" in text:
            key, _, text = text.partition(":")
            values = meta[key.strip()] = [text.strip()]
    return meta


def parse_rule(label: str, content: str) -> CursorRule:
    """A rule from one ``.mdc`` file; without front matter it always applies."""
    content = content.lstrip("\ufeff")
    end = content.find("\n---", 3) if content.startswith("---") else -1
    if end == -1:
        return CursorRule(label, content)
    meta = _front_matter(content[3:end])
    # No glob holds a quote, so dropping them reads ``"*.ts, *.tsx"``, ``"*.ts", "*.tsx"`` and list items alike.
    globs = re.sub("[\"']", "", ",".join(v for v in meta.get("globs", []) if v)).strip()
    if globs.startswith("[") and globs.endswith("]"):
        globs = globs[1:-1]
    patterns = tuple(g for part in re.split(r",(?![^{}]*\})", globs) if (g := part.strip().removeprefix("./").lstrip("/")))
    description = " ".join(meta.get("description", [])).strip().strip("\"'")
    always = meta.get("alwaysApply", ["" if description or patterns else "true"])[0].lower() == "true"
    return CursorRule(label, content[end + 4:].strip(), description, patterns, always)


_GLOB_TOKENS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]", "{": "(?:", "}": ")", ",": "|"}


def _glob_regex(pattern: str) -> str:
    """``**`` spans directories, ``*`` and ``?`` stay inside one segment, ``{a,b}`` is either."""
    if pattern.count("{") != pattern.count("}"):
        return re.escape(pattern)
    return "".join(_GLOB_TOKENS.get(t) or re.escape(t) for t in re.findall(r"\*\*/|\*\*|.", pattern))


def startup_sections(found: list[tuple[str, str]], root: Path) -> list[tuple[str, str]]:
    """``(label, text)`` prompt sections for the ``(label, content)`` files of *root*: a plain ``.cursorrules`` as it
    is, always-apply rule bodies, then an index of every other rule so each stays reachable."""
    sections, index = [], []
    for label, content in found:
        rule = parse_rule(label, content) if label.endswith(".mdc") else CursorRule(label, content)
        if rule.always:
            sections.append((label, rule.body))
        elif rule.body:
            about = f": {rule.description}" if rule.description else "" if rule.globs else ": manual, read it when asked"
            index.append(f"- {label}{about}" + (f" (files: {', '.join(rule.globs)})" if rule.globs else ""))
    if index:
        sections.append((".cursor/rules (not loaded yet)", (
            "Read one of these with read_file when its description fits the task. A rule with a files pattern applies "
            "to work on matching files: it is usually added to the first tool result naming one; if it was not, read it. "
            f"Paths are relative to {root}.\n") + "\n".join(index)))
    return [(label, text) for label, text in sections if text]
