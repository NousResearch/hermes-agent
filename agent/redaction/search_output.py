"""Masks the lines a search command prints out of secret-bearing files.

``grep -rn PASSWORD .`` names a directory, so nothing in the command says that a ``.env`` is read. Its output
does: every line starts with the file it comes from. Each such line is judged by that name, as the
``search_files`` tool judges its matches; lines from other files stay as they are.
"""

import re
from collections.abc import Callable, Iterator

from agent.redaction.as_read import as_read

# As a command word: ``cat docs/rg/notes.txt`` is no search.
_SEARCH_COMMAND_RE = re.compile(r"(?:^|[\s;|&(`'\"])(?:/\S*bin/)?(?:[efz]?grep|rg|ag|ack)(?:\.exe)?(?=\s|$)")
# ``path:text``, ``path:12:text``, with ``--column`` ``path:12:5:text``. ``C:`` belongs to a Windows path.
_MATCH_RE = re.compile(r"((?:[A-Za-z]:(?=[\\/]))?[^:]+):(?:\d+:){0,2}")
# A line shown around a match has dashes: ``path-12-text`` or ``path-text``. A name can hold them too, so what
# follows must not be the rest of a template's name (``.env-2024-example:3:``), and without a number it must be
# a setting (``.env-DB_PASSWORD=x``, ``config.yaml-  api_key: x``).
_CONTEXT_MARK_RE = re.compile(r"-(?:\d+-)?")
_TEMPLATE_NAME_RE = re.compile(r"[\w.-]*(?:example|sample|template|dist)[\w.-]*:", re.IGNORECASE)
_SETTING_RE = re.compile(r"\s*(?:export\s+)?[\w.\"'-]+\s*(?:=|:\s)")


def _readings(line: str) -> Iterator[tuple[str, int]]:
    """The files *line* may come from, each with the place where the file's own text would start."""
    if found := _MATCH_RE.match(line):
        yield found[1], found.end()
    for mark in _CONTEXT_MARK_RE.finditer(line, 0, 1_000):  # a path is no longer
        numbered = len(mark[0]) > 1
        if (not _TEMPLATE_NAME_RE.match(line, mark.end()) if numbered else _SETTING_RE.match(line, mark.end())):
            yield line[:mark.start()], mark.end()


@as_read
def mask_search_output(output: str, command: str | None, is_secret_file: Callable[[str], bool],
                       mask: Callable[[str], str]) -> str:
    """*output* of *command* with *mask* applied to the text of each line that comes from a secret-bearing file."""
    if not isinstance(command, str) or not _SEARCH_COMMAND_RE.search(command):
        return output

    def shown(line: str) -> str:
        start = next((start for name, start in _readings(line) if is_secret_file(name)), None)
        return line if start is None else line[:start] + mask(line[start:])

    return "\n".join(map(shown, output.split("\n")))
