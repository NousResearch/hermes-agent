"""Masks the lines a search command prints out of secret-bearing files.

``grep -rn PASSWORD .`` names a directory, so nothing in the command says that a ``.env`` is read. Its output
does: every line starts with the file it comes from. Each such line is judged by that name, as the
``search_files`` tool judges its matches; lines from other files stay as they are.
"""

import re
from collections.abc import Callable, Iterator

from agent.redaction.as_read import as_read

# A search word anywhere counts (``timeout 9 grep``, ``bash -lc "rg x"``), but for comments and the arguments of a
# command that only prints: ``cat rg notes.txt``.
_NO_SEARCH_RE = re.compile(r"(?:^|(?<=\s))#[^\n'\"]*|(?:^|(?<=[\n;|&(]))[ \t]*(?:cat|head|tail|less|more|bat|echo|printf|man)\s[^\n;|&(`]*")
_SEARCH_COMMAND_RE = re.compile(r"(?:^|[\s;|&(`'\"])(?:/\S{0,100}bin/)?(?:[efz]?grep|rg|ag|ack)(?:\.exe)?(?=\s|$)")
# ``path:text``, ``path:12:text``, with ``--column`` ``path:12:5:text``. ``C:`` belongs to a Windows path.
_MATCH_RE = re.compile(r"((?:[A-Za-z]:(?=[\\/]))?[^:]+):(?:\d+:){0,2}")
# A line shown around a match has dashes: ``path-12-text`` or ``path-text``. A name can hold them too, so what
# follows must not be the rest of one: ``.env-2024-example:3:``, ``.env-setup.md-7-``, ``.env-files/a:3:``.
_CONTEXT_MARK_RE = re.compile(r"(?<![-/\s])-(?:\d+-)?")
_REST_OF_NAME_RE = re.compile(
    r"[\w.-]+/|[\w.-]*(?:example|sample|template|dist|\.(?:mdx?|txt|rst|html?|py|[jt]sx?|sh|json|ya?ml|toml)(?!\w))"
    r"(?:[\w.-]*[:\x1b]|-)",
    re.IGNORECASE)
_MAX_PATH, _MAX_NAME = 1_000, 100


def _readings(line: str) -> Iterator[tuple[str, int]]:
    """The files *line* may come from, each with the place where the file's own text would start."""
    if found := _MATCH_RE.match(line):
        yield found[1], found.end()
    for mark in _CONTEXT_MARK_RE.finditer(line, 0, _MAX_PATH):
        if not _REST_OF_NAME_RE.match(line, mark.end(), mark.end() + _MAX_NAME):
            yield line[:mark.start()], mark.end()


@as_read
def mask_search_output(output: str, command: str | None, is_secret_file: Callable[[str], bool],
                       mask: Callable[[str], str]) -> str:
    """*output* of *command* with *mask* applied to the text of each line that comes from a secret-bearing file."""
    if not isinstance(command, str) or not _SEARCH_COMMAND_RE.search(_NO_SEARCH_RE.sub("", command)):
        return output

    def shown(line: str) -> str:
        start = next((start for name, start in _readings(line) if is_secret_file(name)), None)
        return line if start is None else line[:start] + mask(line[start:])

    return "\n".join(map(shown, output.split("\n")))
