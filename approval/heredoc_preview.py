"""Shorten the text a command only copies, so a cut approval preview keeps the commands after it.

A positive rule, read from the start of the command: every line up to the heredoc is plain (balanced simple
quotes, no group, block, function, substitution or other heredoc), and the heredoc is ``cat``/``tee`` copying to
files or the terminal, or the text argument of a ``gh``/``git`` command. The first line that is anything else ends
the search, so what a shell may run stays in view. One pass, stdlib only: cards render on the gateway loop.
"""

import re

# What stays of a heredoc body: its first lines, each cut to this many characters.
_KEEP_LINES, _KEEP_CHARS = 2, 80
_MAX_BODIES = 20  # each body rereads the rest of the command for its file name

_QUOTED = r"""'[^']*+'|"(?:[^"\\`$]|\\.|\$(?![({])|\$\{\w+\})*+\""""
_QUOTED_RE = re.compile(_QUOTED)
_PLAIN_RE = re.compile(r"""(?:[^(){}`'"\\#<$]|<(?!<)|\$(?!['"({])|\$\{\w+\}|""" + _QUOTED + ")*+")
# Words that open a block, or change where later output goes or what `cat` runs.
_BLOCK_RE = re.compile(r"(?<![\w./-])(?:if|for|while|until|select|exec|eval|alias)(?![\w./=-])")
_LINE_RE = re.compile(r"(?:[^\n\\]|\\[\s\S]|\\\Z)*+")  # a `\`-newline continues the line
_COMMENT_RE = re.compile(r"[ \t]*#[^\n]*")
_HEREDOC_RE = re.compile(r"""(.*)<<(-?)[ \t]*(['"])([\w.-]+)\3((?:[ \t>].*)?)""")
_FILE = r"""(?:'[\w./~@%+,:-]+'|"[\w./~$@%+,:-]+"|[\w./~$@%+,:-]+)"""
_SINKS = r"(?:[ \t]*[12]?>[ \t]*(?:/dev/(?:null|stdout|stderr)|&[12])(?![^ \t]))*[ \t]*"
_COPY_RE = re.compile(r"(|.*(?<![<>])[;&|])[ \t]*(?:(?:/usr)?/bin/)?"
                      rf"(?:cat(?:[ \t]*>>?[ \t]*({_FILE}))?|tee(?:[ \t]+-a)?(?:[ \t]+({_FILE}))?){_SINKS}")
_COPY_TAIL_RE = re.compile(rf"(?:[ \t]*>>?[ \t]*({_FILE}))?{_SINKS}")
_AS_TEXT_RE = re.compile(r'(.*)[ =]"\$\([ \t]*cat[ \t]*')
_TAKES_TEXT = r"[ \t]*(?:gh (?:pr|issue|release|api)|git(?: -C [^ ]+)? (?:add|commit|tag))(?![\w-])"
_TEXT_OPTION_RE = re.compile(_TAKES_TEXT + r"[^>]* (?:--(?:body|notes|message|title)|-[abmnt]+)")
# Commands that may name the written file elsewhere without running it.
_FILE_USE_RE = re.compile(_TAKES_TEXT + r"|[ \t]*rm |[ \t]*cat[ \t]*>>?[ \t]*[^ \t]+[ \t]*<<")


def _plain(text: str) -> str | None:
    """*text* with each quoted string as ``'``, or None when it is more than plain words and operators."""
    if not _PLAIN_RE.fullmatch(text):
        return None
    bare = _QUOTED_RE.sub("'", text)
    return None if _BLOCK_RE.search(bare) else bare


def _line_end(command: str, pos: int) -> int:
    line = _LINE_RE.match(command, pos)
    return line.end() if line else pos  # always matches; the type checker cannot tell


def _taken_as_text(before: str, after: str, rest: str) -> bool:
    """Whether a ``"$(cat <<`` heredoc is the text of a ``gh``/``git`` option whose output goes nowhere else."""
    head, tail = _AS_TEXT_RE.fullmatch(before), _plain(rest)
    bare = _plain(head[1]) if head else None
    return (bare is not None and tail is not None and not after.strip() and not re.search(r"[|>]", tail)
            and bool(_TEXT_OPTION_RE.fullmatch(re.split(r"[;&|]", bare)[-1])))


def _only_used_as_text(file: str, rest: str) -> bool:
    """Whether every command in *rest* that names the written *file* is one that does not run it."""
    name = (re.findall(r"[\w.-]+", file) or [file])[-1]
    named = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
    return all(_FILE_USE_RE.match(part) and not re.search(r"[$<>]\(|[`#\\]", part)
               for part in re.split(r"[;&|\n]", rest.replace("\\\n", "")) if named.search(part))


def _copied_bodies(command: str) -> list[tuple[str, int, int, int, list[str]]]:
    """``(commands before it on its line, line start, body start, body end, files written)`` of each heredoc
    that is only copied."""
    found: list[tuple[str, int, int, int, list[str]]] = []
    pos = 0
    while pos < len(command) and len(found) < _MAX_BODIES:
        if comment := _COMMENT_RE.match(command, pos):
            pos = comment.end() + 1
            continue
        end = _line_end(command, pos)
        line = command[pos:end].replace("\\\n", "")
        heredoc = _HEREDOC_RE.fullmatch(line)
        if heredoc is None:
            if _plain(line) is None:
                break
            pos = end + 1
            continue
        before, dash, _quote, delimiter, after = heredoc.groups()
        close = re.compile(rf"^{chr(9) + '*' if dash else ''}{re.escape(delimiter)}$", re.MULTILINE).search(command, end + 1)
        if close is None:
            break  # no end line: everything after the opener is body
        stop = close.end()
        copy, tail = _COPY_RE.fullmatch(before), _COPY_TAIL_RE.fullmatch(after)
        if copy and tail and _plain(copy[1]) is not None:
            found.append((copy[1], pos, end + 1, close.start(), [file for file in (copy[2], copy[3], tail[1]) if file]))
        elif ((shut := re.compile(r'\n[ \t]*\)"(?=\s|\Z)').match(command, stop))
              # Inside `$( )` bash ends the heredoc at `EOF)` too, and what follows runs.
              and not re.compile(rf"^\t*{re.escape(delimiter)}.*\)", re.MULTILINE).search(command, end + 1, close.start())
              and _taken_as_text(before, after, command[shut.end():_line_end(command, shut.end())].replace("\\\n", ""))):
            found.append((before, pos, end + 1, close.start(), []))
            stop = shut.end()
        else:
            break
        pos = stop
    return found


def elide_heredoc_bodies(command: str) -> str:
    """``command`` for a shortened preview: the start of each long copied heredoc body and ``…`` in place of
    the rest. A body a shell runs or expands is part of what is being approved, so any doubt leaves it whole.
    Display only: the caller still treats any difference from ``command`` as a cut preview."""
    shown = rest = command  # `rest` loses the shortened bodies: only a body still in view can name a file it runs
    for before, line, start, end, files in reversed(_copied_bodies(command)):
        kept = "".join(part[:_KEEP_CHARS] + "\n" for part in command[start:end].split("\n")[:_KEEP_LINES]) + "…\n"
        others = f"{rest[:line]}{before}\n{rest[end:]}"
        if len(kept) < end - start and all(_only_used_as_text(file, others) for file in files):
            shown = shown[:start] + kept + shown[end:]
            rest = rest[:start] + rest[end:]
    return shown
