"""Which files a shell command prints: the operands of its file readers (moved from agent.redact).

Terminal redaction asks two things of them: is one a secret-bearing file (agent.redact decides, per operand),
and does the command print a file at all, in which case its lines are that file's text and not a program's output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from agent.redact_command_segments import _piped_command_segments


@dataclass(frozen=True)
class _Reader:
    """How one reader's arguments read. Only short options are known: the separate value of an unknown
    long option counts as an operand, which keeps the command a file read."""

    values: str = ""  # options whose value is the rest of the word, else the next word
    program: str = ""  # those of ``values`` that give the pattern or program
    silent: str = ""  # options with which no text of the file reaches stdout
    silent_long: tuple[str, ...] = ()
    # Filter readers take a PATTERN/program as their first operand unless a ``program`` option gave it; only
    # the operands after it are files, so ``grep .bashrc app.py`` must not gate on the pattern.
    pattern_first: bool = False
    tree: str | None = ""  # options that search the working tree when no file is named; None: always
    rev_paths: bool = False  # ``git show REV:path``: the file is what follows the colon


_PLAIN = _Reader()
_HEAD = _Reader(values="nc")
_GREP = _Reader(values="efmABCdD", program="ef", silent="qlLc", pattern_first=True, tree="rR", silent_long=(
    "--quiet", "--silent", "--count", "--files-with-matches", "--files-without-match"))
_AWK = _Reader(values="fvFe", program="fe", pattern_first=True)
# Commands that read file contents to stdout, plus the filter readers (``grep``/``awk``/``sed``)
# the model reaches for on config files. A secret-bearing target (``.env`` per AGENTS.md,
# a shell rc/profile, Hermes' own ``config.yaml`` where ``hermes mcp add --env`` writes
# tokens) is a credential dump, so the ENV/YAML assignment pass must run. Arbitrary
# ``config.yaml`` / source files stay on the code_file path (``MAX_TOKENS: 100``).
_FILE_READ_COMMANDS = {
    **dict.fromkeys(("cat", "type", "bat", "less", "more", "nl", "zcat", "tac", "view", "batcat", "get-content", "gc"), _PLAIN),
    "head": _HEAD, "tail": _HEAD, "grep": _GREP, "egrep": _GREP, "fgrep": _GREP, "awk": _AWK, "mawk": _AWK, "gawk": _AWK,
    "rg": replace(_GREP, values="efgtTmABCdjMEr", silent="qlc", tree=None, silent_long=(*_GREP.silent_long, "--count-matches")),
    "sed": _Reader(values="efl", program="ef", silent="i", silent_long=("--in-place",), pattern_first=True),
}
# The readers added with the argument parsing: the loose reading of ``_loose_operands`` never applied to them.
_PARSED_ONLY = frozenset({"egrep", "fgrep", "rg", "mawk", "gawk"})
_GIT_READ_COMMANDS = {"show": _Reader(rev_paths=True), "grep": replace(_GREP, tree=None, silent_long=(*_GREP.silent_long, "--name-only"))}
# PowerShell binds a parameter value with a colon: ``Get-Content -Path:~\_netrc`` (also via the
# ``cat``/``type``/``gc`` aliases). Not applied to the pattern-first filters, whose positional count matters.
_PS_COLON_PARAM_RE = re.compile(r"-[A-Za-z]+:(.+)")
# Not shlex: it mangles Windows paths (``C:\Users\...\.env``). Quotes, ``$(...)`` and backticks keep a word together; a
# redirection operator is a token of its own wherever it stands (``cat a.txt>b.txt``, ``2>/dev/null cat a.txt``).
# ``\"`` ends a double-quoted word only when no later quote can (``"C:\dir\"``). A quote that never closes is dropped, not
# the words after it.
_TOKEN_RE = re.compile(
    r"""(?P<fd>\d+|&)?(?P<op>>>?|<<<|<<-?|<(?!\())(?P<dup>&[\d-]*)?"""
    r"""|(?:\$\(\([^()]*\)\)|[$<>]\([^()]*\)|`[^`]*`|[<>]\(|\\[\\'"()]|[^\s'"<>&]|'[^']*'|"(?:[^"\\]|\\\\|\\"(?=[^"]*")|\\(?!\\|"(?=[^"]*")))*")+""")
# ``--regexp`` / ``--expression`` / ``--file`` and their abbreviations give the pattern or program.
_PROGRAM_LONG_RE = re.compile(r"--(?:reg\w*|exp\w*|file?)")


@dataclass(frozen=True)
class _Read:
    """One reader segment of a command."""

    operands: tuple[str, ...]  # the files it names, redirection targets included
    prints: bool  # text of a file reaches stdout


def _spec(words: list[str]) -> tuple[_Reader | None, list[str]]:
    """The reader ``words`` runs, with its arguments. ``git -C dir show ...`` is read past git's own options."""
    name = words[0].rsplit("/", 1)[-1].lower() if words else ""
    if name != "git":
        return _FILE_READ_COMMANDS.get(name), words[1:]
    at = 1
    while at < len(words) and words[at].startswith("-"):
        at += 2 if words[at] in ("-C", "-c", "--git-dir", "--work-tree") else 1
    return _GIT_READ_COMMANDS.get(words[at] if at < len(words) else ""), words[at + 1:]


def _takes_program_file(words: list[str]) -> bool:
    """``grep -f <(program) app.py``: the patterns come from ``<(...)``, the text still from the file. (Not asked
    for ``<(a | b)``: the splitter cuts it at the pipe, so the file is not among these words.)"""
    spec = _spec(words)[0]
    return spec is not None and "f" in spec.program and bool(re.fullmatch(r"-\w*f|--file", words[-1]))


def _redirections(segment: str) -> tuple[list[str], list[tuple[str, str]]]:
    """The words of ``segment`` without its redirections, and those as (kind, target): ``in`` a file read
    through stdin, ``err`` a file stderr is written to, and ``off`` when no file text can reach stdout: stdout
    goes to a file, or stdin is given in the command (here-document, here-string, ``<(program)``)."""
    words, moved = [], []
    tokens = _TOKEN_RE.finditer(segment)
    for token in tokens:
        if token["op"] is None:
            if token[0].startswith("<(") and not (token[0].endswith(")") and _takes_program_file(words)):
                moved += [("off", word) for word in (token[0], *token[0][2:].rstrip(")").split())]
            else:
                words.append(token[0])
        elif token["dup"] in (None, "&"):  # not ``2>&1`` / ``>&-``: those move a stream, they name no file
            after = next(tokens, None)
            target = after[0] if after else ""
            if token["op"] == "<" and not target.startswith("<("):
                kind = "in"
            else:
                kind = "off" if token["fd"] in (None, "1", "&") else "err"
            moved.append((kind, target))
    return words, moved


def _short_options(spec: _Reader, word: str) -> set[str]:
    """What ``-rn`` / ``-es/q/`` / ``-i.bak`` says. The letters after one that takes a value are that value."""
    said = set()
    for at, letter in enumerate(word[1:], 1):
        if letter in spec.values:
            said |= {"program"} if letter in spec.program else set()
            if at == len(word) - 1:
                said.add("skip")
            break
        if letter in spec.silent:
            said.add("silent")
            break
        if letter in (spec.tree or ""):
            said.add("tree")
    return said


def _file_operands(spec: _Reader, words: list[str]) -> tuple[list[str], set[str]]:
    """The files among a reader's ``words``, and what its options said (``silent``, ``tree``)."""
    operands: list[str] = []
    said: set[str] = set() if spec.tree is not None else {"tree"}
    skip = False
    for at, word in enumerate(words):
        if skip:
            skip = False
        elif word == "--":
            operands += words[at + 1:]
            break
        elif not word.startswith("-"):
            operands.append(word)
        elif word.startswith("--"):
            name = word.split("=")[0]
            if spec.program and _PROGRAM_LONG_RE.fullmatch(name):
                said.add("program")
            elif any(option.startswith(name) for option in spec.silent_long):  # ``--quiet``, ``--qui``
                said.add("silent")
            elif "recursive" in name:
                said.add("tree")
        elif not spec.pattern_first and (found := _PS_COLON_PARAM_RE.fullmatch(word)):
            operands.append(found.group(1))
        else:
            now = _short_options(spec, word)
            skip = "skip" in now
            said |= now
    if spec.pattern_first and "program" not in said:
        operands = operands[1:]
    if spec.rev_paths:
        operands = [word.rsplit(":", 1)[1] for word in operands if ":" in word]
    return operands, said


def read_in(segment: str, piped: bool = False) -> _Read | None:
    """The file read ``segment`` (one command of a pipeline) makes, None when it runs no reader. It prints
    file text only when it names a file or searches the tree (``grep -rn KEY``) without a ``silent`` option.
    Not when a pipe feeds it (``env | grep -m 1 KEY`` filters that pipe), when its input is a here-document
    or a program's output, or when its stdout goes to a file (``cat > app.py <<EOF``)."""
    words, moved = _redirections(segment)
    spec, args = _spec(words)
    if spec is None:
        return None
    operands, said = _file_operands(spec, args)
    kinds = {kind for kind, _ in moved}
    reads_file = bool(operands) or "in" in kinds or "tree" in said
    return _Read(operands=(*operands, *(target for _, target in moved)),
                 prints=reads_file and not piped and "silent" not in said and "off" not in kinds)


def _reads(command: str | None) -> list[_Read]:
    if not command or not isinstance(command, str):
        return []
    return [read for piped, seg in _piped_command_segments(command) if (read := read_in(seg, piped))]


def _loose_operands(command: str) -> list[list[str]]:
    """What a reader's operands were before its arguments were parsed: every word of its ``| ; &`` segment
    that is no option, the lines after it and here-document bodies included. Kept for the secret-file check,
    which so still sees a file named behind a wrapper on a later line (``cat a.md`` newline ``sudo cat .env``)."""
    found = []
    for _, seg in _piped_command_segments(command, lines=False):
        words = seg.split()
        name = words[0].rsplit("/", 1)[-1].lower()
        spec = _FILE_READ_COMMANDS.get(name)
        if spec and name not in _PARSED_ONLY:
            plain = []
            for word in words[1:]:
                colon = None if spec.pattern_first else _PS_COLON_PARAM_RE.fullmatch(word)
                if colon or not word.startswith("-"):
                    plain.append(colon.group(1) if colon else word)
            found.append(plain[spec.pattern_first:])
    return found


def file_read_operands(command: str | None) -> list[list[str]]:
    """The words of ``command`` that may name a file a reader reads, one list per reader: the parsed operands
    of each reader, then the loose ones (``_loose_operands``)."""
    if not command or not isinstance(command, str):
        return []
    return [list(read.operands) for read in _reads(command)] + _loose_operands(command)


def prints_a_file(command: str | None) -> bool:
    """True when a reader in ``command`` prints a file's text to stdout (see ``read_in``)."""
    return any(read.prints for read in _reads(command))
