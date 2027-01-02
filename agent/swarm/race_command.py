"""Which files does a score command name? An attempt may not change them, and they must come from its checkout.

The command is a line for the shell, so this reads it generously: every piece of it that is a file of
the starting commit counts. What only looks like one and cannot be placed is refused, never skipped.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Iterator, Sequence
from fnmatch import fnmatchcase
from pathlib import Path, PurePath

from agent.i18n import t
from agent.swarm.race_tree import RaceError, Repo

# The folder the command runs in, so what follows is a path relative to it.
_HERE = re.compile(r"(?:\$PWD|\$\{PWD\}|\$\(pwd\)|`pwd`)/")
_SHELL = "();<>|&`\n"
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def named_files(repo: Repo, command: str, protect: Sequence[str],
                editable: Sequence[str]) -> tuple[list[str], list[str]]:
    """Files an attempt may not change -> ``(repository paths, files no checkout has)``.

    Everything *command* and *protect* name, minus *editable* (the command may name the very file to
    improve: ``python slow.py``). Raises :class:`RaceError` when a named file would not come from the
    attempt's checkout.
    """
    return _Reader(repo, editable).read(command, protect)


class _Reader:
    def __init__(self, repo: Repo, editable: Sequence[str]) -> None:
        self.repo, self.root = repo, os.path.realpath(repo.root)
        self.files, self.folders = repo.tracked(repo.start)
        self.known = self.files | self.folders
        self.free = {self._inside(path) for path in editable}
        self.found: dict[str, None] = {}  # every repository path named, the editable ones too
        self.outside: dict[str, None] = {}

    def read(self, command: str, protect: Sequence[str]) -> tuple[list[str], list[str]]:
        try:
            words = list(_words(_HERE.sub("", command)))
        except ValueError as exc:
            raise RaceError(t("swarm_race.error.bad_command", error=exc)) from exc
        # `cd bench && python3 run.py`: a name may belong to any folder named with it.
        bases = [self.repo.subdir or "."]
        for word in words:
            for piece in _pieces(word):
                bases += [path for base in bases
                          if (path := _join(base, piece)) in self.folders | {"."} and path not in bases]
        for word in words:
            self._name(word, bases, modules="-m" in words)
        for path in protect:
            self._protect(path)
        self._refuse_unplaced(command)
        return [path for path in self.found if path not in self.free], list(self.outside)

    def _inside(self, path: str) -> str | None:
        """*path* as the user typed it -> relative to the root; None when it is outside the repository."""
        full = os.path.join(self.root, self.repo.subdir, os.path.expanduser(path))
        for candidate in (os.path.normpath(full), os.path.realpath(full)):
            relative = os.path.relpath(candidate, self.root) if _same_drive(candidate, self.root) else ".."
            if PurePath(relative).parts[:1] != ("..",):
                return PurePath(relative).as_posix()
        return None

    def _add(self, path: str) -> None:
        self.found[path] = None
        full = os.path.join(self.root, path)
        if os.path.islink(full) and (target := self._inside(os.path.realpath(full))) in self.files:
            self.found[target] = None  # what a link points to does the scoring

    def _name(self, word: str, bases: Sequence[str], *, modules: bool) -> None:
        option = word.partition("=")[2] if word.startswith("-") else ""
        for piece in _pieces(word):
            if os.path.isabs(piece):
                self._absolute(piece)
                continue
            # A folder counts where the command works on it, not in `PYTHONPATH=src`.
            known = self.known if piece in (word, option) else self.files
            hits = [path for base in bases for path in self._matches(base, piece, modules) if path in known]
            for path in hits:
                self._add(path)
            if not hits:
                self._untracked(_join(self.repo.subdir, piece), piece)

    def _matches(self, base: str, piece: str, modules: bool) -> Iterator[str]:
        path = _join(base, piece)
        if path not in ("", "."):
            yield path
        if re.search(r"[*?[]", piece) and piece.strip("*?[]"):  # a bare star is arithmetic more often than a file
            yield from (name for name in self.files if _globs(name, path))
        elif modules and _DOTTED.fullmatch(piece):  # python -m pkg.bench, unittest pkg.tests.Case
            parts = piece.split(".")
            yield from (_join(base, "/".join(parts[:end]) + ".py") for end in range(1, len(parts) + 1))

    def _absolute(self, piece: str) -> None:
        path = self._inside(piece)
        if path is not None and (path == "." or path in self.files or path in self.folders):
            here = PurePath(os.path.relpath(path, self.repo.subdir or ".")).as_posix()
            raise RaceError(t("swarm_race.error.absolute_path", path=piece, relative=here))
        if os.path.isfile(piece):
            self.outside[piece] = None  # also a local tool in the repository, such as .venv/bin/python

    def _untracked(self, path: str, piece: str) -> None:
        full = os.path.join(self.root, path)
        if PurePath(path).parts[:1] == ("..",) or not os.path.isfile(full):
            return
        if not any(path == entry or path.startswith(entry + "/") for entry in self.repo.provided(self.repo.start)):
            raise RaceError(t("swarm_race.error.not_committed", path=piece))
        self.outside[full] = None  # from .worktreeinclude: every checkout gets the user's own

    def _protect(self, word: str) -> None:
        path = self._inside(word)
        full = os.path.join(self.root, self.repo.subdir, os.path.expanduser(word))
        if path in self.files or path in self.folders:
            self._add(path)
        elif path is None and os.path.isfile(full):
            self.outside[os.path.normpath(full)] = None
        elif path not in (None, ".") and os.path.isfile(full):
            self._untracked(path, word)
        else:
            raise RaceError(t("swarm_race.error.no_such_file", path=word))

    def _refuse_unplaced(self, command: str) -> None:
        """The command holds the name of a repository file, in a form none of the above could follow."""
        placed = {PurePath(path).name for path in [*self.found, *self.outside, *filter(None, self.free)]}
        for path in sorted(self.files):
            name = PurePath(path).name
            if name not in command or name in placed:
                continue
            before = r"(?<![\w.-])" if "." in name.strip(".") else "(?<=/)"  # a plain word is a file only in a path
            if re.search(rf"{before}{re.escape(name)}(?![\w-]|\.\w)", command):
                raise RaceError(t("swarm_race.error.unclear_file", path=path))


def _words(text: str) -> Iterator[str]:
    """The words of a shell line, operators split off, and the words inside a quoted command too."""
    lexer = shlex.shlex(text, posix=True, punctuation_chars=_SHELL)
    lexer.whitespace_split = True
    lexer.commenters = ""  # a # may be anything; what follows it still names files
    for word in lexer:
        yield word
        if word != text and re.search(rf"[\s{re.escape(_SHELL)}]", word) and word.strip(_SHELL):
            try:
                yield from _words(word)
            except ValueError:  # an apostrophe in a quoted text
                yield from word.split()


def _pieces(word: str) -> dict[str, None]:
    """What in *word* may be a path: all of it, or a part (``--in=a``, ``a.py::test``, ``@a``, ``-fa``)."""
    parts = [word, *re.split(r"::|[=:,@]", word), word.partition("=")[2]]
    if re.match(r"-\w.", word):
        parts.append(word[2:])
    return dict.fromkeys(os.path.expandvars(os.path.expanduser(part)) for part in parts if part and "\0" not in part)


def _join(base: str, path: str) -> str:
    return PurePath(os.path.normpath(os.path.join(base, path))).as_posix()


def _globs(name: str, pattern: str) -> bool:
    """Like the shell: a star does not cross a slash."""
    names, patterns = name.split("/"), pattern.split("/")
    return len(names) == len(patterns) and all(map(fnmatchcase, names, patterns))


def _same_drive(one: str, other: str) -> bool:
    return Path(one).drive.lower() == Path(other).drive.lower()
