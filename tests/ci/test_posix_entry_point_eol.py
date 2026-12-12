"""The POSIX entry points must check out with LF, whatever ``core.autocrlf`` says.

``* text=auto`` defers to ``core.autocrlf``, and the git build Hermes bundles ships
``core.autocrlf=true`` in its own system config, so on a Windows machine an extension-less
``#!/bin/sh`` script is checked out with a CR at every line end. ``sh`` then reads a command
substitution spanning lines as unterminated and quits before a single lint runs:

    -u: -c: line 2: unexpected EOF while looking for matching `)'

and the lefthook pre-commit job, every ``just`` recipe and ``scripts/hermes-python`` go down
with it — a checkout that cannot lint or commit, on the platform the repo supports. ``*.sh``
is pinned; the entry points without that extension are not, and neither is the s6-rc
``type``/``run`` layout, where a trailing CR also corrupts ``longrun``. Only an explicit
``eol=lf`` rule survives an ``autocrlf=true`` checkout.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: A first line naming an interpreter the file is handed to: `#!/bin/sh`, `#!/usr/bin/env
#: bash`, `#!/usr/bin/env python3`, `#!/command/with-contenv bash`. Rust's `#![allow(…)]`
#: inner attributes start with `#!` too and are not entry points.
SHEBANG = re.compile(rb"^#!.*(\b(ba|da|z|k|c)?sh\b|\bpython[0-9.]*\b)")


def _git(*args: str, cwd: Path, stdin: bytes | None = None) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "CORE_"))}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    proc = subprocess.run(["git", *args], cwd=cwd, env=env, input=stdin, capture_output=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, (args, proc.stderr.decode(errors="replace"))
    return proc.stdout


def _entry_points(repo: Path) -> list[str]:
    """Tracked files whose first index line names an interpreter.

    ``git grep --cached`` reads the index, so a worktree checked out with CR cannot hide the
    very files this audits; ``-z`` keeps names with spaces and quotes intact.
    """
    raw = _git("grep", "--cached", "-I", "-z", "-n", "-m", "1", "-E", "^#!", "--", ".", cwd=repo)
    # `-z` puts NUL after the path and the line number but not after the matched line, so each
    # content field carries the next path after its newline.
    tokens = raw.split(b"\0")
    found, path, i = [], (tokens[0] if tokens else b""), 1
    while path and i + 1 < len(tokens):
        lineno, rest = tokens[i], tokens[i + 1]
        line, _, next_path = rest.partition(b"\n")
        if lineno == b"1" and SHEBANG.match(line):
            found.append(path.decode("utf-8", "replace"))
        path, i = next_path, i + 2
    return sorted(set(found))


def _eol(repo: Path, paths: list[str]) -> dict[str, str]:
    raw = _git("check-attr", "--stdin", "-z", "eol", cwd=repo,
               stdin="\0".join(paths).encode() + b"\0")
    recs = raw.split(b"\0")  # path \0 attribute \0 value \0 …
    return {recs[i].decode("utf-8", "replace"): recs[i + 2].decode()
            for i in range(0, len(recs) - 2, 3) if recs[i]}


def test_every_interpreter_entry_point_is_pinned_to_lf():
    """One unpinned entry point is one broken checkout on an autocrlf=true machine."""
    unpinned = sorted(p for p, eol in _eol(REPO, _entry_points(REPO)).items() if eol != "lf")
    assert unpinned == []


def test_an_unpinned_script_gains_cr_and_a_pinned_one_does_not(tmp_path):
    """The mechanism, on a repo of our own: `text=auto` follows autocrlf, `eol=lf` does not."""
    def checkout(extra_attr: str) -> bytes:
        src = tmp_path / ("pinned" if extra_attr else "blind")
        src.mkdir()
        _git("init", "-q", cwd=src)
        _git("config", "user.email", "t@l", cwd=src)
        _git("config", "user.name", "t", cwd=src)
        (src / ".gitattributes").write_text("* text=auto\n" + extra_attr)
        # a command substitution across lines: the shape `sh` refuses when CR turns up in it
        (src / "entry").write_bytes(b"#!/bin/sh\nif test -f a; then\n  echo $(echo ok)\nfi\n")
        _git("add", ".", cwd=src)
        _git("commit", "-q", "-m", "c", cwd=src)
        clone = src.parent / (src.name + "-clone")
        _git("-c", "core.autocrlf=true", "clone", "-q", str(src), str(clone), cwd=tmp_path)
        return (clone / "entry").read_bytes()

    assert b"\r\n" in checkout(""), "autocrlf=true must reproduce the CRLF checkout"
    assert b"\r\n" not in checkout("entry text eol=lf")
