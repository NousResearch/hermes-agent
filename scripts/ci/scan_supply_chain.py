#!/usr/bin/env python3
"""Scan a PR's added lines for critical supply-chain indicators and unbounded PyPI deps.

Run by two steps of ``.github/workflows/repo-guards.yml`` on pull requests, with the PR's base
and head commits in ``_HERMES_PR_BASE_SHA`` and ``_HERMES_PR_HEAD_SHA`` (a stale event base is
replaced by the checked-out merge's verified base parent; see ``pr_base``). Each subcommand appends ``found=true|false`` to
``$GITHUB_OUTPUT`` and, on a finding, writes the report that
``scripts/ci/review_status.py emit`` publishes:

    python3 scripts/ci/scan_supply_chain.py patterns            # $RUNNER_TEMP/supply-chain-findings.md
    python3 scripts/ci/scan_supply_chain.py dependency-bounds   # $RUNNER_TEMP/supply-chain-unbounded.txt

``patterns`` is a narrow, high-signal scanner: only critical indicators of supply chain attacks
(the litellm-style payloads). Low-signal heuristics were removed on purpose because they fired
on nearly every PR and trained reviewers to ignore the scanner; keep it ruthlessly narrow.
Both diff base...head, from the merge base, so only changes this PR introduces are judged, not
changes that landed on main after the PR branched off. An added line that the same diff also
removes from a file of the same name is a moved line and is not judged; see ``numbered_added_lines``.
"""

from __future__ import annotations

import argparse
import functools
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

LOCKFILE_EXCLUDES = (":!uv.lock", ":!*.lock", ":!pnpm-lock.yaml", ":!yarn.lock")
MAX_MATCHES = 10


@dataclass(frozen=True)
class Indicator:
    heading: str
    explanation: str
    patterns: tuple[re.Pattern[str], ...]  # every pattern must match the added line


# Calls that turn encoded or compressed data back into code, beyond the three base64 ones that have
# their own indicator. Names only decoders: a plain ``.decode()`` or ``encoding=`` is on ordinary
# subprocess lines.
DECODERS = (r"base64\.(?:standard_b64decode|b85decode|a85decode|z85decode|b32decode|b32hexdecode|b16decode)"
            r"|(?:bytes|bytearray)\.fromhex|binascii\.(?:unhexlify|a2b_\w+)|codecs\.decode"
            r"|(?:zlib|gzip|bz2|lzma)\.decompress")

# The builtin exec/eval, not the tail of ``literal_eval(`` or a method such as ``model.eval(``.
# In a script held in a string a name can follow an escape, as in ``"import x\nexec(...)"``.
# A method call counts when the line names builtins before it, whatever stands in between.
ESCAPE = r"\\(?:[nrtfv]|[0-7]{1,3}|x[0-9a-f]{2}|u[0-9a-f]{4}|U[0-9a-f]{8})"
EXEC_CALL = rf"(?:(?<![\w.])|{ESCAPE}|(?:(?<!\w)|{ESCAPE})_*builtins.*\.)(?:exec|eval)\("

INDICATORS = (
    Indicator(
        "### 🚨 CRITICAL: base64 decode + exec/eval combo",
        "Base64-decoded strings passed directly to exec/eval — the signature of hidden "
        "credential-stealing payloads.",
        (re.compile(r"base64\.(b64decode|decodebytes|urlsafe_b64decode)", re.IGNORECASE),
         re.compile(r"exec\(|eval\(", re.IGNORECASE)),
    ),
    Indicator(
        "### 🚨 CRITICAL: encoded or compressed data + exec/eval combo",
        "Decoded or decompressed data passed directly to exec/eval — the signature of hidden "
        "credential-stealing payloads.",
        (re.compile(DECODERS, re.IGNORECASE),
         re.compile(EXEC_CALL, re.IGNORECASE)),
    ),
    Indicator(
        "### 🚨 CRITICAL: exec/eval looked up by name on builtins",
        "Fetching exec or eval from builtins with a string hides the call from a search for it.",
        # ``__builtins__`` is a dict in an imported module, so the dict lookups count too. A plain
        # ``builtins["exec"]`` does not (any table can have that name, as for a shell), nor does
        # ``getattr(moves.builtins, "exec")``, a line of the ``six`` module that gets vendored.
        (re.compile(
            r"(?:getattr\([^,]{0,80}(?<![\w.])(?:__builtins__|builtins)[\"'\])\s]*,\s*"
            r"|(?:__builtins__[\"'\])\s]*(?:\.__dict__\s*)?|builtins[\"'\])\s]*\.__dict__\s*"
            r"|vars\([^,]{0,80}(?<![\w.])builtins[\"'\])\s]*)"
            r"(?:\[|\.get\()\s*)[\"'](?:exec|eval)[\"']"),),
    ),
    Indicator(
        "### 🚨 CRITICAL: subprocess with encoded/obfuscated command",
        "Subprocess calls whose command strings are encoded or compressed are a strong "
        "indicator of payload execution.",
        (re.compile(r"subprocess\.(Popen|call|run)\s*\("),
         re.compile(DECODERS + r"|base64|\\x[0-9a-f]{2}|chr\(", re.IGNORECASE)),
    ),
)

# A dep spec with ``>=`` and no ``,<`` ceiling (the pattern cannot match one); git+ URLs (commit
# SHAs) and comments never match.
# The workflow's ERE spelled the extras group ``\[[^\]]*\]``; in a POSIX bracket the backslash is
# literal, so that is one non-backslash character then ``]*``. Kept as is: an extras group matches
# only when it holds one character (``"a[b]>=2"``, not ``"pkg[extra]>=1"``).
UNBOUNDED_DEP = re.compile(r'"[a-zA-Z0-9_-]+(?:\[[^\\]\]*\])?>=[ 0-9.]+"')


def _git_out(*args: str) -> str | None:
    result = subprocess.run(("git", *args), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, timeout=60, check=False)
    return result.stdout.decode("utf-8", "replace").strip() if result.returncode == 0 else None


def _is_ancestor(old: str, new: str) -> bool:
    return subprocess.run(("git", "merge-base", "--is-ancestor", old, new), stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                          check=False).returncode == 0


@functools.cache
def pr_base() -> str:
    """The base commit to diff the PR head against.

    ``pull_request.base.sha`` is the base tip GitHub recorded on the event, and it goes stale: a PR
    rebased onto a newer main keeps an older ``base.sha``, so base...head pulls in every main
    commit between the two. The checked-out synthetic merge (refs/pull/N/merge) has the base tip
    GitHub actually merged into as its first parent. That parent is used only when every check
    holds: HEAD is the event's merge commit (``GITHUB_SHA``), it has exactly two parents, the
    second is the exact event head, the first is on ``origin/$BASE_REF`` and descends from the
    event base. Otherwise the event base is kept, whose diff only ever covers more, never less.
    """
    event_base, head = os.environ["_HERMES_PR_BASE_SHA"], os.environ["_HERMES_PR_HEAD_SHA"]
    merge, base_ref = os.environ.get("GITHUB_SHA", ""), os.environ.get("BASE_REF", "")
    parents = (_git_out("rev-list", "--parents", "-n", "1", "HEAD") or "").split()
    trusted = (len(parents) == 3 and bool(merge) and parents[0] == merge and parents[2] == head
               and bool(base_ref) and _is_ancestor(parents[1], f"refs/remotes/origin/{base_ref}")
               and _is_ancestor(event_base, parents[1]))
    if not trusted:
        return event_base
    if parents[1] != event_base:
        print(f"::notice::Event base {event_base} is stale; diffing against the merge's base "
              f"parent {parents[1]}.")
    return parents[1]


def _pr_range() -> str:
    return f"{pr_base()}...{os.environ['_HERMES_PR_HEAD_SHA']}"


def _git_diff(*args: str) -> str:
    """``git diff`` output; a failure (base or head unavailable) fails the guard, never an empty diff."""
    result = subprocess.run(("git", "diff", *args), stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            timeout=300, check=False)
    if result.returncode != 0:
        print(f"::error::git diff {' '.join(args)} failed (exit {result.returncode}); the PR diff "
              "could not be scanned.")
        raise SystemExit(1)
    return result.stdout.decode("utf-8", "surrogateescape")


def pr_diff(*pathspec: str) -> str:
    """Three-dot diff of the PR."""
    return _git_diff("--no-renames", _pr_range(), "--", *pathspec)


def pr_renames(*pathspec: str) -> dict[str, str]:
    """Map ``old_path -> new_path`` for files git rename detection identifies in the PR."""
    tokens = _git_diff("-M", "--name-status", "-z", _pr_range(), "--", *pathspec).split("\0")
    renames: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        status = tokens[i]
        if not status:
            i += 1
        elif status.startswith(("R", "C")) and i + 2 < len(tokens):
            if status.startswith("R"):
                renames[tokens[i + 1]] = tokens[i + 2]
            i += 3
        else:
            i += 2
    return renames


def _diff_path(header: str) -> str:
    """Path from a ``diff --git a/<p> b/<p>`` header (both halves equal under ``--no-renames``)."""
    rest = header.removeprefix("diff --git ")
    if rest.startswith('"'):
        parts = rest.split('" "')
        if len(parts) == 2:
            raw = parts[1].rstrip('"').removeprefix("b/")
            return raw
    half = rest.split(" b/", 1)
    return half[1] if len(half) == 2 else rest


def numbered_added_lines(diff: str, renames: dict[str, str] | None = None) -> list[str]:
    """``grep -n '^+'`` over the diff, less the lines the PR only moved.

    The diff has no rename detection, so a moved file is all removed lines at its old path and all
    added lines at its new one. An added line is left out when the diff also removes a line with
    the same text from a file of the same name (or from an old path git ``-M`` identified as
    renamed to this file), once per removed line. A copy whose source keeps the line, a second
    copy of a moved file, and text taken from an unrelated file are still judged.
    """
    rename_map = renames or {}
    lines = diff.split("\n")
    keys, name = [], ""
    for line in lines:
        if line.startswith("diff --git "):
            path = _diff_path(line)
            target = rename_map.get(path, path)
            name = target.rsplit("/", 1)[-1].rstrip('"')
        keys.append((name, line[1:]))
    removed = Counter(key for key, line in zip(keys, lines) if line.startswith("-"))
    added = []
    for number, (key, line) in enumerate(zip(keys, lines), 1):
        if not line.startswith("+"):
            continue
        if removed[key]:
            removed[key] -= 1
        else:
            added.append(f"{number}:{line}")
    return added


def critical_findings(diff: str, renames: dict[str, str] | None = None) -> str:
    added = numbered_added_lines(diff, renames=renames)
    findings = ""
    for indicator in INDICATORS:
        hits = [line for line in added if all(p.search(line) for p in indicator.patterns)]
        if hits:
            matches = "\n".join(hits[:MAX_MATCHES])
            findings += (f"\n{indicator.heading}\n{indicator.explanation}\n\n**Matches:**\n"
                         f"```\n{matches}\n```\n")
    return findings


def unbounded_dependencies(diff: str) -> list[str]:
    added = [line for line in diff.split("\n") if line.startswith("+") and not line.startswith("+++")]
    return [match for line in added for match in UNBOUNDED_DEP.findall(line)]


def _set_found(found: bool) -> None:
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
        fh.write(f"found={'true' if found else 'false'}\n")


def _write_report(name: str, text: str) -> None:
    Path(os.environ["RUNNER_TEMP"], name).write_text(text + "\n", encoding="utf-8",
                                                     errors="surrogateescape")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan a PR diff for supply-chain risks.")
    parser.add_argument("scan", choices=("patterns", "dependency-bounds"))
    args = parser.parse_args(argv)
    if args.scan == "patterns":
        report = critical_findings(
            pr_diff(".", *LOCKFILE_EXCLUDES),
            renames=pr_renames(".", *LOCKFILE_EXCLUDES),
        )
        report_name = "supply-chain-findings.md"
    else:
        report = "\n".join(unbounded_dependencies(pr_diff("pyproject.toml")))
        report_name = "supply-chain-unbounded.txt"
    _set_found(bool(report))
    if report:
        _write_report(report_name, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
