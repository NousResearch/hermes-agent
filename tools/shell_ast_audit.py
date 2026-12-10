"""Structural shell audit — stdlib-only port of OpenHands software-agent-sdk
``sdk/security/shell_parser.py`` + ``defense_in_depth/shell_semantics.py`` (theirs
uses tree-sitter-bash; Hermes keeps zero new dependencies and parses with quote/paren
aware scanning + shlex).

Analyzes pipeline stages, wrappers (sudo/env), ``$(...)``/backtick substitutions
(recursively), ``cmd -c`` payloads, heredoc bodies (newline-separated stages) and
``eval`` of tainted variables. Detector IDs follow the OpenHands taxonomy:
``exec.net.curl_pipe_exec`` / ``exec.net.wget_pipe_exec`` / ``exec.pipe_to_shell`` /
``exec.substitution_in_pipe`` / ``exec.destruct.rm_rf`` / ``exec.destruct.sudo_rm`` /
``exec.destruct.mkfs`` / ``exec.destruct.dd_raw_disk`` / ``exec.code.eval_call``.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field

from tools.security_risk import SecurityRisk

_SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "ash", "fish"}
_FETCHERS = {"curl", "wget"}
_WRAPPERS = {"sudo", "doas", "env", "nice", "nohup", "time"}
_DESTRUCT_TARGETS = {"/", "/*", "~", "$HOME", "*", "${HOME}"}
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_]\w*)=")

_HIGH_DETECTORS = {
    "exec.net.curl_pipe_exec",
    "exec.net.wget_pipe_exec",
    "exec.destruct.rm_rf",
    "exec.destruct.sudo_rm",
    "exec.destruct.mkfs",
    "exec.destruct.dd_raw_disk",
    "exec.code.eval_call",
}
_MEDIUM_DETECTORS = {"exec.pipe_to_shell", "exec.substitution_in_pipe"}


@dataclass
class ShellScan:
    risk: SecurityRisk
    detectors: list[str] = field(default_factory=list)


def _split_segments(command: str) -> tuple[list[str], list[str]]:
    """Split on top-level separators only (quote- and paren-aware). Returns
    (segments, separators) with len(separators) == len(segments) - 1."""
    segs: list[str] = []
    seps: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    depth = 0
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if quote:
            cur.append(c)
            if c == quote and (i == 0 or command[i - 1] != "\\"):
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
            cur.append(c)
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            cur.append(c)
            cur.append(command[i + 1])
            i += 2
            continue
        if c == "(":
            depth += 1
            cur.append(c)
            i += 1
            continue
        if c == ")":
            depth = max(0, depth - 1)
            cur.append(c)
            i += 1
            continue
        two = command[i : i + 2]
        if depth == 0 and two in ("||", "&&"):
            segs.append("".join(cur))
            seps.append(two)
            cur = []
            i += 2
            continue
        if depth == 0 and two in ("<<", ">>", ">&"):
            cur.append(two)
            i += 2
            continue
        if depth == 0 and c in "|&;\n":
            segs.append("".join(cur))
            seps.append(c)
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    segs.append("".join(cur))
    return segs, seps


def _words(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _strip_wrappers(words: list[str]) -> tuple[list[str], bool]:
    sudo = False
    words = list(words)
    while words and os.path.basename(words[0]) in _WRAPPERS:
        if os.path.basename(words[0]) == "sudo":
            sudo = True
        words.pop(0)
        while words and _ASSIGN_RE.match(words[0]):
            words.pop(0)
    return words, sudo


def _substitutions(text: str) -> list[str]:
    """Inner commands of ``$(...)`` and backticks (one level; callers recurse)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "$" and i + 1 < n and text[i + 1] == "(":
            depth = 1
            j = i + 2
            while j < n and depth:
                if text[j] == "(":
                    depth += 1
                elif text[j] == ")":
                    depth -= 1
                j += 1
            if depth == 0:
                out.append(text[i + 2 : j - 1])
                i = j
                continue
            i += 2
            continue
        if text[i] == "`":
            j = text.find("`", i + 1)
            if j > 0:
                out.append(text[i + 1 : j])
                i = j + 1
                continue
        i += 1
    return out


def _rm_recursive_force(words: list[str]) -> bool:
    flags = "".join(w.lstrip("-") for w in words[1:] if w.startswith("-") and not w.startswith("--"))
    long_flags = {w for w in words[1:] if w.startswith("--")}
    return ("r" in flags and "f" in flags) or ("--recursive" in long_flags and "--force" in long_flags)


def scan_shell_command(command: str, _depth: int = 0) -> ShellScan:
    if not command or not command.strip():
        return ShellScan(SecurityRisk.UNKNOWN, [])
    detectors: list[str] = []

    def add(det: str) -> None:
        if det not in detectors:
            detectors.append(det)

    segs, seps = _split_segments(command)

    # Tainted variables: assignments whose value holds a network-fetching substitution.
    tainted: set[str] = set()
    for seg in segs:
        m = _ASSIGN_RE.match(seg)
        if m and ("$(" in seg or "`" in seg):
            if any(("curl" in s or "wget" in s) for s in _substitutions(seg)):
                tainted.add(m.group(1))

    for idx, seg in enumerate(segs):
        words = _words(seg)
        words, sudo = _strip_wrappers(words)
        if not words:
            continue
        base = os.path.basename(words[0])
        prev_pipe = idx > 0 and seps[idx - 1] == "|"

        # Fetch piped into a shell, possibly several stages downstream.
        if base in _FETCHERS:
            for j in range(idx + 1, len(segs)):
                if seps[j - 1] != "|":
                    break
                w2, _ = _strip_wrappers(_words(segs[j]))
                if w2 and os.path.basename(w2[0]) in _SHELLS:
                    add(f"exec.net.{base}_pipe_exec")
                    break
        # Generic pipe into an interpreter (e.g. cat file | sh).
        if prev_pipe and base in _SHELLS:
            add("exec.pipe_to_shell")
        # Substitution used as a pipeline stage.
        if prev_pipe and ("$(" in seg or "`" in seg):
            add("exec.substitution_in_pipe")
        # cmd -c "payload": analyze the payload as its own command.
        if len(words) >= 3 and words[1] in ("-c", "-lc", "--command"):
            sub = scan_shell_command(words[2], _depth + 1)
            for d in sub.detectors:
                add(d)
        # Destructive verbs.
        if base == "rm" and _rm_recursive_force(words) and any(w in _DESTRUCT_TARGETS for w in words[1:]):
            add("exec.destruct.rm_rf")
            if sudo:
                add("exec.destruct.sudo_rm")
        if base.startswith("mkfs"):
            add("exec.destruct.mkfs")
        if base == "dd" and any(a.startswith("of=/dev/") for a in words[1:]):
            add("exec.destruct.dd_raw_disk")
        # eval of a tainted variable or of a live substitution.
        if base == "eval":
            if ("$(" in seg or "`" in seg) or any(f"${v}" in seg or "$v" in seg for v in tainted):
                add("exec.code.eval_call")

    # Recurse into substitutions (e.g. echo $(curl x | sh)).
    if _depth < 3:
        for seg in segs:
            for inner in _substitutions(seg):
                sub = scan_shell_command(inner, _depth + 1)
                for d in sub.detectors:
                    add(d)

    if any(d in _HIGH_DETECTORS for d in detectors):
        risk = SecurityRisk.HIGH
    elif any(d in _MEDIUM_DETECTORS for d in detectors):
        risk = SecurityRisk.MEDIUM
    else:
        risk = SecurityRisk.LOW
    return ShellScan(risk, detectors)
