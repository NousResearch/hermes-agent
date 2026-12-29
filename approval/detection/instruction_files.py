"""Shell writes to the agent-instruction files the file tools guard (AGENTS.md, CLAUDE.md, SOUL.md,
.cursorrules, in any directory).

``write_file`` and ``patch`` ask a person before changing one of these, because their text steers later
sessions. A redirect, ``tee``, ``cp``/``mv``/``install``/``ln`` or an in-place ``sed``/``perl``/``ruby``
edit reaches the same file from the terminal, so those spellings ask like a write to ``~/.bashrc``: an
ordinary approval rule that ``--yolo``, a saved "always" answer and ``approvals.cron_mode: approve``
cover. ``security.protected_instruction_files: false`` turns it off together with the file-tool gate.

This is heuristic hardening of the in-process approval gate, not a security boundary.
"""
import os
import re

from approval.detection.parser_budget import charge
from approval.detection.patterns import (
    _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _shell_command_segment,
    _shell_segment_tokens,
)
from hermes_cli.config import cfg_get, load_config_readonly

INSTRUCTION_FILE_WRITE_DESCRIPTION = "write to an agent instruction file (AGENTS.md, CLAUDE.md, SOUL.md, .cursorrules)"

_NAMES = frozenset({"agents.md", "claude.md", "soul.md", ".cursorrules"})
_NAME_RE = re.compile("|".join(map(re.escape, sorted(_NAMES))), re.IGNORECASE)
# A redirection and the word it writes. Like the `~/.bashrc` rule this reads every `>`, quoted or not:
# the detector's variants have lost their escapes, so quote state cannot say which `>` is prose, and a
# wrong guess would hide a real write. Only the arrows `->` and `=>` are left out. The word is read
# from the operator on, so a quoted or substituted directory (`>> "$REPO"/AGENTS.md`) is part of it.
_REDIRECT_RE = re.compile(
    r'''(?<![-=])>[>|&]?[ \t]*((?:[^\s"'`;|&<>()$]|\$(?!\()|"[^"]*"|'[^']*'|\$\([^()]*\))+)''')
_COPY_TOOLS = frozenset({"cp", "mv", "install", "ln"})
_IN_PLACE_EDITORS = frozenset({"sed", "perl", "ruby"})
_PROGRAMS = _COPY_TOOLS | _IN_PLACE_EDITORS | {"tee"}
# `-i`, `-i.bak`, `-pi`, `-ni`, `--in-place[=SUFFIX]`. Before the `i` only letters that take no value in
# sed or perl, so `-Mstrict` and `-e'...i...'` are not in-place flags; `-I dir` differs by case.
_IN_PLACE_FLAG_RE = re.compile(r'-[acdlnprsStTuUwWXzE0-9]*i|--in-place\b')


def _gate_enabled() -> bool:
    """``security.protected_instruction_files``; on when the setting cannot be read, like the file-tool gate."""
    try:
        return cfg_get(load_config_readonly(), "security", "protected_instruction_files", default=True) is not False
    except Exception:  # health: allow BLE001 -- any failure to read the setting keeps the rule on
        return True


def _is_instruction_file(word: str) -> bool:
    return os.path.basename(word.replace('"', "").replace("'", "")).lower() in _NAMES


def _operands(args: list[str]) -> list[str]:
    """``args`` without options and redirections; the tokenizer hands `2>log` over as `2`, `>`, `log`."""
    kept: list[str] = []
    words = iter(args)
    for word in words:
        if word and not word.strip("<>"):
            if kept and (kept[-1].isdigit() or kept[-1] == "&"):
                kept.pop()
            next(words, None)
        elif not word.startswith("-"):
            kept.append(word)
    return kept


def _program_writes(name: str, args: list[str]) -> bool:
    """Whether program ``name`` writes an instruction file named in its own arguments."""
    files = _operands(args)
    if name in _COPY_TOOLS:
        # Only the destination is written: `cp AGENTS.md /tmp/copy` reads the file, and with
        # `-t DIR` every operand is a source.
        into_directory = any(word == "-t" or word.startswith("--target-directory") for word in args)
        return bool(files) and not into_directory and _is_instruction_file(files[-1])
    return (name == "tee" or any(map(_IN_PLACE_FLAG_RE.match, args))) and any(map(_is_instruction_file, files))


def instruction_file_write_findings(command: str):
    """Yield the rule when one detection variant writes an instruction file through the shell."""
    names = [match.start() for match in _NAME_RE.finditer(command)]
    if not names or not _gate_enabled():
        return
    if any(_is_instruction_file(target) for target in _REDIRECT_RE.findall(command)):
        yield INSTRUCTION_FILE_WRITE_DESCRIPTION
        return
    programs = [(span[0], os.path.basename(_deobfuscate_shell_word_for_detection(span[2])).lower())
                for span in _iter_shell_command_word_spans(command)]
    for start, name in programs:
        # A program after the last mention cannot name the file: its arguments are not read, so a long
        # command that mentions one early is not re-read once per program word.
        if start < names[-1] and name in _PROGRAMS:
            segment = _shell_command_segment(command, start)
            charge(len(segment))  # the tokenizer's pass over it, so many programs in one long command stay bounded
            if _program_writes(name, (_shell_segment_tokens(segment, 0) or [])[1:]):
                yield INSTRUCTION_FILE_WRITE_DESCRIPTION
                return
