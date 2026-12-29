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

from approval.detection.patterns import (
    _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _mask_quoted_prose,
    _shell_command_segment, _shell_segment_tokens,
)
from hermes_cli.config import cfg_get, load_config_readonly

INSTRUCTION_FILE_WRITE_DESCRIPTION = "write to an agent instruction file (AGENTS.md, CLAUDE.md, SOUL.md, .cursorrules)"

_NAMES = frozenset({"agents.md", "claude.md", "soul.md", ".cursorrules"})
_NAME_RE = re.compile("|".join(map(re.escape, sorted(_NAMES))), re.IGNORECASE)
# A redirection whose target is the file as a whole shell word, with or without a directory:
# `>> docs/AGENTS.md`, not `> AGENTS.md.bak` or `> myagents.md`.
_REDIRECT_RE = re.compile(
    rf'''>[>|]?\s*["']?(?:[^\s"'`;|&<>()]*/)?(?:{_NAME_RE.pattern})["']?(?=[\s;&|<>)`]|$)''', re.IGNORECASE)
_COPY_TOOLS = frozenset({"cp", "mv", "install", "ln"})
_IN_PLACE_EDITORS = frozenset({"sed", "perl", "ruby"})
# `-i`, `-i.bak`, `-pi`, `-ni`, `--in-place[=SUFFIX]`. Only letters that take no value may come before
# the `i`, so `-Mstrict` and `-e'...i...'` are not in-place flags; `-I dir` differs by case.
_IN_PLACE_FLAG_RE = re.compile(r'-[acdlnprsStTuUwWXzE0-9]*i|--in-place\b')


def _gate_enabled() -> bool:
    """``security.protected_instruction_files``; on when the setting cannot be read, like the file-tool gate."""
    try:
        return cfg_get(load_config_readonly(), "security", "protected_instruction_files", default=True) is not False
    except Exception:  # health: allow BLE001 -- any failure to read the setting keeps the rule on
        return True


def _is_instruction_file(word: str) -> bool:
    return os.path.basename(word).lower() in _NAMES


def _operands(args: list[str]) -> list[str]:
    """``args`` without redirections, which the tokenizer hands over as `2`, `>`, `file`."""
    kept: list[str] = []
    words = iter(args)
    for word in words:
        if word and not word.strip("<>"):
            if kept and (kept[-1].isdigit() or kept[-1] == "&"):
                kept.pop()
            next(words, None)
        else:
            kept.append(word)
    return kept


def _program_writes(name: str, args: list[str]) -> bool:
    """Whether program ``name`` writes an instruction file named in its own arguments."""
    if name == "tee":
        return any(map(_is_instruction_file, args))
    if name in _COPY_TOOLS:
        # Only the destination (last operand) is written: `cp AGENTS.md /tmp/copy` reads the file.
        return bool(args) and _is_instruction_file(args[-1])
    return (name in _IN_PLACE_EDITORS and any(map(_IN_PLACE_FLAG_RE.match, args))
            and any(map(_is_instruction_file, args)))


def instruction_file_write_findings(command: str):
    """Yield the rule when one detection variant writes an instruction file through the shell."""
    names = [match.start() for match in _NAME_RE.finditer(command)]
    if not names or not _gate_enabled():
        return
    # A `>` inside quotes is prose (a commit message); a quoted file name after a real `>` is still the target.
    masked = _mask_quoted_prose(command)
    found = any(masked[match.start()] == ">" for match in _REDIRECT_RE.finditer(command))
    for span in () if found else _iter_shell_command_word_spans(command):
        start, word = span[0], span[2]
        name = os.path.basename(_deobfuscate_shell_word_for_detection(word)).lower()
        # A program after the last mention cannot name the file: its arguments are not read, so a long
        # command that mentions one early is not re-read once per program word.
        if start < names[-1] and (name == "tee" or name in _COPY_TOOLS or name in _IN_PLACE_EDITORS):
            args = (_shell_segment_tokens(_shell_command_segment(command, start), 0) or [])[1:]
            found = found or _program_writes(name, _operands(args))
    if found:
        yield INSTRUCTION_FILE_WRITE_DESCRIPTION
