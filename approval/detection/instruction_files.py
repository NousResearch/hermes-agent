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

from approval.detection.parser_budget import _scan_shell
from approval.detection.patterns import (
    _contains_shell_carrier, _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans,
    _read_shell_word, _shell_command_segment, _shell_segment_tokens,
)
from approval.detection.shell_heredoc import heredoc_body_spans
from approval.detection.wrappers import literal_heredoc_bodies
from hermes_cli.config import cfg_get, load_config_readonly

INSTRUCTION_FILE_WRITE_DESCRIPTION = "write to an agent instruction file (AGENTS.md, CLAUDE.md, SOUL.md, .cursorrules)"

_NAMES = frozenset({"agents.md", "claude.md", "soul.md", ".cursorrules"})
_NAME_RE = re.compile("|".join(map(re.escape, sorted(_NAMES))), re.IGNORECASE)
_COPY_TOOLS = frozenset({"cp", "mv", "install", "ln"})
_IN_PLACE_EDITORS = frozenset({"sed", "perl", "ruby"})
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
    return os.path.basename(word).lower() in _NAMES


def _redirect_targets(command: str, start: int = 0, end: int | None = None):
    """``(offset, target word)`` of each `>` the shell acts on: not in quotes or a comment, but also
    inside a quoted `$(...)` or backtick span, which runs."""
    for kind, i, j, quote in _scan_shell(command, start, end, subst="q", comments=True):
        if kind == "subst":
            yield from _redirect_targets(command, i + 1, j - 1)
        elif kind == "char" and quote is None and command[i] == ">":
            # `>|` and `>&` name their target after one more character.
            word_start, word_end, _ = _read_shell_word(command, j + (command[j:j + 1] in ("|", "&")))
            yield i, command[word_start:word_end if end is None else min(word_end, end)]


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
    # A heredoc body is text (a commit message, a file's content), also one `cat` copies inside a
    # `$(...)`, unless a shell or `eval` in the command may be reading it.
    bodies = [] if _contains_shell_carrier(command) else literal_heredoc_bodies(command) + (heredoc_body_spans(command) or [])

    def is_text(offset: int) -> bool:
        return any(body_start <= offset < body_end for body_start, body_end in bodies)

    for offset, target in _redirect_targets(command):
        if not is_text(offset) and _is_instruction_file(_deobfuscate_shell_word_for_detection(target)):
            yield INSTRUCTION_FILE_WRITE_DESCRIPTION
            return
    for span in _iter_shell_command_word_spans(command):
        start, word = span[0], span[2]
        name = os.path.basename(_deobfuscate_shell_word_for_detection(word)).lower()
        # A program after the last mention cannot name the file: its arguments are not read, so a long
        # command that mentions one early is not re-read once per program word.
        if start < names[-1] and not is_text(start) and (name == "tee" or name in _COPY_TOOLS or name in _IN_PLACE_EDITORS):
            args = (_shell_segment_tokens(_shell_command_segment(command, start), 0) or [])[1:]
            if _program_writes(name, args):
                yield INSTRUCTION_FILE_WRITE_DESCRIPTION
                return
