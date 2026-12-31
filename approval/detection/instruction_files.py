"""Shell writes to the agent-instruction files the file tools guard (AGENTS.md, CLAUDE.md, SOUL.md,
.cursorrules, in any directory).

``write_file`` and ``patch`` ask a person before changing one of these, because their text steers later
sessions. A redirect, ``tee``, ``cp``/``mv``/``install``/``ln``, an in-place ``sed``/``perl``/``ruby`` edit or
an output option (``curl -o``) reaches the same file from the terminal, so those spellings ask like a
write to ``~/.bashrc``: an ordinary approval rule that ``--yolo``, a saved "always" answer and ``approvals.cron_mode: approve``
cover. ``security.protected_instruction_files: false`` turns it off together with the file-tool gate.

This is heuristic hardening of the in-process approval gate, not a security boundary.
"""
import os
import re
from bisect import bisect_left

from approval.detection.output_options import OUTPUT_OPTION_TOOLS, output_operands
from approval.detection.parser_budget import _scan_shell, charge
from approval.detection.patterns import (
    INSTRUCTION_FILE_WRITE_DESCRIPTION, _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _shell_command_segment,
    _shell_segment_tokens,
)
from hermes_cli.config import cfg_get, load_config_readonly

_NAMES = frozenset({"agents.md", "claude.md", "soul.md", ".cursorrules"})
_NAME_RE = re.compile("|".join(map(re.escape, sorted(_NAMES))), re.IGNORECASE)
# The operator of a redirection. Like the `~/.bashrc` rule this tries every `>`, quoted or not: the
# detector's variants have lost their escapes, so quote state cannot say which `>` is prose, and a
# wrong guess would hide a real write. Only the arrows `->` and `=>` are left out.
_REDIRECT_RE = re.compile(r'(?<![-=])>[>|&]?[ \t]*')
_MAX_TARGET = 1024  # characters read after one operator, so many `>` in a long command stay cheap
_WORD_END = frozenset(" \t\r\n;&|<>()")
_AFTER_CLOSING_QUOTE = _WORD_END | set(",:}]'\"")
# The copy tools, each with the short options that take a value: it is neither a source nor the destination.
_COPY_TOOLS = {"cp": "St", "mv": "St", "ln": "St", "install": "Stmog"}
_COPY_VALUE_OPTIONS = frozenset({
    "--suffix", "--sparse", "--no-preserve", "--mode", "--owner", "--group", "--strip-program"})
# A destination that is a directory whatever is on disk: `x/`, `.`, `..`, a home, the working directory, a
# Hermes home. A bare name (`cp src/AGENTS.md docs`) may as well be a new file, so it is not one.
_DIRECTORY_RE = re.compile(
    r'(?:.*/)?\.{0,2}|(?:~[^/]*|\$\{?HOME\}?)(?:/\.hermes(?:/profiles/[^/]+)?)?'
    r'|\$\{?HERMES_HOME\}?(?:/profiles/[^/]+)?|\$\{?PWD\}?|\$\(pwd\)|`pwd`')
# `-i`, `-i.bak`, `-pi`, `-ni`, `--in-place[=SUFFIX]`. Before the `i` only letters that take no value in that
# program, so `perl -Mstrict`, `ruby -rtime` and `-e'...i...'` are not in-place flags; `-I dir` differs by case.
# Without group 1 a match is an option whose value is the next word.
_IN_PLACE_EDITORS = {
    "sed": re.compile(r"(-[acdlnprsStTuUwWXzE0-9]*i|--in-place\b)"),
    "perl": re.compile(r"-[acdlnpsStTuUwWX0-9]*(?:(i)|[eEI]$)"),
    "ruby": re.compile(r"-[acdlnpsSUwW0-9]*(?:(i)|[eEIrCX]$)|--(?:(?:(?:ex|in)ternal-)?encoding|(?:en|dis)able)$"),
}
_PROGRAMS = _COPY_TOOLS.keys() | _IN_PLACE_EDITORS.keys() | OUTPUT_OPTION_TOOLS | {"tee"}
_PROCESS_SUBSTITUTION_RE = re.compile(r"[<>]\(")
_QUOTING = str.maketrans("", "", "'\"\\")


def _gate_enabled() -> bool:
    """``security.protected_instruction_files``; on when the setting cannot be read, like the file-tool gate."""
    try:
        return cfg_get(load_config_readonly(), "security", "protected_instruction_files", default=True) is not False
    except Exception:  # health: allow BLE001 -- any failure to read the setting keeps the rule on
        return True


def _is_instruction_file(word: str) -> bool:
    return os.path.basename(word).lower() in _NAMES


def _redirect_target(text: str) -> str:
    """The word a redirection writes, read from just after its operator. When that ``>`` was itself
    quoted, the next quote closes it: a blank, operator, closing bracket, `,`, `:` or another quote
    follows, or the file name is already complete."""
    end, opened = 0, None
    for kind, i, j, quote in _scan_shell(text, subst="uq", brace=True):
        if quote is None and (
                (kind == "char" and text[i] in _WORD_END)
                or (kind == "quote" and (text[j:j + 1] in _AFTER_CLOSING_QUOTE or _is_instruction_file(text[:i])))
                or (text[i] == "`" and text[j:j + 1] != "/")):  # not a directory, so it closes an outer span
            break
        end = j
        if kind == "quote":
            opened = i if quote is None else None
    if opened is not None:  # never closed, so a stray quote: the word ends at the next blank or operator
        end = next((k for k in range(opened, end) if text[k] in _WORD_END), end)
    return _deobfuscate_shell_word_for_detection(text[:end])


def _without_redirections(args: list[str]) -> list[str]:
    """``args`` without redirections; the tokenizer hands `2>log` over as `2`, `>`, `log`."""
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


def _hide_process_substitutions(command: str, start: int) -> str:
    """The command at ``start`` and the text after it, each `<(...)` and `>(...)` replaced by a path like the
    one the shell passes for it: one operand, whose inner words and `)` are not the command's own. Unchanged
    when one never closes: an escaped `\\>\\(` has lost its backslashes here."""
    kept, done, depth, inside = [], start, 0, False
    for kind, i, j, quote in _scan_shell(command, start, subst="uq", brace=True, comments=True):
        if kind != "char" or quote is not None:
            continue
        if inside:
            depth += (command[i] == "(") - (command[i] == ")")
            if not depth:
                inside, done = False, j
        elif _PROCESS_SUBSTITUTION_RE.match(command, i):
            kept += [command[done:i], "/dev/fd/63"]
            inside = True
        elif command[i] in ";\n)" or command.startswith(("&&", "||"), i):
            break  # past the command: saves the rest of the scan
    return command[start:] if inside else "".join(kept) + command[done:]


def _command_text(command: str, start: int) -> str:
    """The text of the command at ``start``, with its process substitutions as single operands."""
    segment = _shell_command_segment(command, start)
    if _PROCESS_SUBSTITUTION_RE.search(segment):  # its `)`, or a separator inside it, may have ended the segment
        segment = _shell_command_segment(_hide_process_substitutions(command, start), 0)
    return segment


def _quote_substitutions(segment: str) -> str:
    """``segment`` with every `$(date +%F)` quoted, so the tokenizer keeps it inside the word it belongs to."""
    parts: list[str] = []
    for kind, i, j, quote in _scan_shell(segment, subst="uq"):
        text = segment[i:j]
        if kind == "subst":
            text = text.translate(_QUOTING)
            text = text if quote else f'"{text}"'
        parts.append(text)
    return "".join(parts)


def _copy_targets(name: str, words: list[str]) -> list[str]:
    """The operands of copy tool ``name`` whose names it may write: its destination (`cp AGENTS.md /tmp/copy`
    only reads the file), or every operand when the sources go into a directory."""
    files: list[str] = []
    into_directory = False
    remaining = iter(words)
    for word in remaining:
        if word == "--":  # only operands follow
            files.extend(remaining)
        elif word.startswith("--"):
            flag, attached, _ = word.partition("=")
            directory_flag = flag.startswith("--t")  # --target-directory, which GNU lets one shorten
            into_directory |= directory_flag
            if not attached and (directory_flag or flag in _COPY_VALUE_OPTIONS):
                next(remaining, None)
        elif word.startswith("-"):
            # The first option with a value ends a cluster: the rest of the word, or the next word, is that value.
            taker = next((i for i, letter in enumerate(word) if letter in _COPY_TOOLS[name]), None)
            into_directory |= taker is not None and word[taker] == "t"
            if taker == len(word) - 1:
                next(remaining, None)
        else:
            files.append(word)
    if len(files) == 2 and _DIRECTORY_RE.fullmatch(files[1]):
        into_directory = True
    return files if into_directory or len(files) > 2 else files[-1:]


def _edits_in_place(name: str, words: list[str]) -> bool:
    """Whether editor ``name`` gets an in-place flag. perl and ruby stop reading options at the script, whose
    own arguments follow; sed takes options after its files too."""
    flag = _IN_PLACE_EDITORS[name]
    if name == "sed":
        return any(map(flag.match, words))
    remaining = iter(words)
    for word in remaining:
        if word in ("-", "--") or not word.startswith("-"):
            return False
        if match := flag.match(word):
            if match[1]:
                return True
            next(remaining, None)
    return False


def _program_writes(name: str, segment: str) -> bool:
    """Whether program ``name`` writes an instruction file named in its own command ``segment``."""
    args = (_shell_segment_tokens(segment, 0) or [])[1:]
    whole = (_shell_segment_tokens(_quote_substitutions(segment), 0) or [])[1:]
    if name in OUTPUT_OPTION_TOOLS:  # redirections stay in: a quoted `sort -t '>'` separator looks the same here
        return any(_is_instruction_file(path) for path, _ in output_operands(name, whole))
    operands = _without_redirections(whole)
    if name in _COPY_TOOLS:
        return any(map(_is_instruction_file, _copy_targets(name, operands)))
    # The words inside a substitution count here too: `sed -i s/a/b/ $(grep -l a AGENTS.md README.md)` edits them.
    # The last one still has the closing bracket or backtick on it.
    return (name == "tee" or _edits_in_place(name, operands)) and any(
        _is_instruction_file(word.rstrip(")`")) for word in _without_redirections(args) + operands
        if not word.startswith("-"))


def instruction_file_write_findings(command: str):
    """Yield the rule when one detection variant writes an instruction file through the shell."""
    names = [match.start() for match in _NAME_RE.finditer(command)]
    if not names or not _gate_enabled():
        return
    for operator in _REDIRECT_RE.finditer(command):
        start = operator.end()
        upcoming = bisect_left(names, start)
        if upcoming < len(names) and names[upcoming] < start + _MAX_TARGET and _is_instruction_file(
                _redirect_target(command[start:start + _MAX_TARGET])):
            yield INSTRUCTION_FILE_WRITE_DESCRIPTION
            return
    programs = [(span[0], os.path.basename(_deobfuscate_shell_word_for_detection(span[2])).lower())
                for span in _iter_shell_command_word_spans(command)]
    for start, name in programs:
        # A program after the last mention cannot name the file: its arguments are not read, so a long
        # command that mentions one early is not re-read once per program word.
        if start < names[-1] and name in _PROGRAMS:
            segment = _command_text(command, start)
            charge(len(segment))  # the tokenizer's pass over it, so many programs in one long command stay bounded
            if _program_writes(name, segment):
                yield INSTRUCTION_FILE_WRITE_DESCRIPTION
                return
