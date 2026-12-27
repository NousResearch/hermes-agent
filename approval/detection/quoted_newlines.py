"""Quote-aware newline masking for :mod:`approval.detection.patterns` (detection-only, no approval state)."""

from approval.detection.parser_budget import _scan_shell


def _mask_quoted_newlines(command: str) -> str:
    """Replace raw newlines inside single/double quotes with a space (detection-only).
    A quoted newline is DATA to the shell, yet the flat ``_CMDPOS`` class treats every raw ``\\n``
    as a command start, so multi-line quoted arguments (commit messages, heredoc text) tripped the
    hardline blocklist when a data line began with e.g. ``sudo reboot``. Quote tracking mirrors
    ``_iter_shell_command_starts``. Unquoted newlines pass through and ``_mark_command_starts``
    still re-inserts newlines at genuine starts; an unclosed quote absorbs following newlines
    exactly as the shell would, so masking them cannot hide a runnable command."""
    if "\n" not in command and "\r" not in command:
        return command
    return _mask_quoted_newlines_span(command, 0, len(command))


def _mask_quoted_newlines_span(command: str, start: int, end: int) -> str:
    """``_mask_quoted_newlines`` over ``command[start:end]``. A ``$(...)`` / backtick substitution
    inside double quotes is EXECUTABLE, not data: its body is re-scanned with a fresh quote state so a
    newline that separates commands inside it survives as a command boundary. Masking it as quoted
    data turned ``"$(grep x f\nreboot)"`` into ``... f reboot)``, which no later stage can tell from an
    operand; the pre-fix scanner only caught it by refusing the whole command as malformed."""
    out: list[str] = []
    for kind, i, j, quote in _scan_shell(command, start, end, subst="q", comments=True):
        if kind == "subst":
            # j is the index just past the closer; keep the opener and closer, recurse into the body.
            body_start = i + (2 if command.startswith("$(", i) else 1)
            body_end = j - 1
            out.append(command[i:body_start])
            out.append(_mask_quoted_newlines_span(command, body_start, body_end))
            out.append(command[body_end:j])
        elif quote and kind == "char" and command[i] in "\r\n":  # a CR too: PowerShell rules treat it as a break
            out.append(" ")
        else:
            out.append(command[i:j])
    return "".join(out)


def _clobber_as_plain_redirect(command: str) -> str:
    """Spell bash's noclobber-overriding ``>|`` as ``>``, the form every redirect rule anchors on.
    Only an operator the shell would act on: quoted text, comments, an escaped ``\\>`` and a literal
    heredoc body stay as they are. A backslash-newline between ``>`` and ``|`` is no separator to bash."""
    from approval.detection.wrappers import literal_heredoc_bodies

    if ">" not in command or "|" not in command:
        return command
    bars = _clobber_bars(command, 0, len(command))
    literal = literal_heredoc_bodies(command) if bars else []
    pieces, cursor = [], 0
    for at in bars:
        if not any(start <= at < end for start, end in literal):
            pieces.append(command[cursor:at])
            cursor = at + 1
    return "".join(pieces) + command[cursor:]


def _clobber_bars(command: str, start: int, end: int) -> list[int]:
    """Offsets of each ``|`` that belongs to a ``>|`` operator in ``command[start:end]``."""
    bars: list[int] = []
    after_redirect = False
    for kind, i, j, quote in _scan_shell(command, start, end, subst="q", comments=True):
        if kind == "subst":  # runs even inside double quotes, with its own quote state
            bars += _clobber_bars(command, i + (2 if command.startswith("$(", i) else 1), j - 1)
        elif after_redirect and kind == "esc" and command[i:j] == "\\\n":
            continue
        elif after_redirect and kind == "char" and quote is None and command[i] == "|":
            bars.append(i)
        after_redirect = kind == "char" and quote is None and command[i] == ">"
    return bars
