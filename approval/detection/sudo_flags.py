"""The sudo privilege-flag rule: ``-s`` / ``-a`` / ``--stdin`` / ``--askpass`` in sudo's OWN options.

A regex over the rest of the line cannot tell sudo's flags from the wrapped command's: a lazy
``[^;|&\\n]*?`` span read ``sudo -n hubctl ps -a`` as a privilege chain because of ps's ``-a``, and
bounding that span backtracked badly on long option runs. So the rule walks sudo's option run
positionally instead, over the shared wrapper grammar in :mod:`approval.detection.wrappers`
(``_option_kind`` / ``_short_bundle`` / ``_long_option``), and stops at the command word: everything
after it is the wrapped command's argv.

The walk is a token scan, not a command-position scan, so a wrapper in front
(``timeout 5 sudo -s``, ``env X=1 sudo -S``) still puts sudo's flags in view. ``sudo -S`` is also
the password-guessing guard's input (:mod:`approval.detection.sudo_stdin`); that guard owns the
blocking decision, this rule owns the approval prompt for the other privilege flags.
"""

import re

from approval.detection.patterns import (
    _deobfuscate_shell_word_for_detection, _iter_top_level_shell_segments, _shell_segment_tokens,
)
from approval.detection.wrappers import _long_option, _option_kind, _short_bundle

SUDO_PRIVILEGE_FLAG_DESCRIPTION = "sudo with privilege flag (stdin/askpass/shell/list)"
SUDO_COMBINED_FLAG_DESCRIPTION = "sudo with combined-flag privilege escalation"

# Long options the rule looks for, after sudo's unambiguous-prefix resolution (`--st` -> `--stdin`).
# `--set-home` and `--shell` are NOT privilege flags for this rule, and neither shares the prefix.
_PRIVILEGE_LONG_OPTIONS = frozenset({"--stdin", "--askpass"})
# `s` (shell) and `a` (askpass/auth type) inside a short bundle; `-H` (set-HOME) stays distinct from
# `-h` (--host) because the option tables are case-sensitive.
_PRIVILEGE_SHORT_FLAGS = frozenset("sa")

# Redirection operators as `_shell_segment_tokens` (punctuation_chars="<>") returns them: standalone
# tokens, an optional fd number before them and a target word after.
_REDIRECT_OPERATOR_RE = re.compile(r"^(?:>>|<<|<>|>&|<&|>\||>|<)$")

# A command can only spell sudo when, with quotes and escapes removed, it names sudo: this cost gate
# keeps a 24k-line heredoc body out of the lexer.
_SUDO_SPELLING_HINT_RE = re.compile(r"[\\'\"]")


def _without_redirections(tokens: list[str]) -> list[str]:
    """Drop redirections and their targets: `sudo 2>/dev/null -S id` redirects, then sets sudo's flags."""
    kept: list[str] = []
    index = 0
    while index < len(tokens):
        if index + 1 < len(tokens) and tokens[index].isdigit() and _REDIRECT_OPERATOR_RE.match(tokens[index + 1]):
            index += 3  # fd number, operator, target
            continue
        if _REDIRECT_OPERATOR_RE.match(tokens[index]):
            index += 2  # operator, target
            continue
        kept.append(tokens[index])
        index += 1
    return kept


def _sudo_own_flag(args: list[str]) -> str | None:
    """Description of the first privilege-relevant flag in sudo's OWN option run, else ``None``.

    The run ends at ``--``, at ``-`` or at the first token that is not an option: that token is the
    command word, whose flags are its own (`ps -a` is not sudo's ``-a``). An option that takes an
    operand consumes it (``-u root``, ``--close-from 3``, the glued ``-uroot``), so an operand is
    never read as a flag. Short flags fold case (``-S``/``-s``, ``-A``/``-a``); the operand tables
    do not, which keeps ``-H`` (set-HOME) from swallowing the next word as ``-h``'s value.
    """
    index = 0
    while index < len(args):
        token = args[index]
        if token in ("--", "-") or not token.startswith("-"):
            return None
        folded = token.lower()
        if folded in ("-s", "-a"):
            return SUDO_PRIVILEGE_FLAG_DESCRIPTION
        if folded.startswith("--"):
            if _long_option("sudo", folded.partition("=")[0]) in _PRIVILEGE_LONG_OPTIONS:
                return SUDO_PRIVILEGE_FLAG_DESCRIPTION
        else:
            flags, owner, _ = _short_bundle("sudo", token)
            # `-las` is `-l` then `-a` (auth type) with its value glued on; `-nS` is `-n -S`.
            if owner == "-a" or not _PRIVILEGE_SHORT_FLAGS.isdisjoint(flags.lower()):
                return SUDO_COMBINED_FLAG_DESCRIPTION
        if "=" not in token and _option_kind("sudo", token) is not None:
            index += 2
            continue
        index += 1
    return None


def sudo_own_flag_findings(command: str):
    """Yield the privilege-flag finding for every ``sudo`` word in a top-level shell segment."""
    if "sudo" not in _SUDO_SPELLING_HINT_RE.sub("", command).lower():
        return
    for segment in _iter_top_level_shell_segments(command):
        tokens = _shell_segment_tokens(segment, 0)
        if not tokens:
            continue
        tokens = _without_redirections(tokens)
        for position, token in enumerate(tokens[:-1]):
            name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(token))[-1].lower()
            if name != "sudo":
                continue
            finding = _sudo_own_flag(tokens[position + 1:])
            if finding:
                yield finding
            break
