"""Shutdown or reboot sent to another machine over ``ssh`` (approval prompt, not the hardline floor).

The hardline floor protects the machine Hermes runs on, so the text ssh hands to a remote shell is
not floored. Powering off another machine is still a step the user should see first: the remote
command is read the way ssh builds it (arguments after the host, joined with spaces) and checked
against the local power rules, so their wrappers, paths and the ``sudo -l`` listing excuse apply.
"""

import re
import shlex

# Hardline descriptions that mean "power off / restart the machine".
POWER_DESCRIPTIONS = frozenset({
    "system shutdown/reboot", "init 0/6 (shutdown/reboot)", "systemctl poweroff/reboot", "telinit 0/6 (shutdown/reboot)",
})
# OpenSSH options that take a value (ssh(1) SYNOPSIS); every other letter is a flag.
_SSH_VALUE_OPTIONS = frozenset("BbcDEeFIiJLlmOoPpQRSWw")
_POWER_WORD_RE = re.compile(r"(?<![\w.-])(?:reboot|poweroff|shutdown|halt|kexec)(?![\w-])|init\s+[06]\b")
# Remote commands naming a power word that one command line may send before the scan stops reading
# and prompts anyway (each one is a full hardline read; thousands of them would stall the gate).
_MAX_REMOTE_CHECKS = 64
_WORD_RE = re.compile(r"""\s*+((?:"(?:[^"\\]|\\.)*+"|'[^']*+'|[^\s"']++)++)""")


def _remote_command(rest: str) -> str | None:
    """The command ssh runs on the host, from the text after the ``ssh`` word, or None (no command)."""
    pos, value_next = 0, False
    while match := _WORD_RE.match(rest, pos):
        word, pos = match.group(1), match.end()
        if value_next:
            value_next = False
        elif word == "--":
            continue
        elif word.startswith("-") and len(word) > 1:
            letters = word[1:]
            for i, letter in enumerate(letters):
                if letter in _SSH_VALUE_OPTIONS:
                    value_next = i == len(letters) - 1  # `-p22` carries its value, `-p 22` takes the next word
                    break
        else:  # the host; the rest of the command line is the remote command
            remote = rest[pos:].strip()
            try:
                return " ".join(shlex.split(remote))  # ssh joins its arguments with spaces
            except ValueError:
                return remote
    return None


class SshRemotePowerMatcher:
    """``ssh <host> <command>`` whose remote command powers off or restarts that host. The ``ssh``
    word may sit behind wrappers or a path; a remote command that is itself ``ssh`` is walked again,
    depth-capped."""

    _MAX_DEPTH = 3

    def search(self, text: str, depth: int = 0):
        from approval.detection.patterns import (
            _deobfuscate_shell_word_for_detection, _detect_hardline_command, _iter_shell_command_word_spans,
            _shell_command_segment,
        )

        if "ssh" not in text or not _POWER_WORD_RE.search(text):
            return None
        checks = 0
        for _, end, word in _iter_shell_command_word_spans(text):
            name = _deobfuscate_shell_word_for_detection(re.split(r"[\\/]", word)[-1]).strip("\"'").lower()
            if name.removesuffix(".exe") != "ssh":
                continue
            remote = _remote_command(_shell_command_segment(text, end))
            if not remote or not _POWER_WORD_RE.search(remote):
                continue
            checks += 1
            if checks > _MAX_REMOTE_CHECKS:
                return (True, "too many remote commands to read")
            verdict = _detect_hardline_command(remote)
            if verdict[0] and verdict[1] in POWER_DESCRIPTIONS:
                return verdict
            if depth < self._MAX_DEPTH and (nested := self.search(remote, depth + 1)):
                return nested
        return None
