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
# `-G` prints the resolved config and `-V` the version; neither connects or runs a command.
_SSH_NO_COMMAND_OPTIONS = frozenset("GV")
# Commands that only read or print their arguments. A remote command whose every command word is one of
# these (`last reboot`, `echo rebooting`, `journalctl -b -1 | grep reboot`) is not given the full power
# read, so a long run of them neither costs a hardline scan each nor counts toward the cap.
_DATA_COMMANDS = frozenset({
    "echo", "printf", "last", "lastb", "grep", "egrep", "fgrep", "zgrep", "rg", "cat", "head", "tail", "less",
    "wc", "journalctl", "uptime", "who", "w", "ls", "date", "hostname", "uname", "true", "false", "test", "[",
})


def _remote_command(rest: str) -> str | None:
    """The command ssh runs on the host, from the text after the ``ssh`` word, or None (no command).
    Like OpenSSH, options are read again after the host unless ``--`` ended them (`ssh db -tt cmd`)."""
    pos, value_next, options, host_seen = 0, False, True, False
    while match := _WORD_RE.match(rest, pos):
        word, word_end = match.group(1), match.end()
        if value_next:
            value_next = False
        elif options and word == "--":
            options = False
        elif options and word.startswith("-") and len(word) > 1:
            letters = word[1:]
            for i, letter in enumerate(letters):
                if letter in _SSH_NO_COMMAND_OPTIONS:
                    return None
                if letter in _SSH_VALUE_OPTIONS:
                    value_next = i == len(letters) - 1  # `-p22` carries its value, `-p 22` takes the next word
                    break
        elif not host_seen:
            host_seen = True  # OpenSSH reads options again after the host unless `--` came first
        else:  # the rest of the command line is the remote command
            remote = rest[match.start():].strip()
            try:
                return " ".join(shlex.split(remote))  # ssh joins its arguments with spaces
            except ValueError:
                return remote
        pos = word_end
    return None


def _only_data_commands(remote: str, word_spans) -> bool:
    names = [re.split(r"[\\/]", word)[-1].strip("\"'").lower() for _, _, word in word_spans(remote)]
    return bool(names) and all(name in _DATA_COMMANDS for name in names)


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
            name = name.removesuffix(".exe")
            if name == "xargs" and depth < self._MAX_DEPTH:  # `xargs -I H ssh H reboot`: walk xargs' command
                from approval.detection.wmic import WmicShadowDeleteMatcher
                for script in WmicShadowDeleteMatcher._carrier_script("xargs", _shell_command_segment(text, end)):
                    if nested := self.search(script, depth + 1):
                        return nested
                continue
            if name != "ssh":
                continue
            remote = _remote_command(_shell_command_segment(text, end))
            if not remote or not _POWER_WORD_RE.search(remote) or _only_data_commands(remote, _iter_shell_command_word_spans):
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
