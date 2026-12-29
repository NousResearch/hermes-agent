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
# Remote commands naming a power word, and their total length, that one command line may send before
# the scan stops reading and prompts anyway: each one is a read of the power rules over every variant.
_MAX_REMOTE_CHECKS = 64
_MAX_REMOTE_CHARS = 16384
# A shell redirect among ssh's own words (`ssh 2>/dev/null db ...`): its spellings (`2>e>o`, `<<< y`,
# a target word) are many, so the remote command is not parsed past it; a power word in that ssh
# command then prompts.
_REDIRECT_RE = re.compile(r"[0-9]*[<>]|&>")
UNREADABLE = "\0"
_QUOTE_CHARS = str.maketrans("", "", "'\"\\")


def _names_power_word(text: str) -> bool:
    """A cheap gate before any parsing; quote and backslash pieces (`re"b"oot`) are joined first."""
    return bool(_POWER_WORD_RE.search(text.translate(_QUOTE_CHARS)))
_WORD_RE = re.compile(r"""\s*+((?:"(?:[^"\\]|\\.)*+"|'[^']*+'|[^\s"']++)++)""")
_SYSTEM_BIN_DIRS = frozenset({"", "/bin", "/usr/bin", "/usr/local/bin", "/sbin", "/usr/sbin"})
# `-G` prints the resolved config, `-V` the version, `-N` runs no command, `-O` sends a control request.
_SSH_NO_COMMAND_OPTIONS = frozenset("GVNO")
# Commands that only read or print their arguments. A remote command whose every command word is one of
# these (`last reboot`, `echo rebooting`, `journalctl -b -1 | grep reboot`) is not given the full power
# read, so a long run of them neither costs a hardline scan each nor counts toward the cap.
_DATA_COMMANDS = frozenset({
    "echo", "printf", "last", "lastb", "grep", "egrep", "fgrep", "zgrep", "cat", "head", "tail",
    "wc", "journalctl", "uptime", "who", "w", "ls", "date", "hostname", "uname", "true", "false", "test", "[",
})


def _remote_command(rest: str) -> str | None:
    """The command ssh runs on the host, from the text after the ``ssh`` word, or None (no command).
    Like OpenSSH, options are read again after the host unless ``--`` ended them (`ssh db -tt cmd`)."""
    pos, value_next, options, host_seen = 0, False, True, False
    while match := _WORD_RE.match(rest, pos):
        word, word_end = match.group(1), match.end()
        if _REDIRECT_RE.match(word):
            return UNREADABLE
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
    """Every command word is a bare data command or one under a system bin dir (`./echo` is a script)."""
    words = [word.strip("\"'") for _, _, word, _ in word_spans(remote)]
    return bool(words) and all(
        word.rpartition("/")[2] in _DATA_COMMANDS and word.rpartition("/")[0] in _SYSTEM_BIN_DIRS for word in words)


def _power_verdict(remote: str):
    """The first local power rule the remote command matches, over the floor's own variants (wrappers
    peeled, carriers unwrapped), ignoring every other hardline rule so none can mask it."""
    from approval.detection.patterns import HARDLINE_PATTERNS_COMPILED
    from approval.detection.wrappers import hardline_detection_variants

    rules = [(rule, description) for rule, description, _ in HARDLINE_PATTERNS_COMPILED if description in POWER_DESCRIPTIONS]
    for variant in hardline_detection_variants(remote, capped=[]):
        lowered = variant.lower()
        for rule, description in rules:
            if rule.search(lowered):
                return (True, description)
    return None


class SshRemotePowerMatcher:
    """``ssh <host> <command>`` whose remote command powers off or restarts that host. The ``ssh``
    word may sit behind wrappers or a path; a remote command that is itself ``ssh`` is walked again,
    depth-capped."""

    _MAX_DEPTH = 3

    def search(self, text: str, depth: int = 0, checks: list[int] | None = None):
        from approval.detection.patterns import (
            _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _shell_command_segment,
        )

        if "ssh" not in text.translate(_QUOTE_CHARS) or not _names_power_word(text):
            return None
        checks = [0, 0] if checks is None else checks  # [reads, chars] for the whole command, nested ssh too
        for _, end, word, bound in _iter_shell_command_word_spans(text):
            name = _deobfuscate_shell_word_for_detection(re.split(r"[\\/]", word)[-1]).strip("\"'").lower()
            if name.removesuffix(".exe") != "ssh":
                continue
            segment = _shell_command_segment(text[:bound], end)
            remote = _remote_command(segment)
            if remote == UNREADABLE:
                if _names_power_word(segment):
                    return (True, "ssh command with a redirect names a power word")
                continue
            if not remote or not _names_power_word(remote):
                continue
            checks[1] += len(segment)  # the whole ssh command is parsed, data-only payloads included
            if checks[1] > _MAX_REMOTE_CHARS:
                return (True, "too many remote commands to read")
            if _only_data_commands(remote, _iter_shell_command_word_spans):
                continue
            checks[0] += 1
            if checks[0] > _MAX_REMOTE_CHECKS:
                return (True, "too many remote commands to read")
            if verdict := _power_verdict(remote):
                return verdict
            if depth < self._MAX_DEPTH and (nested := self.search(remote, depth + 1, checks)):
                return nested
        return None