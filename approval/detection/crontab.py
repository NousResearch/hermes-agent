"""`crontab -r` matcher for the approval gate: it deletes the user's whole table and keeps no copy.

``DANGEROUS_PATTERNS_COMPILED`` swaps it in for the crontab row. It reads words instead of one regex, because
a redirection or a substituted user name may sit before ``-r`` (``crontab -u "$(id -un)" 2>&1 -r``) and because
`crontab` is also a file name (``find /etc -name crontab -print``, ``ls -l /etc/crontab -r``).
"""

import re

CRONTAB_REMOVAL_DESCRIPTION = "delete the whole crontab (crontab -r)"

# One word of crontab's own options (cronie, Debian, BSD, busybox): flags, then maybe an option that takes a value,
# attached or in the next word. A word with any other letter (`-print`) is not one.
_OPTIONS_RE = re.compile(r"-([lerisnfV]*+)(?:[ucx](.*))?", re.DOTALL)
# Programs that run their arguments as a command or print them for a shell (`echo crontab -r | sh`), besides the wrappers `_wrapper_prefix_end` reads (sudo, xargs ...).
# It stops at `env` before a split string (`env -S crontab -r`) and at `nice` / `ionice` before a value it cannot read (`-n $N`);
# a wrapper it cannot read behind `env` also leaves the name at `env`.
_LAUNCHERS = frozenset({
    "ssh", "sshpass", "pkexec", "runuser", "su", "gosu", "su-exec", "setpriv", "chroot", "chrt", "taskset", "nice", "ionice", "env", "parallel",
    "echo", "printf", "find", "watch", "script", "tmux", "strace", "systemd-run", "unshare", "nsenter",
    "docker", "docker-compose", "podman", "nerdctl", "kubectl", "oc", "lxc", "incus", "wsl", "vagrant", "multipass", "gcloud",
})
# Their quoted argument is a search pattern or a message, not a command string.
_TEXT_PROGRAMS = frozenset({"grep", "egrep", "fgrep", "zgrep", "rg", "ag", "git", "gh"})
# The program inside a command string: bare or in a bin directory, so `/etc/crontab` stays a file. It may follow
# a `=`, `[` or `,` (`--parameters "commands=crontab -r"`), a case pattern's `)`, or env's own `-S` (`env -Scrontab -r`;
# a quoted option word arrives in lower case).
_PROGRAM_RE = re.compile(r"(?<![^\s()`;&|=\[,{])(?:-\w*[sS])?(?:(?:/[\w.-]+)*/s?bin/)?crontab(?=[\s<>])")


def _removes(text: str, pos: int) -> bool:
    """Whether the crontab arguments at *pos* hold its own ``-r``. Its options end at the first other word: a quoted
    script reaches the rules with its newlines as spaces, so in `crontab -l grep -r x` the ``-r`` is grep's."""
    from approval.detection.patterns import _read_shell_word
    from approval.detection.wrappers import _skip_redirects

    value_next = False
    while True:
        pos = _skip_redirects(text, pos)
        start, end, word = _read_shell_word(text, pos)
        if start == end:
            return False
        pos = end
        closes_substitution = word.count("`") % 2 == 1  # echo `crontab -l` -r
        if value_next:
            value_next = False
        else:
            match = _OPTIONS_RE.fullmatch(re.sub(r"['\"]|`$", "", word))
            if not match:
                return False
            if "r" in match[1]:
                return True
            value_next = match[2] == ""
        if closes_substitution:
            return False


def _command_strings(name: str, segment: str) -> str:
    """The parts of the simple command *segment* that its program *name* may run, or pass on, as a command."""
    if name in _TEXT_PROGRAMS:
        return ""
    # `$SUDO crontab -r`: an unknown program may be a launcher. For any other one, everything after the first quote
    # counts: quotes nest, and an apostrophe in a heredoc body makes the lines after it look quoted.
    if name not in _LAUNCHERS and not name.startswith(("$", "`")):
        first_quote = re.search(r"['\"]", segment)
        segment = segment[first_quote.start():] if first_quote else ""
    return re.sub(r"['\"]", " ", segment)


class CrontabRemovalMatcher:
    """``crontab ... -r`` where crontab is the program: at a command position, among the arguments of a
    launcher (``ssh host crontab -r``), or in a quoted command string (``echo 'crontab -r' | sh``)."""

    def search(self, text: str) -> bool:
        from approval.detection.patterns import (
            _deobfuscate_shell_word_for_detection, _iter_shell_command_starts, _read_shell_word, _shell_command_segment,
        )
        from approval.detection.wrappers import _wrapper_prefix_end

        if "crontab" not in text:
            return False
        starts = list(_iter_shell_command_starts(text))
        if any(text.startswith("case ", start) for start in starts):
            # `case $1 in off) crontab -r ;; esac`: the walker starts no command at a pattern's `)`.
            starts += [i + 1 for i, char in enumerate(text) if char == ")"]
        for start in starts:
            segment = _shell_command_segment(text, start)
            if "crontab" not in segment:
                continue
            program = _wrapper_prefix_end(text, start)
            _, end, word = _read_shell_word(text, program)
            # After a lone assignment (`CMD='crontab -r'`) the prefix ends in the next command.
            name = _deobfuscate_shell_word_for_detection(word).rpartition("/")[2] if program < start + len(segment) else ""
            if name == "crontab" and _removes(text, end):
                return True
            strings = _command_strings(name, segment)
            if any(_removes(strings, match.end()) for match in _PROGRAM_RE.finditer(strings)):
                return True
        return False
