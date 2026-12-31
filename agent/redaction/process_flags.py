"""Masks the credentials on the command lines that a process listing prints.

``ps``, ``pgrep -a`` and ``/proc/<pid>/cmdline`` show the arguments other programs were started with, often under a
name that ``agent.redact`` leaves alone in other text because it reads the same in code and help texts:
``--docker-password X``, ``--network-secret X``. A listing holds neither, so there the name is enough.
"""

import re
from collections.abc import Callable

from agent.redaction.as_read import as_read

# At the start of a command, or behind a word that runs the command after it (``sudo -u bob ps``, ``ssh host ps``).
_LISTING_RE = re.compile(
    r"(?:^|[;|&(\n`'\"]|(?<![\w./-])(?:[A-Za-z_]\w{0,50}=\S{0,200}|sudo|doas|ssh|watch|timeout|time|nohup|env|exec|xargs"
    r"|do|then|else|if|while|until|!|docker|podman|nerdctl|kubectl)[ \t](?:[^\n;|&]{0,200}[ \t])?)"
    r"[ \t]*(?:/\S{0,100}bin/)?(?:ps|pgrep)(?=[\s;|&)`'\"]|$)")
# Each argument in it ends with NUL, which is often turned into a line break.
_ARGUMENT_FILE_RE = re.compile(r"/proc/[^\n]{1,200}?/cmdline\b")
# No plurals: ``--max-tokens`` counts and ``--set-secrets`` names. ``--ask-password`` and the like take no value.
_FLAG = (r"(?<![\w-])(?P<flag>--?(?!(?:no|ask|prompt|show|hide|with|without|require|must|use)[-_][\w-]+[\s\0])"
         r"(?:[a-z][a-z0-9]*[-_.])*(?P<name>password|passwd|passphrase|pass|token|api[-_]?key|secret(?:[-_]key)?"
         r"|access[-_]?key|account[-_]?key|bearer|credentials?))")
_VALUE = r"(?P<value>\"[^\"\n\0]*\"|'[^'\n\0]*'|[^\s\0]+)"
_ON_A_LINE_RE = re.compile(rf"{_FLAG}(?P<sep>=|[ \t]+(?!-)){_VALUE}", re.IGNORECASE)
_ARGUMENTS_RE = re.compile(rf"{_FLAG}(?P<sep>=|[\s\0]+(?!-)){_VALUE}", re.IGNORECASE)
# A variable (in the script of ``bash -c``), a special token such as ``</s>``, an earlier mask, a switch.
_NO_CREDENTIAL_RE = re.compile(
    r"\$[A-Z_][A-Z0-9_]*|\$[{(].*|<.*>|\[.*\]|\*+|«.*»|(?i:true|false|yes|no|on|off|null|none)|\d{1,3}")
_FILE_OR_COUNT_RE = re.compile(r"(?:~|\.{1,2})/.*|/.*\.\w{1,5}|/(?:etc|run|var|home|opt|usr|root|tmp|mnt|srv)/.*|\d+")


@as_read
def mask_process_flags(output: str, command: str | None, mask: Callable[[str], str]) -> str:
    """*output* with ``mask(value)`` for the credentials on its command lines, when *command* lists processes."""
    def shown(match: "re.Match[str]") -> str:
        value = match["value"].strip("'\"")
        is_password = match["name"].lower().startswith(("passw", "passp"))
        if not value or _NO_CREDENTIAL_RE.fullmatch(value) or (not is_password and _FILE_OR_COUNT_RE.fullmatch(value)):
            return match[0]
        return match["flag"] + match["sep"] + match["value"].replace(value, mask(value), 1)

    if not isinstance(command, str):
        return output
    if _ARGUMENT_FILE_RE.search(command):
        return _ARGUMENTS_RE.sub(shown, output)
    return _ON_A_LINE_RE.sub(shown, output) if _LISTING_RE.search(command) else output
