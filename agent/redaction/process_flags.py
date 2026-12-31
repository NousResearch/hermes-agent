"""Masks the credentials on the command lines that a process listing prints.

``ps``, ``pgrep -a`` and ``/proc/<pid>/cmdline`` show the arguments other programs were started with, often under a
name that ``agent.redact`` leaves alone in other text because it reads the same in code and help texts:
``--docker-password X``, ``--network-secret X``. A listing holds neither, so there the name is enough.
"""

import re
import shlex
from collections.abc import Callable

from agent.redact_command_segments import _command_segments
from agent.redaction.as_read import as_read
from agent.redaction.file_reads import read_in

# These run the command named in their arguments, unless one of ``_TEXT_TOOLS`` comes first (``sudo grep ps notes``).
_RUNNERS = frozenset("sudo doas su ssh watch timeout time nohup env exec command eval nice setsid stdbuf xargs chroot nsenter "
                     "busybox bash sh zsh dash docker docker-compose podman nerdctl kubectl oc".split())
_CONTAINER_TOOLS = frozenset("docker docker-compose podman nerdctl kubectl oc".split())  # ``docker ps`` lists containers
_TEXT_TOOLS = frozenset("grep egrep fgrep rg ag ack git cat head tail less sed awk find echo printf man ls".split())
_SUBSTITUTION_RE = re.compile(r"[$<]\(|`")
# ``/proc/42/cmdline``, and ``$p/cmdline`` in a loop over ``/proc``. ``/proc/cmdline`` is the kernel's own.
_ARGUMENT_FILE_RE = re.compile(r"(?<![\w./~-])(?:/proc/(?:\$\([^()]*\)|`[^`]*`|[^\s/]+)|\$\{?\w+\}?)/cmdline(?![\w./-])")
# ``/proc/$(pgrep -f app | head -1)/cmdline``: the pipe splits the path over two segments.
_PIPED_LOOKUP_RE = re.compile(r"/proc/(?:\$\([^()]*[|;&][^()]*\)|`[^`]*[|;&][^`]*`)/cmdline(?![\w./-])")

# No plurals: ``--max-tokens`` counts and ``--set-secrets`` names. ``--ask-password`` and the like take no value. A name
# without a word in front is left to ``agent.redact`` where that knows it and no NUL or line break stands behind it.
_FLAG = (r"(?<![\w-])(?P<flag>--?(?!(?:no|ask|prompt|show|hide|pass)[-_][\w-]+[\s\0])(?P<words>(?:[a-z][a-z0-9]*[-_.])+)?"
         r"(?P<name>password|passwd|passphrase|pass|token|api[-_]?key|secret(?:[-_]key)?|access[-_]?key|account[-_]?key"
         r"|bearer|credentials?))(?(words)|(?:(?=[\0\n])|(?<=secret[-_]key)))")
_VALUE = r"(?P<value>\"(?:\\.|[^\"\\\n\0])*\"|'[^'\n\0]*'|[^\s\0]+)"
_ON_A_LINE_RE = re.compile(rf"{_FLAG}(?P<sep>=|[ \t]+(?!-)){_VALUE}", re.IGNORECASE)
# One argument per line: only where the flag has its line to itself is the next line its value.
_ARGUMENTS_RE = re.compile(rf"(?P<own>^)?{_FLAG}(?P<sep>=|[ \t\0]+(?!-)|(?(own)\n(?!-)|(?!))){_VALUE}", re.IGNORECASE | re.MULTILINE)
# A variable (in the script of ``bash -c``), a special token such as ``</s>``, an earlier mask, a mount, a switch.
_NO_CREDENTIAL_RE = re.compile(
    r"\$(?:[a-z_]+|[A-Z_][A-Z0-9_]*);?|\$[{(].*|<.*>|\[.*\]|\*+|«.*»|(?:id|source|type)=.*|(?i:true|false|yes|no|on|off|null|none)|\d{1,3}")
# Behind other names than a password: a path, a file, ``namespace/name``, a number.
_REFERENCE_RE = re.compile(r"(?:~|\.{1,2})/.*|/(?:etc|run|var|home|opt|usr|root|tmp|mnt|srv)/.*|/?[a-z0-9_/-]+\.[a-z]{2,5}"
                           r"|[a-z-]+/[a-z0-9-]+|\d+\.\d+")


def _lists_processes(command: str) -> bool:
    for segment in _command_segments(command, lines=True):
        try:
            words = shlex.split(segment)
        except ValueError:
            words = segment.split()
        names = [word.rsplit("/", 1)[-1].rstrip(")`") for word in words]
        if names and names[0] in _RUNNERS:
            runs_inside = "exec" in names or "run" in names
            end = next((at for at, name in enumerate(names) if (name in _TEXT_TOOLS and names[at - 1] != "-u")
                        or (name in _CONTAINER_TOOLS and not runs_inside)), len(names))
            if any(" " in word and _lists_processes(word) for word in words[1:end]):
                return True
            names = names[next((at for at, name in enumerate(names[:end]) if name in ("ps", "pgrep")), 0):]
        if names and (names[0] == "ps" or names[0] == "pgrep" and any(re.match(r"-\w*[al]|--list", name) for name in names)):
            return True
        if any(map(_lists_processes, _SUBSTITUTION_RE.split(segment)[1:])):
            return True
    return False


def _reads_argument_file(command: str) -> bool:
    reads = ((segment, read_in(segment)) for segment in _command_segments(command, lines=True) if "/cmdline" in segment)
    return _PIPED_LOOKUP_RE.search(command) is not None or "/proc" in command and any(
        _ARGUMENT_FILE_RE.search(text.replace('"', "")) for segment, read in reads for text in (read.operands if read else [segment]))


@as_read
def mask_process_flags(output: str, command: str | None, mask: Callable[[str], str]) -> str:
    """*output* with ``mask(value)`` for the credentials on its command lines, when *command* lists processes."""
    def shown(match: "re.Match[str]") -> str:
        value, name = match["value"].strip("'\""), match["name"].lower()
        if not value or _NO_CREDENTIAL_RE.fullmatch(value) or (name == "token" and value.isdigit()) or (
                not name.startswith(("passw", "passp")) and _REFERENCE_RE.fullmatch(value)):
            return match[0]
        return match["flag"] + match["sep"] + match["value"].replace(value, mask(value), 1)

    if not isinstance(command, str):
        return output
    if _reads_argument_file(command):
        return _ARGUMENTS_RE.sub(shown, output)
    return _ON_A_LINE_RE.sub(shown, output) if _lists_processes(command) else output
