"""Which shell commands and code cells print text that someone outside this machine wrote.

``terminal`` and ``execute_code`` results are the user's own build and test output, so they are not marked
as external by name. A command that fetches (``curl``, ``gh issue view``, ``docker logs``, anything naming
a URL) prints a page, an issue or a container's log instead: its result is recorded as untrusted and reaches
the model inside the same data block as a web tool's. Only the command or the code is read, never the
output, so the fetched text cannot decide whether it gets marked. The check is a word match, not a shell
parser: it marks a harmless command now and then (a commit message with a link), and it does not see
text that arrives indirectly: ``git log``, a cloned file read later, ``ssh``, a script that downloads.
"""

import re

from tools.connectors.dispatch_facts import record_untrusted

_URL = re.compile(r"(?:https?|ftps?)://", re.IGNORECASE)
# Program -> the subcommands whose output is written elsewhere (a forge, a container, a cluster workload);
# None when every use fetches. ``docker ps`` and ``gh auth status`` describe this machine and stay plain.
_CONTAINER = frozenset({"logs", "exec", "run", "inspect"})
_FETCHERS: dict[str, frozenset[str] | None] = {
    **dict.fromkeys(("curl", "wget", "http", "https", "xh", "lynx", "w3m"), None),
    "gh": frozenset({"api", "issue", "pr", "release", "gist", "repo", "search"}),
    "glab": frozenset({"api", "issue", "mr", "release", "snippet", "repo"}),
    "docker": _CONTAINER, "podman": _CONTAINER,
    "kubectl": frozenset({"logs", "exec", "describe"}),
}
# Words that run the command after them: read through, with their options (``sudo -u USER curl``, ``timeout 5 curl``).
_WRAPPERS = frozenset({"sudo", "doas", "env", "time", "timeout", "nohup", "nice", "command", "exec", "xargs", "eval",
                       "bash", "sh", "zsh", "if", "then", "else", "elif", "while", "until", "do", "!"})
_VALUE_OPTIONS = frozenset({"-u", "-g", "-n", "-C", "-s", "-k", "-I"})
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")
_SHELL_BREAKS = re.compile(r"[;&|\n(){}`]")
# In code a command is a string (``terminal("gh issue view 5")``, ``["curl", "-s", url]``): quotes start one too.
_CODE_BREAKS = re.compile(r"[;&|\n(){}`'\",\[\]]")
_CODE = re.compile(r"\b(?:requests|httpx|urllib3?|aiohttp|http\.client|socket|websockets?)\b"
                   r"|\b(?:web_extract|web_search|x_search|browser_\w+|mcp_\w+)\s*\(")


def _fetches(words: list[str]) -> bool:
    """Whether one command runs a fetching program, after ``VAR=value`` prefixes and wrappers."""
    wrapped = False
    for at, word in enumerate(words):
        name = word.strip("'\"").rpartition("/")[2]
        if name in _FETCHERS:
            wanted = _FETCHERS[name]
            # The subcommand may follow a global option's value: ``gh -R owner/repo issue view``.
            return wanted is None or any(arg in wanted for arg in [w for w in words[at + 1:] if not w.startswith("-")][:2])
        if name in _WRAPPERS:
            wrapped = True
        elif not (_ASSIGNMENT.match(word) or (wrapped and (word.startswith("-") or word[0].isdigit()
                                                         or words[at - 1] in _VALUE_OPTIONS))):
            return False
    return False


def _reads_outside_text(text: str, breaks: re.Pattern[str]) -> bool:
    return bool(_URL.search(text)) or any(_fetches(part.split()) for part in breaks.split(text))


def note_shell_command(command: str) -> None:
    """Have the running ``terminal`` call's result marked as external when *command* fetches."""
    if isinstance(command, str) and _reads_outside_text(command, _SHELL_BREAKS):
        record_untrusted("terminal")


def note_code_cell(code: str) -> None:
    """The same for an ``execute_code`` cell that uses the network, a web tool or a fetching command."""
    if isinstance(code, str) and (_CODE.search(code) or _reads_outside_text(code, _CODE_BREAKS)):
        record_untrusted("execute_code")
