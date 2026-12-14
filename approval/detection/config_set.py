"""`hermes` CLI invocations that need the user's approval, for :mod:`approval.detection.patterns`.

`hermes config set|unset` of the approval policy, and `hermes sessions file apply|undo` (an
approved filing plan renaming, moving or archiving the user's chats).
"""

# Top-level `hermes` flags that consume a SEPARATE word (`--profile work`): the value-taking subset
# of `hermes_cli._parser.top_level_value_flag_sets`, so `hermes --profile work config set ...` does
# not read "work" as the subcommand. Any other flag is a bare token (`--json`, `--flag=value`).
_HERMES_TOP_LEVEL_VALUE_FLAGS = (
    r'(?:--profile|-p|--config|--model|-m|--provider|--reasoning|--toolsets|-t'
    r'|--resume|-r|--skills|-s|--oneshot|-z|--usage-file|--in|--cpu-profile)'
)

# `-p`/`--profile` is stripped from ANYWHERE before `--` (`_parser.scan_profile_flag`), so it can sit
# between `config` and `set` or before the key too. A `VAR=value` word may be quoted (`NOTE='a b'`).
_HERMES_PROFILE_OPTION = r'(?:(?:-p|--profile)[ \t]+[^\s]++|--profile=[^\s]++)'
_SHELL_WORD = r'''(?:[^\s'"]++|'[^']*+'|"[^"]*+")*+'''

# The program and the global options before its subcommand. Anchored to the INVOCATION, so a
# read of the text (`grep -r 'hermes config set' docs`) stays ungated. Option runs are
# ATOMIC/possessive: nested `(?:\s+...)*` backtracked exponentially on long flag runs (0.34s at 30 flags).
_HERMES_INVOCATION = (
    # The program: the `hermes` binary (or the macOS `ai.hermes`), or the module form
    # `python -m hermes_cli.main` that the updater and the cron lifecycle guard invoke.
    # Optional leading `VAR=value` assignments (`HERMES_HOME=... hermes config set ...`).
    r'(?>(?:\w++=' + _SHELL_WORD + r'[ \t]+)*)'
    r'(?:(?:(?:[a-z]:)?[^\s:]*?/)?(?:ai\.)?hermes(?:\.exe)?\b'
    r'|(?:(?:[a-z]:)?[^\s:]*?/)?python[0-9.]*(?:\.exe)?\b[ \t]+(?:-[^\s]+[ \t]+)*?-m[ \t]*hermes_cli\.main\b)'
    r'(?>(?:[ \t]+(?:' + _HERMES_TOP_LEVEL_VALUE_FLAGS + r'[ \t]+[^\s]++'
    r'|--?[\w-]++(?:=[^\s]++)?))*)'  # global options before the subcommand
)


def _subcommand(word: str) -> str:
    """One subcommand word; `-p` also parses after a subcommand."""
    return r'[ \t]+' + word + r'(?>(?:[ \t]+' + _HERMES_PROFILE_OPTION + r')*)'


# `hermes config set|unset <key>` — the invocations that rewrite the agent's own approval policy.
_HERMES_CONFIG_SET_APPROVAL_POLICY = (
    _HERMES_INVOCATION + _subcommand('config')
    + r'[ \t]+(?:set|unset)\b[ \t]*'  # the `config set` / `config unset` subcommand
    r'(?>(?:(?:' + _HERMES_PROFILE_OPTION + r'|--?[\w-]++)[ \t]+)*)'  # `--force`, `-p work`
    r'["\']?(?:approvals(?:\.[\w.-]++)*|command_allowlist)\b'  # the approval-policy key, maybe quoted
)

# `hermes sessions file apply|undo <id>` — the user approves the exact diff `preview` printed
# under that id; `preview` itself writes no chat and stays ungated.
_HERMES_SESSIONS_FILE_WRITE = (
    _HERMES_INVOCATION + _subcommand('sessions') + _subcommand('file') + r'[ \t]+(?:apply|undo)\b'
)
