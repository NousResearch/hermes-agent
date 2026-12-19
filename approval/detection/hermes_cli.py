"""Shared Hermes CLI invocation grammar and late-evaluated approval rules for :mod:`approval.detection.patterns`.

Rules for Hermes's own setup/mutation CLI commands (such as ``hermes mcp add|enable|remove``) share
one linear-time, ``_CMDPOS``-anchored grammar here so sibling rules do not duplicate program,
global-flag, profile-flag, or quote-splicing helpers.
"""

from __future__ import annotations

import re

# One shell word; quoted spans may hold spaces (`-p " work "`). Possessive throughout so a failed
# match never re-splits the word.
SHELL_WORD = r'(?:[^\s"\']++|"[^"]*+"|\'[^\']*+\')++'

# Right-hand side of a leading `VAR=value` shell assignment (may be empty or quoted with spaces).
ASSIGN_WORD = r'''(?:[^\s'"]++|'[^']*+'|"[^"]*+")*+'''

# Optional directory/drive prefix before a program name (`C:/.../hermes.exe`, `/usr/local/bin/hermes`,
# `./hermes`). Possessive throughout so long non-slash tokens never backtrack.
_OPT_PROG_DIR = r'(?:(?:[a-z]:)?/++(?:[^\s:/]++/)*+|(?:[^\s:/]++/)++)?+'


def quoted_word(word: str) -> str:
    """Match *word* with shell quote characters allowed anywhere inside or around it."""
    q = r'["\']*+'
    return q + q.join(re.escape(ch) for ch in word) + q


def quoted_words(words: tuple[str, ...]) -> str:
    """Match any word in *words* with shell quote characters allowed anywhere inside or around it."""
    return r'(?:' + '|'.join(quoted_word(word) for word in words) + r')'


def quoted_flag_prefix(prefix: str, rest: str) -> str:
    """Match *prefix* plus any prefix of *rest* (argparse long-option abbreviation), quotes allowed anywhere."""
    q = r'["\']*+'
    tail = ""
    for ch in reversed(rest):
        tail = f"(?:{q}{re.escape(ch)}{tail})?+"
    return q + q.join(re.escape(ch) for ch in prefix) + tail + q


# The Hermes CLI program invocation: optional leading `VAR=value` assignments followed by either the
# `hermes` / `ai.hermes` binary (optionally path-qualified or `.exe`) or `python -m hermes_cli.main`.
HERMES_PROGRAM = (
    r'(?>(?:\w++=' + ASSIGN_WORD + r'[ \t]++)*)'
    r'(?:' + _OPT_PROG_DIR + r'(?:ai\.)?hermes(?:\.exe)?\b'
    r'|' + _OPT_PROG_DIR + r'python[0-9.]*(?:\.exe)?\b[ \t]++'
    r'(?:-[^\s]++[ \t]++)*?' + quoted_word("-m") + r'[ \t]*+' + quoted_word("hermes_cli.main") + r'(?![\w.-]))'
)

# Global flags before a subcommand group, one shell word each with an optional non-flag value.
# Because `(?=["\']*+-)` and `(?!["\']*+-)` are mutually exclusive, a 1-word parse can never
# continue the loop when a 2-word parse matches, keeping failed scans linear in flag count.
HERMES_GLOBAL_FLAGS = (
    r'(?:(?=["\']*+-)' + SHELL_WORD + r'(?:[ \t]++(?!["\']*+-)' + SHELL_WORD + r')?[ \t]++)*'
)

# `-p` / `--profile` is stripped by `hermes_cli._parser.scan_profile_flag` anywhere before `--`.
HERMES_PROFILE_FLAG_NAME = r'(?:' + quoted_word("-p") + r'|' + quoted_word("--profile") + r')'
HERMES_PROFILE_OPTION = (
    r'(?:(?=' + HERMES_PROFILE_FLAG_NAME + r'=)' + SHELL_WORD
    + r'|(?=' + HERMES_PROFILE_FLAG_NAME + r'[ \t])' + SHELL_WORD + r'[ \t]++' + SHELL_WORD + r')'
)

# Shared helper for subparsers that attach `--accept-hooks` (argparse accepts abbreviations down to `--a`).
ACCEPT_HOOKS_OPTION = quoted_flag_prefix("--a", "ccept-hooks") + r'(?=[ \t])'

HERMES_MCP_MUTATION_DESCRIPTION = (
    "add/enable/remove an MCP server (changes the tools and programs every session runs)"
)


def hermes_group_flags(extra_options: tuple[str, ...] = ()) -> str:
    """Options allowed between a Hermes subcommand group and its verb, plus optional ``--``.

    ``scan_profile_flag`` strips ``-p``/``--profile`` anywhere before ``--``; group subparsers that
    attach their own flags (e.g. ``--accept-hooks`` on ``gateway``) pass them in *extra_options*.
    Both the option run and ``--`` are possessive so scanning stays linear.
    """
    opts = (HERMES_PROFILE_OPTION, *extra_options)
    return (
        r'(?:(?:' + '|'.join(opts) + r')[ \t]++)*+'
        r'(?:' + quoted_word("--") + r'[ \t]++)?+'
    )


def hermes_subcommand_pattern(
    group: str,
    verbs: tuple[str, ...] | str = (),
    *,
    cmdpos: str,
    group_options: tuple[str, ...] = (),
    verb_pattern: str | None = None,
) -> str:
    """Build a ``_CMDPOS``-anchored, linear-time regex for ``hermes [flags] <group> [flags] <verb>``.

    *verbs* may be a verb string or tuple of verbs (each matched with shell quote-splicing and a
    word-end guard ``(?![\\w.-])``). Groups with nested sub-verbs or flag-gated verbs can pass a
    custom *verb_pattern* instead.
    """
    if verb_pattern is None:
        verb_tuple = (verbs,) if isinstance(verbs, str) else tuple(verbs)
        if not verb_tuple:
            raise ValueError("hermes_subcommand_pattern requires verbs or verb_pattern")
        verb_expr = quoted_words(verb_tuple) + r'(?![\w.-])'
    else:
        verb_expr = verb_pattern
    return (
        cmdpos + HERMES_PROGRAM + r'[ \t]++' + HERMES_GLOBAL_FLAGS
        + quoted_word(group) + r'[ \t]++' + hermes_group_flags(group_options)
        + verb_expr
    )


def build_hermes_cli_last_patterns(cmdpos: str) -> list[tuple[str, str]]:
    """Late-evaluated approval patterns for Hermes's own setup/mutation CLI subcommands.

    Detection checks these after every other rule, command variant, and structural check so that a
    compound command containing another dangerous operation keeps that finding's approval key
    (approving a setup command for the session never waves through another dangerous command).
    """
    return [
        # MCP servers add or activate tools and programs every session runs.
        (
            hermes_subcommand_pattern("mcp", ("add", "enable", "remove", "rm"), cmdpos=cmdpos),
            HERMES_MCP_MUTATION_DESCRIPTION,
        ),
    ]
