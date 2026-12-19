"""Target-scoping helpers for macOS launchctl dangerous-command detection (#171579)."""

from __future__ import annotations

import os
import re

_LAUNCHD_LIFECYCLE_VERBS = frozenset(
    {"stop", "kickstart", "bootout", "unload", "kill", "disable", "remove"}
)
_LAUNCHD_DOMAIN_WITH_ID = frozenset({"gui", "user", "login", "session", "pid"})
_LAUNCHD_BARE_DOMAINS = _LAUNCHD_DOMAIN_WITH_ID | frozenset({"system"})
_LAUNCHD_HERMES_TOKEN_RE = re.compile(r"\b(?:hermes|ai\.hermes)\b", re.IGNORECASE)
_LAUNCHD_DYNAMIC_CHARS_RE = re.compile(r"[$`*?\[\]{}]")
_LAUNCHD_LIFECYCLE_CALL_RE = re.compile(
    r"\blaunchctl\s+(?:stop|kickstart|bootout|unload|kill|disable|remove)\b",
    re.IGNORECASE,
)


def _launchd_label_is_concrete_unrelated(label: str) -> bool:
    """Return True only when *label* is a non-dynamic, non-domain, non-Hermes job label."""
    if not label or label.startswith(("-", "~", ".")):
        return False
    lower = label.lower()
    if lower in _LAUNCHD_BARE_DOMAINS or lower.endswith(".plist"):
        return False
    if "hermes" in lower or _LAUNCHD_HERMES_TOKEN_RE.search(label):
        return False
    return not _LAUNCHD_DYNAMIC_CHARS_RE.search(label)


def _launchd_target_is_concrete_unrelated(target: str) -> bool:
    """Return True only for literal non-Hermes service targets (never plist paths or domains)."""
    if not target or target.startswith(("-", "/", "~", ".")) or "\\" in target:
        return False
    if target.lower().endswith(".plist"):
        return False
    parts = target.split("/")
    if len(parts) == 1:
        return _launchd_label_is_concrete_unrelated(parts[0])
    if len(parts) == 2 and parts[0].lower() == "system":
        return _launchd_label_is_concrete_unrelated(parts[1])
    if len(parts) == 3 and parts[0].lower() in _LAUNCHD_DOMAIN_WITH_ID:
        return bool(parts[1]) and _launchd_label_is_concrete_unrelated(parts[2])
    return False


def _launchd_segment_tokens(
    segment: str, skip_whitespace, read_word, redirect_re
) -> list[str]:
    """Read words of one simple command segment, skipping shell redirections."""
    words: list[str] = []
    pos = 0
    while pos < len(segment):
        redirect = redirect_re.match(segment, skip_whitespace(segment, pos))
        if redirect:
            _, pos, _ = read_word(segment, redirect.end())
            continue
        word_start, pos, word = read_word(segment, pos)
        if word_start == pos:
            break
        words.append(word)
    return words


def _extract_launchd_targets(
    subcmd: str, raw_args: list[str], deobfuscate_word
) -> list[str] | None:
    """Return target operands for a launchctl lifecycle subcommand, or None if ambiguous."""
    if subcmd == "unload":
        return None  # paths only, whatever their names: a plist or a directory of them
    positionals: list[str] = []
    end_of_options = False
    for raw_arg in raw_args:
        arg = deobfuscate_word(raw_arg)
        if not end_of_options and arg == "--":
            end_of_options = True
            continue
        if not end_of_options and arg.startswith("-"):
            if _LAUNCHD_DYNAMIC_CHARS_RE.search(arg):
                return None
            continue
        positionals.append(arg)

    if subcmd == "kill":
        if (
            len(positionals) >= 2
            and "/" not in positionals[0]
            and not positionals[0].lower().endswith(".plist")
        ):
            return positionals[1:]
        if len(positionals) == 1 and positionals[0].lower().startswith(
            ("gui/", "user/", "system/", "login/", "session/", "pid/")
        ):
            return positionals
        return None
    if subcmd == "bootout" and len(positionals) >= 2:
        return None  # paths after the domain: a plist or a directory of them
    return positionals


def launchd_command_may_target_hermes(
    command_variant: str,
    iter_command_words,
    command_segment,
    skip_whitespace,
    read_word,
    deobfuscate_word,
    redirect_re,
) -> bool:
    """Return True if a launchctl lifecycle command may target Hermes or an unresolved target."""
    checked = 0
    for start, _, word in iter_command_words(command_variant):
        exe = os.path.basename(deobfuscate_word(word)).lower()
        if exe != "launchctl":
            continue
        segment = command_segment(command_variant, start)
        if _LAUNCHD_HERMES_TOKEN_RE.search(segment) or "hermes" in segment.lower():
            return True
        words = _launchd_segment_tokens(
            segment, skip_whitespace, read_word, redirect_re
        )
        if len(words) < 2:
            return True
        subcmd = deobfuscate_word(words[1]).lower()
        if _LAUNCHD_DYNAMIC_CHARS_RE.search(subcmd):
            return True
        if subcmd not in _LAUNCHD_LIFECYCLE_VERBS:
            continue
        checked += 1
        targets = _extract_launchd_targets(subcmd, words[2:], deobfuscate_word)
        if not targets or any(
            not _launchd_target_is_concrete_unrelated(t) for t in targets
        ):
            return True
    # A launchctl run by xargs or find -exec is not a command word, so the loop never checks it.
    return checked < len(_LAUNCHD_LIFECYCLE_CALL_RE.findall(command_variant))


class LaunchdHermesMatcher:
    """Custom matcher for `_LAUNCHD_HERMES_DESCRIPTION` in `DANGEROUS_PATTERNS_COMPILED`."""

    def __init__(self, pattern: str, flags: int) -> None:
        self._pattern_re = re.compile(pattern, flags)

    def search(self, text: str):
        match = self._pattern_re.search(text)
        if not match:
            return None
        from approval.detection.patterns import (
            _SHELL_REDIRECTION_RE,
            _deobfuscate_shell_word_for_detection,
            _iter_shell_command_word_spans,
            _read_shell_word,
            _shell_command_segment,
            _skip_shell_whitespace,
        )

        if launchd_command_may_target_hermes(
            text,
            _iter_shell_command_word_spans,
            _shell_command_segment,
            _skip_shell_whitespace,
            _read_shell_word,
            _deobfuscate_shell_word_for_detection,
            _SHELL_REDIRECTION_RE,
        ):
            return match
        return None
