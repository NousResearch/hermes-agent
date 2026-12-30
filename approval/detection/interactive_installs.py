"""Stateless, attended-only package-install advisory (SECURITY.md §3.2).

This is deliberately not a dangerous-pattern rule: unattended callers must keep
working. The gate owns the decision whether an approver is actually present.
The detector never inspects the filesystem, guesses Python environment scope,
or retains downloaded paths/session state.
"""
from __future__ import annotations

import re

from approval.detection import parser_budget, patterns

INSTALL_DESCRIPTION = "package installation (may execute package code)"
_PIP = re.compile(r"pip(?:3(?:\.\d+)?)?$")
_PYTHON = re.compile(r"python(?:3(?:\.\d+)?)?$")
_QUERY_FLAGS = {"-h", "--help", "--version", "--dry-run"}
# Only options that consume a separate value *before* the subcommand. An
# option operand must not be mistaken for the subcommand itself.
_GLOBAL_VALUES = {
    "--python", "--proxy", "--timeout", "--retries", "--cache-dir", "--log",
    "--cert", "--client-cert", "--directory", "--project", "--config-file",
    "--prefix", "--registry", "--userconfig", "--globalconfig", "--cwd", "-C",
}


def _subcommand(args: list[str]) -> tuple[str, list[str], list[str]]:
    """Return command, its operands, and leading options (without their values)."""
    options = []
    i = 0
    while i < len(args):
        word = args[i]
        if word == "--":
            i += 1
            break
        if not word.startswith("-"):
            break
        key = word.split("=", 1)[0]
        options.append(word)
        i += 2 if key == word and key in _GLOBAL_VALUES else 1
    return (args[i], args[i + 1:], options) if i < len(args) else ("", [], options)


def _pip_install(args: list[str]) -> bool:
    verb, rest, leading = _subcommand(args)
    if verb != "install" or not rest or _QUERY_FLAGS.intersection(leading + rest):
        return False
    # Leave ordinary explicitly scoped/project restoration alone; pip can
    # install into a venv or system from otherwise identical command text.
    return not any(
        arg.split("=", 1)[0] in {"--requirement", "--editable", "--target", "--prefix", "--root"}
        or arg.startswith(("-r", "-e", "-t")) and not arg.startswith("--")
        for arg in leading + rest
    )


def _install(tokens: list[str]) -> bool:
    name = tokens[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
    name = re.sub(r"\.(?:exe|cmd|bat)$", "", name)
    args = tokens[1:]
    if _PIP.fullmatch(name):
        return _pip_install(args)
    if _PYTHON.fullmatch(name):
        # The module is a program only when -m is Python's own option, not
        # an argument to an already selected script or a quoted string.
        verb, rest, leading = _subcommand(args)
        if verb == "pip" and "-m" in leading and not {"-c", "-V", "--version", "-h", "--help"}.intersection(leading):
            return _pip_install(rest)
        return False
    verb, rest, leading = _subcommand(args)
    if name == "uv" and verb in {"pip", "tool"}:
        if _QUERY_FLAGS.intersection(leading):
            return False
        if verb == "pip":
            return _pip_install(rest)
        verb, rest, leading = _subcommand(rest)
        return verb == "install" and bool(rest) and not _QUERY_FLAGS.intersection(leading + rest)
    if name == "pipx":
        return verb == "install" and bool(rest) and not _QUERY_FLAGS.intersection(leading + rest)
    if name in {"npm", "pnpm"}:
        return (verb in {"install", "i", "add"} and bool(rest)
                and not _QUERY_FLAGS.intersection(leading + rest)
                and any(arg in {"-g", "--global", "--global=true"} for arg in leading + rest))
    return False


def detect_interactive_install(command: str) -> bool:
    """Look only at executable positions using the existing bounded shell projections.

    No new hardline verdict on ambiguity: the existing floor/scan owns that decision.
    This advisory is not a shell interpreter or an adversarial containment boundary.
    """
    try:
        with parser_budget.parser_budget(command):
            if patterns._command_parser_limit_exceeded(command):
                return False
            for variant in patterns._command_detection_variants(command):
                for start, _, _ in patterns._iter_shell_command_word_spans(variant):
                    words = patterns._shell_segment_tokens(patterns._shell_command_segment(variant, start), 0)
                    if words and _install(words):
                        return True
    except (parser_budget.ParserBudgetExceeded, RecursionError):
        return False
    return False
