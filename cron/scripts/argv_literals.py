"""Preserve literal Python argv boundaries in scheduled command checks."""

import ast
import re
import shlex

# Recognize argv element boundaries before shell tokenization removes their quotes. Commas and
# brackets inside a quoted value stay literal, including IPv6 hosts and command-shaped values.
_ARGV_STRING_LITERAL = r'''(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")'''
_ARGV_LITERAL_LIST = re.compile(
    rf"\[\s*{_ARGV_STRING_LITERAL}(?:\s*,\s*{_ARGV_STRING_LITERAL})*\s*,?\s*\]"
)


def quote_argv_lists(text: str) -> str:
    """Represent Python argv literals as separate commands with shell-quoted argument values."""
    def quote_argv(match: re.Match[str]) -> str:
        try:
            argv = ast.literal_eval(match.group())
        except (ValueError, SyntaxError):
            return match.group()
        # Re-quoting preserves argument ownership and prevents Python literal `$()` / backticks
        # from being mistaken for executable shell substitutions. Separate lists cannot share args.
        return "; " + shlex.join(argv) + " ;"

    return _ARGV_LITERAL_LIST.sub(quote_argv, text)


def command_pipelines(text: str):
    """Keep quoted separators, nested groups and continued pipelines together."""
    from approval.detection.parser_budget import _scan_shell

    start = depth = 0
    for kind, i, _, quote in _scan_shell(text, subst="uq", comments=True):
        if kind != "char" or quote is not None or i < start:
            continue
        char = text[i]
        if char in "({":
            depth += 1
        elif char in ")}" and depth:
            depth -= 1
        elif not depth and (char == ";" or text.startswith(("&&", "||"), i)
                            or (char == "\n" and not text[start:i].rstrip().endswith(("|", "|&")))):
            yield text[start:i]
            start = i + (2 if char in "&|" else 1)
    yield text[start:]
