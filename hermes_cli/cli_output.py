"""Shared CLI output helpers (``print_*`` + ``prompt()``) for the setup/config wizards."""

import sys

from wcwidth import iter_graphemes, wcswidth

from agent.i18n import t
from hermes_cli.colors import Colors, color
from hermes_cli.secret_prompt import masked_secret_prompt


def print_info(text: str) -> None:
    print(color(f"  {text}", Colors.DIM))


def print_success(text: str) -> None:
    print(color(f"✓ {text}", Colors.GREEN))


def print_warning(text: str) -> None:
    print(color(f"⚠ {text}", Colors.YELLOW))


def print_error(text: str) -> None:
    print(color(f"✗ {text}", Colors.RED))


def print_header(text: str) -> None:
    print(color(f"\n  {text}", Colors.YELLOW))


def print_truncated(more: int | None, hint: str = "") -> None:
    """Footer for a capped listing so a cut list never reads as the whole list.

    ``more`` is the exact number of hidden rows, or ``None`` when the caller only probed
    one row past its cap (``LIMIT n+1``) and knows just that at least one more exists.
    ``hint`` names how to see the rest (``"use --limit 40 to see more"``).
    """
    count = t("cli.shared.n_more", count=str(more)) if more is not None else t("cli.shared.more_not_shown")
    suffix = f" ({hint})" if hint else ""
    print(color(f"  … {count}{suffix}", Colors.DIM))


def fit_cells(text: str, limit: int, width: int = 0, marker: str = "", *, by_character: bool = False) -> str:
    """One table cell: ``text`` cut to ``limit`` terminal cells, then padded to ``width``.

    ``str`` slicing and ``f"{text:<n}"`` count characters, but a CJK character takes two cells, so
    the columns after it drift. ``marker`` ends a cut text and counts toward ``limit``.

    Printed text is measured per grapheme: ``⚠️`` and a joined emoji are several characters drawn in
    two cells. ``by_character`` is for curses, which adds up the characters' own widths.
    """
    units = list(text) if by_character else list(iter_graphemes(text))
    sizes = [max(wcswidth(unit), 0) for unit in units]
    used = sum(sizes)
    if used > limit:
        budget = limit - len(marker)
        end = used = 0
        while end < len(units) and used + sizes[end] <= budget:
            used += sizes[end]
            end += 1
        text, used = "".join(units[:end]) + marker, used + len(marker)
    return text + " " * (width - used)


def line_input(prompt_text: str) -> str:
    """Read non-secret text with normal cursor-editing keys on a real TTY.

    Setup/model-selection commands run outside the chat's prompt_toolkit application, so a
    short-lived prompt is safe here. Redirected stdin/stdout keep the built-in ``input`` used by
    scripts, tests and numbered fallbacks.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return input(prompt_text)
    try:
        from prompt_toolkit import prompt as prompt_toolkit_prompt
        from prompt_toolkit.formatted_text import ANSI
    except ImportError:
        return input(prompt_text)
    try:
        return prompt_toolkit_prompt(ANSI(prompt_text))
    except (KeyboardInterrupt, EOFError):
        raise
    except Exception:
        # Some terminals report isatty() yet reject registering stdin with the asyncio selector
        # (macOS kqueue raises EINVAL for fd 0). Any prompt_toolkit runtime failure degrades to
        # the built-in reader, which needs no selector — the wizard proceeds instead of crashing.
        return input(prompt_text)


def prompt(question: str, default: str | None = None, password: bool = False) -> str:
    """Prompt for input (stripped), or ``default`` on plain Enter; "" on Ctrl-C/EOF."""
    suffix = f" [{default}]" if default else ""
    display = color(f"  {question}{suffix}: ", Colors.YELLOW)
    try:
        value = (masked_secret_prompt(display) if password else line_input(display)).strip()
        return value if value else (default or "")
    except (KeyboardInterrupt, EOFError):
        print()
        return ""


def prompt_yes_no(question: str, default: bool = True) -> bool:
    hint = t("cli.shared.yes_no_default_yes") if default else t("cli.shared.yes_no_default_no")
    answer = prompt(f"{question} ({hint})")
    if not answer:
        return default
    # Accept the English "y" as well as the localized affirmative initial (Y/n hint's first letter).
    yes_initial = t("cli.shared.yes_initial").strip().lower()
    return answer.lower().startswith(("y", yes_initial) if yes_initial else "y")
