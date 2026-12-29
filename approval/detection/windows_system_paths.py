"""Approval rules for writes into the Windows system folders (``C:\\Windows``, ``Program Files``, ``ProgramData``).

Pure regex text with no lookaround, the Windows counterpart of the ``/etc`` write rules.
"""

# One of the folders at a drive root, in the spellings a shell on Windows uses: `C:/Windows` (`C:\Windows`
# arrives in this form through the Windows-path detection variant), Git Bash `/c/Windows`, WSL `/mnt/c/Windows`,
# Cygwin `/cygdrive/c/Windows`. Input is lowercased, and an escaped blank (`Program\ Files`) arrives as a plain one.
# The quote lets the name alone be quoted: `/c/"Program Files"/app`.
_FOLDER = r'(?:[a-z]:|/(?:mnt/|cygdrive/)?[a-z])/+["\']?(?:windows|program files(?: \(x86\))?|programdata)'
# The path as a whole word whose folder name ends there: `C:/Windows.old`, `C:/ProgramDataBackup` and a quoted
# `C:/Program Files Backup` are other folders. A blank ends the name only outside quotes.
_TARGET = (r'(?:"' + _FOLDER + r'(?:[/"]|$)|\'' + _FOLDER + r'(?:[/\']|$)|'
           + _FOLDER + r'(?:[/"\'\s;&|)<>`]|$))')
# The words of ONE command before the path: up to a `;`, `&`, `|` or line break, any of which a quoted word may
# hold (`sed -i 's|a|b|' file`).
_WORDS = r'(?:[^\n;&|"\']|"[^"\n]*"|\'[^\'\n]*\')*'
# The path starts its word (`/home/c/windows` is no drive path) on the same line, also as a long option's value.
_OPERAND = _WORDS + r'[ \t](?:--[a-z-]+=)?' + _TARGET


def windows_system_write_patterns() -> list[tuple[str, str]]:
    """Rules that ask before a redirect, ``tee``, ``sed -i`` or ``cp``/``mv`` names such a folder.

    The command rules read one command only, because programs under ``Program Files`` are often named by their
    full path in the command or on the line that follows. ``-cp`` is another program's option (a Java class path)."""
    return [
        (r'>>?\s*' + _TARGET, "overwrite file in Windows system folder via redirection"),
        (r'\btee\b' + _OPERAND, "overwrite file in Windows system folder via tee"),
        (r'\bsed\s+-[^\s]*i' + _OPERAND, "in-place edit in Windows system folder"),
        (r'(?:^|[^-\w])(cp|mv)\b' + _OPERAND, "copy/move file into Windows system folder"),
    ]
