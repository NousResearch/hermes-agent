"""A PowerShell delete next to a list whose joined paths fall apart (#147373).

PowerShell's comma binds tighter than ``+``: ``'a', $env:X + '\b'`` is the list ``a``, ``$env:X``, ``\b``, so a delete
over it removes all of ``$env:X``. ``('a', ($env:X + '\b'))`` is one path per item. A reviewer model reads the first as
the second, so the description is in ``SMART_MANUAL_ONLY_DESCRIPTIONS``: a person decides, one command at a time.
"""

import re

PS_SPLIT_LIST_DELETE_DESCRIPTION = "PowerShell delete over a list that splits joined paths into their parent folders"

_DELETE_VERB_RE = re.compile(r"(?i)(?<![\w-])(?:remove-item|rmdir|erase|del|rd|ri|rm)(?![\w-])")
# An item and its `+`: a variable with properties and indexes, a .NET call or a string. bash may escape `$` and quotes.
_JOINED_ITEM_RE = re.compile(
    r"""(?:\s|\#[^\n]*\n)*+(?:\\?\$(?:\{[^}\n]{1,100}\}|[\w:]+)(?:\.\w+|\[[^\]\n]{1,40}\])*+"""
    r"""|\[[\w.]{1,100}\]::\w+(?:\([^()\n]{0,200}\))?|\\?["'][^"'\n]{0,300}["'])\s*+\+(?![+=])""")
_BRACKET_OR_COMMA_RE = re.compile(r"\$\{[^}\n]{1,100}\}|[(),]")


def deletes_over_split_list(script: str) -> bool:
    """Whether *script*, one ``powershell`` command, has both. Commas in a method call (``$s.Replace('a', $b + 'c')``)
    separate arguments and build no list; those in a cmdlet's brackets (``rm('a', $b + 'c')``) do."""
    if not _DELETE_VERB_RE.search(script):
        return False
    in_call = [False]
    for match in _BRACKET_OR_COMMA_RE.finditer(script):
        token, start = match[0], match.start()
        if token == "(":
            in_call.append(bool(re.search(r"(?:\.|::)\w+$", script[max(0, start - 80):start])))
        elif token == ")":
            if len(in_call) > 1:
                in_call.pop()
        elif token == "," and not in_call[-1] and _JOINED_ITEM_RE.match(script, match.end()):
            return True
    return False
