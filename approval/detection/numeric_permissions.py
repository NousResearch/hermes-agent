"""Numeric spellings of the chmod/chown rules: octal world-writable modes and uid 0 as the owner.

Kept out of ``DANGEROUS_PATTERNS``: the gate takes the first match only, so a row there would answer
for the rest of the command, and a saved ``chmod 777`` approval would then cover
``chmod 0777 d && git reset --hard``. The scan reports these only when nothing else matched. They
share the keys of the ``chmod 777`` / ``chown -R root`` rows, so answers saved for those count here.
"""

import re

# An octal mode whose last ("other") digit carries the write bit (2/3/6/7): 0777, 1777, 757, 077.
# The {2,3} floor keeps one- and two-digit words (`chmod 2 files`, `echo chmod 7`) out; the cap keeps
# 7775 (other = 5) out, and the end check keeps dates and paths (`grep chmod 2026/notes.md`) out.
_WORLD_WRITABLE_OCTAL = r'0*[0-7]{2,3}[2367](?![\w./:,*-])'
# Only options chmod has: in `strace -e trace=chmod -p 1236` the number belongs to `-p`.
# The option loops are capped because an option word can hold the command name again, which made long
# runs of it quadratic.
_CHMOD_OPTIONS = r'(?:(?:-(?-i:[cfhvHLPR]+)|--[a-z-]*)\s+){0,16}'
# Owner uid 0 (root) as `0`, `00`, `+0`, `0:...`, `0.0`; `0123` (uid 123) and `10` are not root.
_ROOT_UID = r'\+?0+\b'
# Options before the owner. `--from` (GNU also takes `--f`, `--fr`, `--fro`) owns the next word, which
# is the OLD owner: `--from 0 1000:1000` gives files away from root.
_CHOWN_OPTIONS = r'(?:(?:--fr?o?m?\s+\S+|-(?!-fr?o?m?\s)\S+)\s+){0,16}'

_FLAGS = re.IGNORECASE | re.DOTALL
NUMERIC_PERMISSION_PATTERNS = [
    (re.compile(r'\bchmod\s+' + _CHMOD_OPTIONS + _WORLD_WRITABLE_OCTAL, _FLAGS), "world/other-writable permissions"),
    (re.compile(r'\bchown\s+-(?!-)\S*R\s+' + _ROOT_UID, _FLAGS), "recursive chown to root"),
    # Only in the owner position: a `.*` before the uid would match `&& sleep 0.5` and add backtracking.
    (re.compile(r'\bchown\s+--recur[a-z]*\s+' + _CHOWN_OPTIONS + _ROOT_UID, _FLAGS),
     "recursive chown to root (long flag)"),
]


def numeric_permission_findings(command_variant: str) -> list[str]:
    """Descriptions (= pattern keys) of the numeric chmod/chown rules *command_variant* matches."""
    return [description for pattern, description in NUMERIC_PERMISSION_PATTERNS if pattern.search(command_variant)]
