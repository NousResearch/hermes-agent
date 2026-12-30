"""Head-of-output startup-warning filter for background process readers.

``bash -lic`` without a tty prints two job-control warnings at startup, and bash
translates them on non-English locales, so the English substrings alone miss the pair.
Translation preserves the shapes instead (#179355): the pgrp warning keeps its program
name and the parenthesized pgrp (``bash: <text> (-N): ``), and its companion is the
immediately following ``bash:`` line with NO second colon — a real ``bash: cmd: error``
line keeps one. The warnings arrive in separate write()s (1393403d), so the
pgrp/companion pairing flag travels across chunks in the reader's ``head_state``.
"""

import re
from typing import Optional

# Cheap exact case: the English warning texts (the translations below keep the shapes).
SHELL_NOISE_SUBSTRINGS = (
    "no job control in this shell", "cannot set terminal process group",
    "tcsetattr: Inappropriate ioctl for device")

# The pgrp warning's translation-stable shape: program name + parenthesized pgrp + colon.
_PGFAIL_RE = re.compile(r"^bash: .*\(-?\d+\): ")


def clean_shell_noise(text: str, head_state: Optional[dict] = None) -> str:
    """Strip shell startup warnings from the beginning of ``text``.

    ``head_state`` carries "pgfail" (the pgrp warning was seen) across the calls so a
    reader waking between the two writes can still match the companion; the pairing only
    fires on the line right after the pgrp warning.
    """
    state = head_state if head_state is not None else {}
    lines = text.split("\n")
    saw_pgfail = bool(state.get("pgfail"))
    while lines:
        line = lines[0]
        if any(noise in line for noise in SHELL_NOISE_SUBSTRINGS):
            lines.pop(0)
        elif _PGFAIL_RE.match(line):
            lines.pop(0)
            saw_pgfail = True
        elif saw_pgfail and line.startswith("bash:") and ":" not in line[5:]:
            lines.pop(0)
            saw_pgfail = False
        else:
            break
    if head_state is not None:
        head_state["pgfail"] = saw_pgfail
    return "\n".join(lines)
