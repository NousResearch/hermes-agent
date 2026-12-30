"""Tells a literal credential from a reference among flag values that start with ``$``.

``--token $TOKEN`` names a value and stays readable, also when the flag pattern cut it at a space (``$(cat``). A value is a
literal only where no such form can be meant.
"""

import re

_LITERAL_RE = re.compile(
    # A crypt hash: ``$2b$12$…``, ``$6$…``. ``$1$NAME`` can be a shell parameter and a variable.
    r"\$(?:\d\w?|y|apr1|argon2\w*|scrypt|pbkdf2[\w-]*)\$(?:[^\s\"'$]{1,64}\$|[^\s\"'$]{16})"
    # No variable name goes on like this: ``$ecret!``. ``*`` and ``~`` can also close Markdown: ``**$TOKEN**``.
    r"|\$[A-Za-z_]\w*(?:[!#^]|[*~]+\w)"
)


def is_literal_flag_value(value: str) -> bool:
    return _LITERAL_RE.match(value) is not None
