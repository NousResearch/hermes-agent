"""Tells a literal credential from a reference among flag values that start with ``$`` or ``%``.

``--token $TOKEN`` and ``--token %TOKEN%`` name a value and stay readable, also when the flag pattern cut them at a
space (``$(cat``). A value is a literal only where no such form can be meant. ``{`` is left out: ``{token1`` is what an
f-string field with a space in it is cut to.
"""

import re

_LITERAL_RE = re.compile(
    r"\$(?:\d\w?|y|apr1|argon2\w*|scrypt|pbkdf2[\w-]*)\$[^\s\"']{8}"  # a crypt hash: ``$2b$12$…``, ``$6$…``
    r"|\$[A-Za-z_]\w*[!#^*~]"                                        # no variable name goes on like this: ``$ecret!``
    # One opaque word with a digit up to the end of the value: no closing ``%``, no ``%NAME:~0,3%``.
    r"|%(?=[\w.+/=!@#^*-]*\d)[\w.+/=!@#^*-]{8,}+(?=[\"'\\,;)\]]|$)"
)


def is_literal_flag_value(value: str) -> bool:
    return _LITERAL_RE.match(value) is not None
