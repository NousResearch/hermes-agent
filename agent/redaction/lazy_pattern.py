"""Module-level redaction regexes, compiled on first use instead of at import.

The redaction modules define a few hundred patterns, and compiling them cost every process ~20 ms
at import, though most CLI commands never redact anything. ``agent.redact`` must still be imported
where it is today (its import snapshots ``HERMES_REDACT_SECRETS``), so the patterns, not the
import, are what is deferred: what each one matches is unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial
from typing import Any, cast

# Copied onto the instance on first use, so later calls are plain attribute reads of the compiled
# pattern's own bound methods: no per-call indirection on the redaction hot path.
_PATTERN_ATTRS = (
    "search", "match", "fullmatch", "split", "findall", "finditer", "sub", "subn", "scanner",
    "pattern", "flags", "groups", "groupindex",
)


class LazyPattern:
    """A compiled ``re.Pattern`` that is built by ``build`` the first time any attribute is read.

    It is not the pattern itself: ``match.re`` is the compiled pattern, never this object, so a
    pattern that code identifies by ``match.re is <PATTERN>`` must stay an eager ``re.compile``."""

    def __init__(self, build: Callable[[], re.Pattern[str]]) -> None:
        self._build = build

    def __getattr__(self, name: str) -> Any:
        compiled = self.__dict__.get("_compiled")
        if compiled is None:
            # Two threads may both build it; the patterns are equal and either one is kept.
            compiled = self._compiled = self._build()
            for attr in _PATTERN_ATTRS:
                setattr(self, attr, getattr(compiled, attr))
        return getattr(compiled, name)


def lazy_pattern(build: Callable[[], re.Pattern[str]]) -> re.Pattern[str]:
    """The pattern ``build`` returns, built on first use.

    Typed as the pattern it stands for (``re.Pattern`` cannot be subclassed): its users only read
    its attributes, which it forwards; see :class:`LazyPattern` for the one thing it cannot be.
    """
    return cast("re.Pattern[str]", LazyPattern(build))


def lazy_compile(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """``re.compile(pattern, flags)``, compiled on first use (see :func:`lazy_pattern`)."""
    return lazy_pattern(partial(re.compile, pattern, flags))
