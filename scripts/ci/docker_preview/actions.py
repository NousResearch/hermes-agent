"""GitHub Actions step I/O: ``$GITHUB_OUTPUT``, ``$GITHUB_STEP_SUMMARY`` and annotations."""
from __future__ import annotations

from collections.abc import Mapping


def annotate(level: str, title: str, message: str) -> None:
    """One ``::<level> title=<title>::<message>`` workflow command on stdout."""


def write_outputs(env: Mapping[str, str], values: Mapping[str, str]) -> None:
    """Append ``key=value`` lines to ``$GITHUB_OUTPUT``."""


def append_summary(env: Mapping[str, str], text: str) -> None:
    """Append ``text`` to ``$GITHUB_STEP_SUMMARY`` when the step has one."""
