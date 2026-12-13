"""Pre-import fast path for unambiguous local ``hermes skills list``.

Runs before ``hermes_cli/main.py``'s ``env_loader``/dotenv setup and argparse
construction when no env files, managed overlays, external secret sources,
container routing, or pending update debt exist, and delegates directly to
the canonical ``hermes_cli.skills_hub.do_list``.
"""

from __future__ import annotations

import sys

_VALID_SOURCES = frozenset({"all", "hub", "builtin", "local"})


def _parse_fast_skills_list_argv(argv: list[str]) -> tuple[str, bool] | None:
    """Parse ``['skills', 'list', (--source <src>)?, (--enabled-only)?]``, else None."""
    if len(argv) < 2 or argv[0] != "skills" or argv[1] != "list":
        return None
    source = "all"
    enabled_only = False
    idx = 2
    while idx < len(argv):
        token = argv[idx]
        if token == "--enabled-only":
            enabled_only = True
            idx += 1
        elif token == "--source":
            if idx + 1 >= len(argv) or argv[idx + 1] not in _VALID_SOURCES:
                return None
            source = argv[idx + 1]
            idx += 2
        elif token.startswith("--source="):
            value = token.split("=", 1)[1]
            if value not in _VALID_SOURCES:
                return None
            source = value
            idx += 1
        else:
            return None
    return source, enabled_only


def try_fast_skills_list(argv: list[str]) -> bool:
    """Answer unambiguous local ``hermes skills list`` before ``main.py``'s heavy import wall."""
    parsed = _parse_fast_skills_list_argv(argv)
    if parsed is None:
        return False
    if "hermes_cli.skills_hub" in sys.modules:
        return False

    from hermes_cli.main_subcommands import (  # health: allow PLC0415 -- shared pre-import safety gate
        can_use_preimport_local_query,
        emit_passive_runtime_warning,
    )

    if can_use_preimport_local_query() is None:
        return False

    emit_passive_runtime_warning()
    source, enabled_only = parsed
    from hermes_cli.skills_hub import do_list  # health: allow PLC0415 -- canonical skills list renderer

    do_list(source_filter=source, enabled_only=enabled_only)
    return True
