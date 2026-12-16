"""Faster argparse construction for the ``hermes`` CLI.

Building the full ``hermes`` tree creates ~460 sub-parsers, and every
``ArgumentParser.__init__`` / ``add_argument_group`` calls ``gettext`` several
times. CPython's ``gettext.translation`` caches only catalogs it *finds*: with
no ``.mo`` file for argparse's strings (the normal case) every call re-walks
the locale directories with ``os.path.exists``, ~1,400 times per launch. That
alone is a sizeable share of every ``hermes <subcommand>`` start.

:func:`memoize_argparse_gettext` gives argparse's two translation hooks the
process-lifetime caching CPython already applies to catalogs it finds. The
answer for a given string cannot change within a process unless a catalog is
installed mid-run, which Hermes never does.
"""
from __future__ import annotations

import argparse
import functools


def memoize_argparse_gettext() -> bool:
    """Memoize ``argparse._`` / ``argparse.ngettext``; idempotent. True when hooks were wrapped now."""
    namespace = vars(argparse)  # private module globals argparse resolves at call time
    hook = namespace.get("_")
    if not callable(hook) or hasattr(hook, "cache_info"):
        return False
    namespace["_"] = functools.lru_cache(maxsize=None)(hook)
    plural = namespace.get("ngettext")
    if callable(plural) and not hasattr(plural, "cache_info"):
        namespace["ngettext"] = functools.lru_cache(maxsize=None)(plural)
    return True
