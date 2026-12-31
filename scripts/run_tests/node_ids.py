"""Positional pytest node IDs for the file-granular test runner."""

from __future__ import annotations

import argparse
import sys


def translate_node_id_selectors(
    args: argparse.Namespace,
    bare_passthrough: list[str],
    explicit_passthrough: list[str],
) -> list[str]:
    """Translate ``file.py::test_x`` positional node-id selectors into ``file.py`` + ``-k``."""
    if not args.paths_positional:
        return bare_passthrough
    node_id_selectors: list[tuple[str, str]] = []
    translated: list[str] = []
    for raw in args.paths_positional:
        if "::" not in raw:
            translated.append(raw)
            continue
        file_part, _, selector = raw.partition("::")
        leaf = selector.rsplit("::", 1)[-1].split("[", 1)[0]
        node_id_selectors.append((raw, leaf))
        translated.append(file_part)
    if not node_id_selectors:
        return bare_passthrough
    args.paths_positional = translated
    keys = [leaf for _, leaf in node_id_selectors]
    expr = " or ".join(dict.fromkeys(keys))
    for raw, leaf in node_id_selectors:
        print(
            f"note: '{raw}' is a pytest node id; this runner is "
            f"file-granular. Running the file with -k {leaf!r}.",
            file=sys.stderr,
        )
    if not any(
        t == "-k" or t.startswith("-k=") or (t.startswith("-k") and len(t) > 2)
        for t in bare_passthrough + explicit_passthrough
    ):
        return bare_passthrough + ["-k", expr]
    return bare_passthrough
