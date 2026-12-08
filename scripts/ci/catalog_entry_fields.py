#!/usr/bin/env python3
"""Read the PR-controlled clone source of one catalog entry and print it as one JSON object.

Prints ``{"REPO": ..., "SHA": ..., "SUBDIR": ..., "ATTESTED": ..., "README": ...,
"REQUIRES_HERMES": ..., "BAD": ...}`` (``README`` is ``"false"`` only when the entry sets
``readme: false``, the Marketplace opt-out the README-reachability gate exempts),
every value a string (``ATTESTED`` is newline-separated). These fields are
PR-controlled, so the entry is rejected here (non-empty ``BAD``) before anything uses them: the
clone must be remote-only and the subdir a plain relative path, or the pinned sha ends up
validating files outside the pinned commit. Run it with ``python3 -I``: cwd is the PR tree, and
isolated mode keeps the PR checkout's own modules off ``sys.path`` so they cannot shadow this
parser's imports. ruamel.yaml comes from installed packages.

    catalog_entry_fields.py <entry.yaml>
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from ruamel.yaml import YAML


def _load(path: str) -> object:
    try:
        with open(path, encoding="utf-8") as fh:  # windows-footgun: ok — Linux CI, same codec as the structural validator
            return YAML(typ="safe").load(fh)
    except Exception:  # health: allow BLE001 -- every read or parse failure is the "unparseable" verdict
        return None


def _rejection(data: object, repo: str, sha: object, subdir_raw: object, subdir: str) -> str:
    if data is None:
        return "entry yaml is empty or unparseable"
    if not isinstance(data, dict):
        return "entry yaml must be a mapping"
    if not re.fullmatch(r"https://\S+", repo):
        # No whitespace either: the value is echoed into the log, where a newline would smuggle
        # workflow commands like ::error::.
        return "repo must be an https:// git URL"
    if not isinstance(sha, str):
        return "sha must be a string"
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        # A ref name would validate the branch tip, not the pin; a leading '-' would become a
        # checkout option.
        return "sha must be exactly 40 lowercase hex characters"
    if not isinstance(subdir_raw, str):
        # Never coerce: a falsy non-string (0, false) would silently mean the clone root while
        # the structural gate rejects the entry.
        return "subdir must be a string"
    if subdir and (not re.fullmatch(r"[A-Za-z0-9._/-]+", subdir)
                   or any(seg in ("", ".", "..") for seg in subdir.split("/"))):
        return "subdir must be a relative path without '.' or '..' segments"
    return ""


def _attested(data: object) -> tuple[list[str], str]:
    """The ``attested_binaries`` paths (README rule 17) and the rejection for a bad one.

    Each is joined onto the clone and echoed into the log, so it must be a plain relative path:
    no absolute path, no '.' or '..' segment, no whitespace.
    """
    paths = data.get("attested_binaries") if isinstance(data, dict) else None
    if not isinstance(paths, list):
        return [], ""
    for path in paths:
        if not (isinstance(path, str) and re.fullmatch(r"[A-Za-z0-9._/-]+", path)
                and not any(seg in ("", ".", "..") for seg in path.split("/"))):
            return [], f"attested_binaries entry {path!r} is not a plain relative path"
    return paths, ""


# The comparator clauses the structural validator accepts (``>=0.19``, ``<0.23.6``, comma = AND).
_REQUIRES_HERMES_RE = re.compile(r"(?:>=|<=|==|!=|>|<)\s*\d+(?:\.\d+)*")


def _requires_hermes(data: object) -> tuple[str, str]:
    """The entry's ``requires_hermes`` spec and the rejection for a malformed one.

    The gate compares it with the core it validates against and echoes it into the log, so only
    the structural validator's comparator clauses pass.
    """
    spec = data.get("requires_hermes", "") if isinstance(data, dict) else ""
    if spec is None:
        spec = ""
    if not isinstance(spec, str):
        return "", "requires_hermes must be a string"
    if spec.strip() and not all(_REQUIRES_HERMES_RE.fullmatch(clause.strip()) for clause in spec.split(",")):
        return "", "requires_hermes must be comparator clauses like '>=0.19'"
    return spec.strip(), ""


_KNOWN_PLATFORMS = frozenset({"linux", "macos", "windows"})


def _platforms(data: object) -> list[str]:
    platforms = data.get("platforms") if isinstance(data, dict) else None
    if not isinstance(platforms, list):
        return []
    return [p for p in platforms if isinstance(p, str) and p in _KNOWN_PLATFORMS]


def source_fields(data: object) -> dict[str, str]:
    """REPO, SHA, SUBDIR, ATTESTED, DEFAULT, PLATFORMS, REQUIRES_HERMES and the BAD verdict for a parsed entry."""
    mapping = data if isinstance(data, dict) else {}
    repo = str(mapping.get("repo", ""))
    sha = mapping.get("sha", "")
    subdir_raw = mapping.get("subdir", "")
    if subdir_raw is None:
        subdir_raw = ""  # `subdir:` with no value means the repo root
    subdir = subdir_raw if isinstance(subdir_raw, str) else ""
    attested, attested_bad = _attested(data)
    requires_hermes, requires_bad = _requires_hermes(data)
    bad = _rejection(data, repo, sha, subdir_raw, subdir) or attested_bad or requires_bad
    return {
        "REPO": repo,
        "SHA": str(sha),
        "SUBDIR": subdir,
        "ATTESTED": "\n".join(attested),
        # A ``default: ">=X"`` spec is a default too (on Hermes X+), so it gets the same venv-rebuild lint.
        "DEFAULT": "true" if mapping.get("default") is True or (
            isinstance(mapping.get("default"), str) and mapping["default"].strip()) else "",
        # Only a literal `readme: false` opts out (extract-plugins.py reads it the same way);
        # anything else — absent, true, a stray string — leaves the pane on.
        "README": "false" if mapping.get("readme") is False else "",
        "PLATFORMS": "\n".join(_platforms(data)),
        "REQUIRES_HERMES": requires_hermes,
        "BAD": bad,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a catalog entry's clone source.")
    parser.add_argument("entry")
    args = parser.parse_args(argv)
    print(json.dumps(source_fields(_load(args.entry))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
