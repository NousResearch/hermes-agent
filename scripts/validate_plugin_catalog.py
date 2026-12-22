#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Standalone structural validator for plugin-catalog entry files.

Validates ``plugin-catalog/*.yaml`` catalog entries and
``plugin-catalog/removed.yaml`` against the catalog contract schema, using
only stdlib + ruamel.yaml so the admission CI (and third-party repos) can run it
WITHOUT installing hermes-agent.

NOTE: this script intentionally duplicates the schema rules instead of
importing ``hermes_cli`` — the whole point is the no-install requirement for
cheap cross-repo CI use. The runtime twin of this schema lives in
``hermes_cli/plugin_catalog.py``; if the contract changes there, update the
rules here in lockstep.

Usage:
    python3 scripts/validate_plugin_catalog.py plugin-catalog/
    python3 scripts/validate_plugin_catalog.py plugin-catalog/<name>.yaml plugin-catalog/removed.yaml
    python3 scripts/validate_plugin_catalog.py --json plugin-catalog/

Exit codes: 0 = all files valid (warnings allowed), 1 = at least one error.
Human output is one ``<file>: ERROR: ...`` / ``<file>: warning: ...`` line
per finding; ``--json`` emits a machine-readable report on stdout instead.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

try:
    from ruamel.yaml import YAML, YAMLError
except ImportError:  # pragma: no cover - dependency guidance only
    print(
        "ERROR: ruamel.yaml is required (pip install ruamel.yaml==0.18.17)",
        file=sys.stderr,
    )
    sys.exit(2)

# \Z, not $: $ also matches just before a trailing newline, so a block scalar's
# "abc123\n" would sneak past a $-anchored check while the workflow's fullmatch
# rejects it. The two gates must see the same strings identically.
NAME_RE = re.compile(r"^[a-z0-9_-]{1,64}\Z")
SHA_RE = re.compile(r"^[0-9a-f]{40}\Z")
# ``removed.yaml`` is the removal list, so an entry of that name has no file it could live in.
RESERVED_NAME = "removed"
RESERVED_NAME_ERROR = f"name {RESERVED_NAME!r} is reserved ({RESERVED_NAME}.yaml is the removal list): the entry needs another name"
TIERS = ("official", "verified", "community")
# Tiers whose entries may set ``default: true`` (installed and enabled in every home).
DEFAULT_TIERS = ("official", "verified")
CATEGORIES = ("desktop", "memory", "platform", "web", "tools", "voice", "automation", "models", "general")
PLATFORMS = ("linux", "macos", "windows")
CAPABILITY_KEYS = (
    "provides_tools",
    "provides_hooks",
    "provides_middleware",
    "requires_env",
)
# Top-level keys the contract knows about. Unknown keys WARN (forward
# compatibility: newer catalogs must stay valid under older validators).
KNOWN_KEYS = {
    "name",
    "repo",
    "sha",
    "subdir",
    "description",
    "maintainer",
    "tier",
    "category",
    "requires_hermes",
    "docs_url",
    "version",
    "image",
    "screenshots",
    "readme",
    "platforms",
    "capabilities",
    "title",
    "onboarding",
    "default",
    "known_issues",
    "attested_binaries",
    "reviewed_scan_findings",
    "aliases",
}
MAX_ALIASES = 16
# Cosmetic labels attached to the pin. ``version`` is never parsed; ``image`` and ``screenshots``
# may only point at GitHub so the Desktop catalog browser and the docs site never fetch from
# third-party hosts and a raw URL pinned to the entry's commit stays as immutable as the sha.
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,31}\Z")
IMAGE_HOSTS = ("raw.githubusercontent.com", "github.com")
IMAGE_HOST_SUFFIX = ".githubusercontent.com"
MAX_SCREENSHOTS = 6
# ``readme: true`` makes the docs site render the README from the pinned commit; the build knows
# the raw-file URL scheme of these forges only.
README_REPO_HOSTS = ("github.com", "gitlab.com")
REQUIRED_KEYS = ("name", "repo", "sha", "description", "maintainer")

# One comparator clause of a requires_hermes spec, e.g. ">=0.19" or "!=1.2.3".
_COMPARATOR_RE = re.compile(r"^(>=|<=|==|!=|>|<)\s*\d+(\.\d+)*\Z")


def _is_allowed_image_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and bool(host) and (host in IMAGE_HOSTS or host.endswith(IMAGE_HOST_SUFFIX))


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _repo_host(repo: object) -> str:
    return (urlsplit(repo).hostname or "").lower() if isinstance(repo, str) else ""


def _is_docs_url(value: str) -> bool:
    """https with a real hostname; ``https://:443/x`` and ``https://user@/x`` pass the regex but carry no host."""
    if not re.fullmatch(r"https://[^\s/?#]+\S*", value):
        return False
    try:
        return bool(urlsplit(value).hostname)
    except ValueError:
        return False


def _check_page_fields(data: dict, errors: list[str]) -> None:
    """``screenshots``, ``docs_url`` and ``readme`` feed the entry's Marketplace page at /marketplace/<name>; all optional (README on by default)."""
    shots = data.get("screenshots")
    if shots is not None:
        if not isinstance(shots, list) or not all(isinstance(s, str) and _is_allowed_image_url(s) for s in shots):
            errors.append(
                f"screenshots must be a list of https URLs on {list(IMAGE_HOSTS)} or *{IMAGE_HOST_SUFFIX}"
            )
        elif len(shots) > MAX_SCREENSHOTS:
            errors.append(f"screenshots lists {len(shots)} URLs; at most {MAX_SCREENSHOTS} are shown")
    # The site renders docs_url as an <a href>; empty means "no docs link".
    docs_url = data.get("docs_url")
    if docs_url is not None and not (
        isinstance(docs_url, str) and (not docs_url.strip() or _is_docs_url(docs_url.strip()))
    ):
        errors.append(f"docs_url {docs_url!r} must be an https:// URL (the docs site renders it as a link)")
    readme = data.get("readme")
    if readme is not None:
        if not isinstance(readme, bool):
            errors.append(f"readme must be true or false, got {readme!r}")
        elif readme and _repo_host(data.get("repo")) not in README_REPO_HOSTS:
            errors.append(f"readme: true needs a repo on {list(README_REPO_HOSTS)} (the site fetches it from the pinned commit); omit it for other forges")


def _check_requires_hermes(spec: object, errors: list[str]) -> None:
    if not isinstance(spec, str):
        errors.append(f"requires_hermes must be a string, got {type(spec).__name__}")
        return
    if spec.strip() == "":
        return  # empty = no constraint
    for clause in spec.split(","):
        if not _COMPARATOR_RE.match(clause.strip()):
            errors.append(
                f"requires_hermes clause {clause.strip()!r} is not a valid "
                "comparator spec (expected e.g. '>=0.19')"
            )


def validate_entry(data: object) -> tuple[list[str], list[str]]:
    """Validate one catalog entry document. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ["top-level document must be a YAML mapping"], warnings

    for key in REQUIRED_KEYS:
        if key not in data:
            errors.append(f"missing required key: {key}")

    for key in sorted(set(data) - KNOWN_KEYS):
        warnings.append(f"unknown top-level key {key!r} (ignored by this validator)")

    name = data.get("name")
    if "name" in data and (not isinstance(name, str) or not NAME_RE.match(name)):
        errors.append(f"name {name!r} must match [a-z0-9_-]{{1,64}}")

    repo = data.get("repo")
    if "repo" in data and (
        not isinstance(repo, str) or not re.fullmatch(r"https://\S+", repo)
    ):
        errors.append(f"repo {repo!r} must be an https:// URL")

    # The admission CI joins subdir onto a pinned clone before validating its
    # manifest: it must be a plain relative path or it can point the gate at
    # files outside the pinned commit.
    subdir = data.get("subdir")
    # `subdir:` with no value is the repo root, as the runtime loader reads it.
    if subdir is not None:
        if not isinstance(subdir, str):
            errors.append("subdir must be a string")
        elif subdir and (
            not re.fullmatch(r"[A-Za-z0-9._/-]+", subdir)
            or any(seg in ("", ".", "..") for seg in subdir.split("/"))
        ):
            errors.append(
                f"subdir {subdir!r} must be a relative path without '.' or '..' segments"
            )

    sha = data.get("sha")
    if "sha" in data and (not isinstance(sha, str) or not SHA_RE.match(sha)):
        errors.append(f"sha {sha!r} must be exactly 40 lowercase hex characters")

    for key in ("description", "maintainer"):
        if key in data and not _is_nonempty_str(data[key]):
            errors.append(f"{key} must be a non-empty string")

    tier = data.get("tier", "community")
    if tier not in TIERS:
        errors.append(f"tier {tier!r} must be one of {list(TIERS)}")

    category = data.get("category", "desktop")
    if category not in CATEGORIES:
        errors.append(f"category {category!r} must be one of {list(CATEGORIES)}")

    if "requires_hermes" in data:
        _check_requires_hermes(data["requires_hermes"], errors)

    version = data.get("version")
    if version is not None and (not isinstance(version, str) or not VERSION_RE.match(version)):
        errors.append(f"version {version!r} must be 1-32 chars of [A-Za-z0-9._+-] (quote it in YAML)")

    image = data.get("image")
    if image is not None and (not isinstance(image, str) or not _is_allowed_image_url(image)):
        errors.append(f"image {image!r} must be an https URL on {list(IMAGE_HOSTS)} or *{IMAGE_HOST_SUFFIX}")

    _check_page_fields(data, errors)

    platforms = data.get("platforms", [])
    if platforms is None:
        platforms = []
    if not isinstance(platforms, list):
        errors.append("platforms must be a list")
    else:
        bad = [p for p in platforms if p not in PLATFORMS]
        if bad:
            errors.append(f"platforms {bad!r} not in allowed set {list(PLATFORMS)}")

    caps = data.get("capabilities", {})
    if caps is None:
        caps = {}
    if not isinstance(caps, dict):
        errors.append("capabilities must be a mapping")
    else:
        for key in sorted(set(caps) - set(CAPABILITY_KEYS)):
            warnings.append(f"unknown capabilities key {key!r}")
        for key in CAPABILITY_KEYS:
            if key not in caps:
                continue
            value = caps[key]
            if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value
            ):
                errors.append(f"capabilities.{key} must be a list of strings")

    # attested_binaries: relative paths to compiled files that carry a GitHub
    # build-provenance attestation (README rule 17). The CI gate verifies the
    # attestation; here we only shape-check the paths.
    _check_attested_binaries(data.get("attested_binaries"), errors)
    _check_reviewed_scan_findings(data.get("reviewed_scan_findings"), errors)
    _check_default(data, errors)

    return errors, warnings


def _check_default(data: dict, errors: list[str]) -> None:
    """``default: true`` installs the entry in every home (``default: ">=X"``: every home on Hermes X or
    newer), so only an entry Nous or the vendor stands behind (tier official or verified) may carry it."""
    default = data.get("default")
    if default is None:
        return
    if isinstance(default, str):
        if not default.strip() or not all(_COMPARATOR_RE.match(c.strip()) for c in default.split(",")):
            errors.append(f"default must be true, false or a Hermes version spec like '>=0.23.6', got {default!r}")
            return
    elif not isinstance(default, bool):
        errors.append(f"default must be true, false or a Hermes version spec like '>=0.23.6', got {default!r}")
        return
    if default and data.get("tier", "community") not in DEFAULT_TIERS:
        errors.append(f"default is only allowed on tier {' or '.join(DEFAULT_TIERS)} entries")


def _check_attested_binaries(attested: object, errors: list[str]) -> None:
    """Shape-check the optional ``attested_binaries`` list of relative paths."""
    if attested is None:
        return
    if not isinstance(attested, list) or not all(isinstance(p, str) for p in attested):
        errors.append("attested_binaries must be a list of strings")
        return
    for p in attested:
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", p) or any(
            seg in ("", ".", "..") for seg in p.split("/")
        ):
            errors.append(
                f"attested_binaries path {p!r} must be a relative path without '.' or '..' segments"
            )


# The scanner's finding key: its ``pattern_id``, the reported path and each reviewed line, all exact
# (never a pattern); the pin fixes the file's bytes, so its line numbers are stable.
_PATTERN_ID_RE = re.compile(r"[a-z0-9_]{1,64}")
_REVIEWED_FILE_RE = re.compile(r"[A-Za-z0-9._@+-]+(?:/[A-Za-z0-9._@+-]+)*")
_REVIEWED_KEYS = {"pattern_id", "file", "lines", "reason"}


def _reviewed_item_error(item: object) -> str | None:
    if not isinstance(item, dict) or set(item) != _REVIEWED_KEYS:
        return f"must be a mapping with exactly {sorted(_REVIEWED_KEYS)}"
    if not isinstance(item["pattern_id"], str) or not _PATTERN_ID_RE.fullmatch(item["pattern_id"]):
        return f"pattern_id {item['pattern_id']!r} must be a scanner pattern id ([a-z0-9_]{{1,64}})"
    path = item["file"]
    if (not isinstance(path, str) or not _REVIEWED_FILE_RE.fullmatch(path)
            or any(seg in (".", "..") for seg in path.split("/"))):
        return (f"file {path!r} must be the exact path the scanner reports, relative to the plugin "
                "directory (no wildcards, no '.' or '..' segments)")
    lines = item["lines"]
    if (not isinstance(lines, list) or not lines
            or not all(type(n) is int and n > 0 for n in lines) or len(set(lines)) != len(lines)):
        return (f"lines {lines!r} must be a non-empty list of distinct 1-based line numbers: the exact "
                "lines the maintainer reviewed in this file at this sha")
    if not _is_nonempty_str(item["reason"]) or "\n" in item["reason"]:
        return "reason must be a non-empty one-line string"
    return None


def _check_reviewed_scan_findings(reviewed: object, errors: list[str]) -> None:
    """Shape-check the maintainer-set ``reviewed_scan_findings`` list (README rule 7)."""
    if reviewed is None:
        return
    if not isinstance(reviewed, list):
        errors.append("reviewed_scan_findings must be a list")
        return
    seen: set[tuple] = set()
    for index, item in enumerate(reviewed):
        problem = _reviewed_item_error(item)
        if problem:
            errors.append(f"reviewed_scan_findings[{index}]: {problem}")
            continue
        key = (item["pattern_id"], item["file"])
        if key in seen:
            errors.append(f"reviewed_scan_findings[{index}]: {key[0]} in {key[1]} is listed twice")
        seen.add(key)


def validate_removed(data: object) -> tuple[list[str], list[str]]:
    """Validate the removed.yaml document. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ["top-level document must be a YAML mapping"], warnings

    removed = data.get("removed")
    if removed is None:
        errors.append(RESERVED_NAME_ERROR if data.get("name") == RESERVED_NAME else "missing required key: removed")
        return errors, warnings
    if not isinstance(removed, list):
        errors.append("removed must be a list")
        return errors, warnings

    for i, item in enumerate(removed):
        if not isinstance(item, dict):
            errors.append(f"removed[{i}] must be a mapping")
            continue
        if not _is_nonempty_str(item.get("name")):
            errors.append(f"removed[{i}] missing non-empty 'name'")
        for key in ("repo", "reason", "date"):
            if key in item and not isinstance(item[key], str):
                errors.append(f"removed[{i}].{key} must be a string")

    return errors, warnings


def _check_file_name(path: Path, data: object, errors: list[str]) -> None:
    """The file is ``<name>.yaml`` (README rule 21), so file and entry are one name and, in one directory,
    no two entries can share it. A missing or malformed name has its own error."""
    name = data.get("name") if isinstance(data, dict) else None
    if name == RESERVED_NAME:
        errors.append(RESERVED_NAME_ERROR)
    elif isinstance(name, str) and NAME_RE.match(name) and path.stem != name:
        errors.append(f"file name {path.name!r} must match the entry's name: rename it to '{name}.yaml'")


_TYPE_WORDS = {bool: "boolean", int: "number", float: "number", type(None): "null", str: "text", dict: "mapping"}


def _type_word(value: object) -> str:
    return _TYPE_WORDS.get(type(value), type(value).__name__)


def _written_aliases(path: Path) -> list:
    """The ``aliases`` of *path* with every item as the text in the file, to quote ``001`` where YAML reads 1."""
    with open(path, encoding="utf-8-sig") as fh:
        return YAML(typ="base", pure=True).load(fh)["aliases"]


def _parse_aliases(path: Path, data: dict) -> tuple[list[str], list[str]]:
    """(valid items, errors) of an entry's ``aliases``: the names the entry had in the catalog. The runtime twin is
    ``hermes_cli.plugin_naming.parse_catalog_aliases``; each error ends with its stable code."""
    raw = data.get("aliases")
    shape = "aliases must be a list of catalog names, got {} (alias-shape)"
    if not isinstance(raw, list):
        return [], [shape.format(_type_word(raw))] if "aliases" in data else []
    errors: list[str] = []
    if raw and data.get("default"):
        errors.append("an entry with default: true cannot have aliases (alias-on-default)")
    if len(raw) > MAX_ALIASES:
        errors.append(f"aliases has {len(raw)} items; only the first {MAX_ALIASES} count (alias-format)")
    names: list[str] = []
    for index, item in enumerate(raw[:MAX_ALIASES]):
        if isinstance(item, (dict, list)):
            errors.append(shape.format(f"a {_type_word(item)} inside aliases"))
        elif not isinstance(item, str):
            errors.append(f"aliases {item!r} is a {_type_word(item)}, not text. "
                          f'Put it in quotes: "{_written_aliases(path)[index]}" (not-a-string)')
        elif not NAME_RE.match(item):
            errors.append(f"alias {item!r} is not a valid old name (allowed: [a-z0-9_-]{{1,64}}) (alias-format)")
        elif item == data.get("name"):
            errors.append(f"alias {item!r} repeats the plugin's own name; remove it (alias-redundant)")
        elif item in names:
            errors.append(f"alias {item!r} is listed twice; remove one (alias-redundant)")
        else:
            names.append(item)
    return names, errors


def alias_errors(documents: dict[Path, object]) -> dict[Path, list[str]]:
    """Errors in the ``aliases`` of the entries in *documents* (parsed YAML by file), by file. An install record finds
    its entry by a former name, so across these files such a name may belong to one entry only and to no removed one."""
    errors: dict[Path, list[str]] = {}
    aliases: dict[Path, list[str]] = {}
    owners: dict[str, list[tuple[Path, str]]] = {}
    for path, data in documents.items():
        if not isinstance(data, dict):
            continue
        if path.name == "removed.yaml":
            rows = data.get("removed")
            for row in rows if isinstance(rows, list) else ():
                if isinstance(row, dict):
                    owners.setdefault(str(row.get("name")), []).append((path, f"the removed plugin {row.get('name')!r}"))
            continue
        aliases[path], errors[path] = _parse_aliases(path, data)
        if "alias_of" in data:  # the docs build marks its repeated rows with it, and Hermes skips those
            errors[path].append("alias_of is written by the docs build; list former names in aliases instead")
        name = data.get("name")
        for known in dict.fromkeys((str(name), *aliases[path])):
            owners.setdefault(known, []).append((path, f"catalog entry {name!r}"))
    for path, names in aliases.items():
        for alias in names:
            others = [label for owner, label in owners[alias] if owner != path]
            if others:
                errors[path].append(f"alias {alias!r} already belongs to {' and '.join(others)}; choose the entry "
                                    "that really had this name (alias-taken)")
    return errors


def _read_document(path: Path) -> tuple[object, str]:
    """(parsed YAML, problem) of one file."""
    if path.suffix != ".yaml":
        return None, "catalog entry files must use the .yaml extension"
    try:
        reader = YAML(typ="safe")
        reader.version = (1, 1)
        with open(path, encoding="utf-8-sig") as fh:
            return reader.load(fh), ""
    except OSError as exc:
        return None, f"cannot read file: {exc}"
    except YAMLError as exc:
        return None, f"invalid YAML: {exc}"


def validate_file(path: Path) -> tuple[list[str], list[str]]:
    """Validate one YAML file as it is now (dispatching on filename); names shared between files are
    :func:`alias_errors`. Returns (errors, warnings)."""
    return _validate_document(path, *_read_document(path))


def _validate_document(path: Path, data: object, problem: str) -> tuple[list[str], list[str]]:
    if problem:
        return [problem], []
    if path.name == "removed.yaml":
        return validate_removed(data)
    errors, warnings = validate_entry(data)
    _check_file_name(path, data, errors)
    return errors, warnings


def collect_paths(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.yaml")))
            # Runtime and docs load only *.yaml; collect *.yml so validate_file
            # fails the gate instead of a stray entry passing CI and never loading.
            paths.extend(sorted(p.glob("*.yml")))
        else:
            paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone structural validator for plugin-catalog entry files."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="catalog entry files, removed.yaml, or a directory of them",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit a machine-readable JSON report on stdout",
    )
    opts = parser.parse_args(argv)

    files = collect_paths(opts.paths)
    if not files:
        print("ERROR: no YAML files found", file=sys.stderr)
        return 1

    report = []
    any_errors = False
    documents = {path: _read_document(path) for path in files}
    in_aliases = alias_errors({path: data for path, (data, _problem) in documents.items()})
    for path in files:
        errors, warnings = _validate_document(path, *documents[path])
        errors += in_aliases.get(path, [])
        any_errors = any_errors or bool(errors)
        report.append(
            {
                "path": str(path),
                "ok": not errors,
                "errors": errors,
                "warnings": warnings,
            }
        )

    if opts.json:
        print(json.dumps({"ok": not any_errors, "files": report}, indent=2))
    else:
        for entry in report:
            for err in entry["errors"]:
                print(f"{entry['path']}: ERROR: {err}")
            for warn in entry["warnings"]:
                print(f"{entry['path']}: warning: {warn}")
        checked = len(report)
        bad = sum(1 for e in report if not e["ok"])
        if any_errors:
            print(f"FAIL: {bad}/{checked} file(s) invalid")
        else:
            print(f"OK: {checked} file(s) valid")

    return 1 if any_errors else 0


if __name__ == "__main__":
    sys.exit(main())
