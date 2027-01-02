#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Standalone structural validator for agent-catalog entry files.

Validates ``agent-catalog/*.yaml`` catalog entries and
``agent-catalog/removed.yaml`` against the catalog contract schema, using
only the sibling agent_catalog_manifest module, stdlib + ruamel.yaml so the admission CI (and third-party repos) can run it
WITHOUT installing hermes-agent.

NOTE: this script intentionally duplicates the schema rules instead of
importing ``hermes_cli`` — the whole point is the no-install requirement for
cheap cross-repo CI use. The runtime twin of this schema lives in
``hermes_cli/agent_catalog.py``; if the contract changes there, update the
rules here in lockstep.

Usage:
    python3 scripts/validate_agent_catalog.py agent-catalog/
    python3 scripts/validate_agent_catalog.py briefing.yaml removed.yaml
    python3 scripts/validate_agent_catalog.py --json agent-catalog/

Exit codes: 0 = all files valid (warnings allowed), 1 = at least one error.
Human output is one ``<file>: ERROR: ...`` / ``<file>: warning: ...`` line
per finding; ``--json`` emits a machine-readable report on stdout instead.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

try:
    if __package__:
        from . import agent_catalog_manifest as manifest
    else:  # Standalone `python -I scripts/validate_agent_catalog.py` omits the script path.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import agent_catalog_manifest as manifest
except ModuleNotFoundError as exc:  # pragma: no cover - dependency guidance only
    if exc.name not in ("ruamel", "ruamel.yaml"):
        raise
    print(
        "ERROR: ruamel.yaml is required (pip install ruamel.yaml==0.18.17)",
        file=sys.stderr,
    )
    sys.exit(2)

load_yaml = manifest.load_yaml

# \Z, not $: $ also matches just before a trailing newline, so a block scalar's
# "abc123\n" would sneak past a $-anchored check while the workflow's fullmatch
# rejects it. The two gates must see the same strings identically.
NAME_RE = re.compile(r"^[a-z0-9_-]{1,64}\Z")
SHA_RE = re.compile(r"^[0-9a-f]{40}\Z")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,31}\Z")
CATALOG_TIERS = ("official", "verified", "community")
CATALOG_CATEGORIES = (
    "engineering",
    "product",
    "operations",
    "sales",
    "marketing",
    "design",
    "research",
    "work",
    "everyday",
    "learning",
    "coaching",
    "general",
)
ALLOWED_AGENT_TOOLSETS = frozenset(
    {
        "web",
        "browser",
        "terminal",
        "file",
        "code_execution",
        "vision",
        "video",
        "image_gen",
        "video_gen",
        "x_search",
        "tts",
        "stt",
        "skills",
        "todo",
        "kanban",
        "memory",
        "session_search",
        "connections",
        "clarify",
        "delegation",
        "cronjob",
        "computer_use",
    }
)
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}\Z")
# Each record has one identifier. Routine names, unlike plugin names, are display text.
_RECORD_IDS = {
    "connectors": "slug",
    "plugins": "name",
    "mcp_servers": "name",
    "env_requires": "name",
    "playbooks": "name",
    "routines": "id",
}
_OPTIONAL_TEXT_FIELDS = {
    "connectors": ("name",),
    "mcp_servers": ("command", "auth"),
    "playbooks": ("title",),
    "routines": ("deliver",),
}
RESERVED_NAME_PREFIX = "shared-"  # for a later feature; hermes_cli/agent_validate.py agrees
REQUIRED_KEYS = (
    "name",
    "title",
    "description",
    "maintainer",
    "tier",
    "category",
    "toolsets",
)
KNOWN_KEYS = {
    *REQUIRED_KEYS,
    *_RECORD_IDS,
    "manifest_version",
    "job",
    "not_my_job",
    "repo",
    "sha",
    "subdir",
    "bundled",
    "instructions",
    "starters",
    "docs_url",
    "image",
    "version",
    "requires_hermes",
    "tags",
    "pack",
}
_MISPLACED_KEYS = (
    "source",
    "path",
    "url",
    "install",
    "install_path",
    "distribution_owned",
    "marketplace",
    "hermes_requires",
)
_COMPARATOR_RE = re.compile(r"^(>=|<=|==|!=|>|<)\s*\d+(\.\d+)*\Z")


_RECORD_FIELDS = {
    "connectors": {"slug", "name", "description", "required"},
    "plugins": {"name", "required"},
    "env_requires": {"name", "description", "required"},
    "mcp_servers": {
        "name",
        "description",
        "required",
        "url",
        "command",
        "args",
        "env",
        "headers",
        "auth",
    },
    "playbooks": {"name", "title", "description"},
    "routines": {"id", "name", "schedule", "description", "deliver"},
}
_REPO = re.compile(
    r"https://github\.com/[A-Za-z0-9][A-Za-z0-9-]*/(?!\.{1,2}/?\Z)[A-Za-z0-9_.-]+/?"
)
# Letters and digits people read as another one, after case folding. Both sides of a comparison
# go through it, so it need not say which spelling is right.
_LOOKALIKES = str.maketrans(
    "\u0430\u0435\u0454\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u043a\u043c\u0442\u043d\u0432\u0501\u051b\u051d\u04bb\u04cf\u0491"
    "\u03b1\u03b5\u03bf\u03c1\u03c5\u03bd\u03b9\u03ba\u03c4\u03c7\u03b7\u03b3\u03f2\u03f3\u0131\u0269\u0261\u0251\u01c0"
    "i10|",
    "aeeopcyxljskmthbdqwhlr"
    "aeopuvlktxnycjllgal"
    "llol",
)
_TIER_WORDS = re.compile("(?<!un)(?:" + "|".join(("official", "verified")).replace("i", "l") + ")")
_CHECK_MARKS = "\u2713\u2714\u2611\u2705\u237b\u221a\U0001f5f8\U0001f5f9"
_BLANK_LETTERS = "\u115f\u1160\u3164\uffa0\u2800"  # printable, but drawn as nothing
_VARIABLE = re.compile(r"\$\{([^}]+)\}")
_CREDENTIAL_KEY = re.compile(
    r"authorization|cookie|token|secret|password|api[_-]?key|private[_-]?key",
    re.IGNORECASE,
)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _https_host(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"https://[^\s\\]+", value):
        return ""
    try:
        parts = urlsplit(value)
        _ = parts.port
        return "" if parts.username is not None else parts.hostname or ""
    except ValueError:
        return ""


def _pinned_image(data: dict) -> bool:
    """An image in the entry's own repository at a full commit, so it cannot change after review."""
    repo = data.get("repo")
    if not isinstance(repo, str) or not isinstance(data["image"], str):
        return False
    source = urlsplit(repo).path.strip("/").removesuffix(".git").lower()
    match = re.fullmatch(
        r"https://(?:raw\.githubusercontent\.com/([^/]+/[^/]+)|github\.com/([^/]+/[^/]+)/(?:raw|blob))"
        r"/[0-9a-f]{40}/([^\s\\?#]+)",
        data["image"],
    )
    if not match or (match[1] or match[2]).lower() != source:
        return False
    return not {".", "..", ""} & set(unquote(match[3]).split("/"))


def cosmetic_errors(data: dict) -> dict[str, str]:
    """Admission rejects invalid labels and links; docs can omit just those fields."""
    errors = {}
    if "version" in data and (
        not isinstance(data["version"], str) or not VERSION_RE.match(data["version"])
    ):
        errors["version"] = (
            "version must be 1-32 chars of [A-Za-z0-9._+-] (quote it in YAML)"
        )
    if "docs_url" in data and not _https_host(data["docs_url"]):
        errors["docs_url"] = "docs_url must be an https:// URL"
    if "image" in data:
        host = _https_host(data["image"])
        if host != "github.com" and not host.endswith(".githubusercontent.com"):
            errors["image"] = (
                "image must be an https:// URL on github.com or *.githubusercontent.com"
            )
        elif data.get("bundled") is not True and not _pinned_image(data):
            errors["image"] = (
                "image must be a file in the entry's own repository at a full commit: "
                "https://raw.githubusercontent.com/<owner>/<repo>/<40-hex sha>/<path>"
            )
    return errors


def _valid_mcp_url(value: object) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"https?://[^\s\\]+", value):
        return False
    try:
        url = urlsplit(value)
        # Accessing port also rejects malformed or out-of-range ports.
        _ = url.port
        return (
            bool(url.hostname)
            and url.username is None
            and (url.scheme == "https" or url.hostname in ("localhost", "127.0.0.1"))
        )
    except ValueError:
        return False


def _check_server(item: dict, label: str, errors: list[str]) -> None:
    if "url" in item and not _valid_mcp_url(item["url"]):
        errors.append(
            f"{label}.url must use https:// or http://localhost or http://127.0.0.1"
        )
    if "${" in str(item.get("url", "")):
        errors.append(f"{label}.url cannot contain ${{NAME}}; send it in a header")
    if item.get("url") and item.get("command"):
        errors.append(f"{label}: choose either url or command, not both")
    args = item.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        errors.append(f"{label}.args must be a list of strings")
    for key in ("headers", "env"):
        values = item.get(key, {})
        if not isinstance(values, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in values.items()
        ):
            errors.append(f"{label}.{key} must map strings to strings")
            continue
        for name, value in values.items():
            if _CREDENTIAL_KEY.search(name) and not re.fullmatch(
                r"(?:Bearer )?\$\{[A-Z][A-Z0-9_]*\}", value
            ):
                errors.append(
                    f"{label}.{key}: reference credentials with ${{ENV_NAME}}, never inline values"
                )


def _check_routine(item: dict, label: str, errors: list[str], *, legacy: bool) -> None:
    fields = ("name", "schedule", "prompt") if legacy else ("name", "schedule")
    for field in fields:
        if not _is_nonempty_str(item.get(field)):
            errors.append(f"{label}.{field} must be a non-empty string")
    if legacy:
        return
    if isinstance(item.get("schedule"), str):
        try:
            manifest.check_schedule(item["schedule"], label)
        except ValueError as exc:
            errors.append(str(exc))
    if item.get("deliver", "local") not in ("local", "inbox"):
        errors.append(f"{label}.deliver must be local or inbox")


def _check_record(
    key: str, item: dict, label: str, errors: list[str], *, legacy: bool
) -> None:
    allowed = _RECORD_FIELDS[key]
    if legacy and key == "routines":
        allowed = allowed | {"prompt"}
    if legacy and key == "plugins":
        allowed = allowed | {"description"}
    extra_fields = item.keys() - allowed
    if key == "plugins" and "ref" in extra_fields:
        extra_fields.remove("ref")
        errors.append(
            f"{label}: remove ref, an agent gets the plugin catalog's current version"
        )
    for extra in sorted(extra_fields, key=str):
        errors.append(f"{label}: unexpected field {extra!r}")
    if key == "routines":
        _check_routine(item, label, errors, legacy=legacy)
    if "required" in allowed and not isinstance(item.get("required", False), bool):
        errors.append(f"{label}.required must be true or false")
    if key == "mcp_servers":
        _check_server(item, label, errors)
    for field in ("description", *_OPTIONAL_TEXT_FIELDS.get(key, ())):
        if field in item and not isinstance(item[field], str):
            errors.append(f"{label}.{field} must be a string")


def _check_variables(data: dict, prefix: str, errors: list[str]) -> None:
    """Every ``${NAME}`` in an MCP header or variable is one that env_requires tells the user about."""
    declared = {item["name"] for item in data.get("env_requires", [])}
    values = [
        value
        for server in data.get("mcp_servers", [])
        for key in ("headers", "env")
        for value in server.get(key, {}).values()
    ]
    used = {name for value in values for name in _VARIABLE.findall(value)}
    if missing := sorted(used - declared):
        errors.append(
            f"{prefix}mcp_servers: declare every variable in env_requires: {', '.join(missing)}"
        )


def _check_contract(data: dict, errors: list[str], *, legacy: bool = False) -> None:
    prefix = "bundled agent.yaml " if legacy else ""
    for key in ("job", "not_my_job"):
        if key in data and not _is_nonempty_str(data[key]):
            errors.append(f"{prefix}{key} must be a non-empty string")
    for key, identifier in _RECORD_IDS.items():
        items = data.get(key, [])
        if not isinstance(items, list):
            errors.append(f"{prefix}{key} must be a list of mappings")
            continue
        seen = set()
        pattern = ENV_NAME_RE if key == "env_requires" else manifest.SLUG
        for index, item in enumerate(items):
            label = f"{prefix}{key}[{index}]"
            if not isinstance(item, dict):
                errors.append(f"{label} must be a mapping")
                continue
            value = item.get(identifier)
            if not isinstance(value, str) or not pattern.fullmatch(value):
                errors.append(f"{label}.{identifier} must match {pattern.pattern}")
            elif value in seen:
                errors.append(f"{label}: duplicate {identifier} {value!r}")
            else:
                seen.add(value)
            _check_record(key, item, label, errors, legacy=legacy)
    if not errors:
        _check_variables(data, prefix, errors)


def _check_metadata(data: dict, errors: list[str]) -> None:
    errors.extend(cosmetic_errors(data).values())
    _check_contract(data, errors)
    for key in ("instructions", "pack"):
        if key in data and not isinstance(data[key], str):
            errors.append(f"{key} must be a string")
    tags = data.get("tags", [])
    if not isinstance(tags, list) or not all(_is_nonempty_str(tag) for tag in tags):
        errors.append("tags must be a list of strings")
    starters = data.get("starters", [])
    for index, starter in enumerate(starters if isinstance(starters, list) else ()):
        if isinstance(starter, dict):
            errors.extend(
                f"starters[{index}]: unexpected field {extra!r}"
                for extra in sorted(starter.keys() - {"label", "prompt"}, key=str)
            )
    if not isinstance(starters, list) or not all(
        isinstance(s, dict)
        and set(s) == {"label", "prompt"}
        and _is_nonempty_str(s["label"])
        and _is_nonempty_str(s["prompt"])
        for s in starters
    ):
        errors.append(
            "starters must be a list of mappings with non-empty label and prompt strings"
        )
    if "requires_hermes" in data:
        _check_requires_hermes(data["requires_hermes"], errors)


def _check_requires_hermes(spec: object, errors: list[str]) -> None:
    if not isinstance(spec, str):
        errors.append(f"requires_hermes must be a string, got {type(spec).__name__}")
        return
    if spec.strip() == "":
        return  # empty = no constraint
    for clause in spec.split(","):
        if not _COMPARATOR_RE.match(clause.strip()):
            errors.append(
                "requires_hermes clause is not a valid "
                "comparator spec (expected e.g. '>=0.19')"
            )


def _check_source(data: dict, errors: list[str]) -> None:
    bundled = data.get("bundled", False)
    if not isinstance(bundled, bool):
        errors.append("bundled must be true or false")
    if bundled is True:
        if data.keys() & {"repo", "sha", "subdir"}:
            errors.append("bundled entries cannot specify repo, sha or subdir")
        if data.get("tier") not in ("official", "community"):
            errors.append("bundled: true is only allowed on official and community entries")
    else:
        for key in ("repo", "sha"):
            if key not in data:
                errors.append(f"missing required key: {key}")
    if "repo" in data and (
        not isinstance(data["repo"], str) or not _REPO.fullmatch(data["repo"])
    ):
        errors.append(
            "repo must be https://github.com/owner/repository without credentials, query or revision"
        )
    if "sha" in data and (
        not isinstance(data["sha"], str) or not SHA_RE.match(data["sha"])
    ):
        errors.append("sha must be exactly 40 lowercase hex characters")
    subdir = data.get("subdir", "")
    if not manifest.valid_subdir(subdir):
        errors.append("subdir must be a relative path without '.' or '..' segments")


def _check_toolsets(
    value: object, allowed: frozenset[str], errors: list[str], prefix: str = ""
) -> None:
    if not isinstance(value, list) or not value:
        errors.append(f"{prefix}toolsets must be a non-empty list")
        return
    bad = [item for item in value if not isinstance(item, str) or item not in allowed]
    if bad:
        errors.append(f"{prefix}toolsets must be chosen from {sorted(allowed)}")


def _bundle_preview(directory: Path, data: dict, errors: list[str]) -> dict:
    bundle = directory / "bundled" / data["name"]
    # Check every component before reading a manifest, skill or avatar.
    if bundle.parent.is_symlink() or bundle.is_symlink():
        raise ValueError(f"symlink in bundled path: {bundle}")
    for child in bundle.rglob("*"):
        if child.is_symlink():
            raise ValueError(f"symlink in bundle: {child}")
    soul = bundle / "SOUL.md"
    if not soul.is_file() or not soul.read_text(encoding="utf-8-sig").strip():
        errors.append(f"missing or empty bundled SOUL.md: {soul}")
    if (bundle / "distribution.yaml").exists():
        return manifest.distribution_preview(bundle, data)
    legacy = bundle / "agent.yaml"
    if not legacy.is_file():
        raise ValueError(
            f"missing bundled distribution.yaml or legacy agent.yaml: {bundle}"
        )
    agent = load_yaml(legacy)
    if not isinstance(agent, dict) or agent.get("name") != data["name"]:
        raise ValueError("bundled agent.yaml name must match the catalog entry")
    _check_contract(agent, errors, legacy=True)
    _check_toolsets(data.get("toolsets"), ALLOWED_AGENT_TOOLSETS, errors)
    if not errors:
        _check_toolsets(
            agent.get("toolsets"),
            frozenset(data["toolsets"]),
            errors,
            "bundled agent.yaml ",
        )
    return data  # Preserve raw legacy listings; only the docs page fills omissions.


def _check_listing(data: dict, path: Path | None, errors: list[str]) -> None:
    for key in REQUIRED_KEYS:
        if key not in data and not (key == "toolsets" and data.get("bundled") is True):
            errors.append(f"missing required key: {key}")
    name = data.get("name")
    if "name" in data and (not isinstance(name, str) or not NAME_RE.match(name)):
        errors.append("name must match [a-z0-9_-]{1,64}")
    elif isinstance(name, str) and name.startswith(RESERVED_NAME_PREFIX):
        errors.append(f"name must not start with {RESERVED_NAME_PREFIX!r}; it is reserved")
    if path is not None and name != path.stem:
        errors.append(f"name must match filename stem {path.stem!r}")
    for key in ("title", "description", "maintainer"):
        if key in data and not _is_nonempty_str(data[key]):
            errors.append(f"{key} must be a non-empty string")
    _check_identity(data, errors)
    for key, choices in (("tier", CATALOG_TIERS), ("category", CATALOG_CATEGORIES)):
        if key in data and data[key] not in choices:
            errors.append(f"{key} must be one of {list(choices)}")
    for key in _MISPLACED_KEYS:
        if key in data:
            errors.append(
                f"unexpected listing field {key}; use the reviewed catalog schema"
            )
    # Installed clients ignore a key they do not know, so a typo has to fail here.
    errors.extend(
        f"unknown top-level key {key!r}"
        for key in sorted(set(data) - KNOWN_KEYS - set(_MISPLACED_KEYS), key=str)
    )
    _check_source(data, errors)


def _plain(text: str) -> str:
    """How *text* reads at a glance: no case, spacing, punctuation, accents or look-alike letters."""
    folded = unicodedata.normalize("NFKD", text).casefold().translate(_LOOKALIKES)
    return "".join(char for char in folded if char.isalnum())


def _check_identity(data: dict, errors: list[str]) -> None:
    """Only the tier badge says who stands behind an agent. Its own text must not say it too."""
    for key in ("title", "maintainer"):
        text = data.get(key)
        if not isinstance(text, str):
            continue
        if not text.isprintable() or any(char in text for char in _BLANK_LETTERS):
            errors.append(f"{key} contains invisible or control characters")
        if data.get("tier") == "official":
            continue
        plain = _plain(text)
        if _TIER_WORDS.search(plain) or any(mark in text for mark in _CHECK_MARKS):
            errors.append(
                f"{key} must not use Official, Verified or a check mark; the tier badge shows that"
            )
        if _plain("Nous Research") in plain or (key, plain) == ("maintainer", "nous"):
            errors.append(f"{key} must not name Nous Research; only official agents are its own")


@cache
def _listed_title(path: Path, _modified: int) -> tuple[str, bool]:
    try:
        data = load_yaml(path)
    except (OSError, ValueError):
        return "", False  # reported when that file is checked
    if not isinstance(data, dict) or not isinstance(data.get("title"), str):
        return "", False
    return _plain(data["title"]), data.get("tier") == "official"


def _check_title_is_free(path: Path, data: dict) -> None:
    mine = _plain(data["title"])
    for other in sorted(path.parent.glob("*.yaml")):
        if other.name in (path.name, "removed.yaml"):
            continue
        title, official = _listed_title(other, other.stat().st_mtime_ns)
        # Name the newcomer, not the official agent whose title it took.
        if mine and title == mine and (official or data["tier"] != "official"):
            raise ValueError(
                f"title reads the same as {other.name}; choose one people can tell apart"
            )


@cache
def _revoked_skill_repos(path: Path, _modified: int, _size: int) -> dict[str, str]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    rows = doc.get("revoked") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        return {}
    repos: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        repo = str(row.get("repo") or "").strip().lower().removesuffix(".git")
        if repo and "/" in repo:
            repos[f"github.com/{repo}"] = str(row.get("reason") or "").strip()
    return repos


def _check_catalog_refs(directory: Path, data: dict) -> None:
    repo = data.get("repo", "")
    manifest.check_removed(
        data["name"], repo, load_removed(directory), "agent-catalog"
    )
    if isinstance(repo, str) and repo:
        revoked_skills = directory.parent / "hermes_cli" / "data" / "revoked-skills.json"
        if not revoked_skills.is_symlink() and revoked_skills.is_file():
            st = revoked_skills.stat()
            reason = _revoked_skill_repos(revoked_skills, st.st_mtime_ns, st.st_size).get(
                manifest._repo_key(repo)
            )
            if reason is not None:
                why = f": {reason}" if reason else ""
                raise ValueError(f"{data['name']} repo is on the revoked skills list{why}")
    deps = data.get("plugins", [])
    if not deps:
        return
    plugins = directory.parent / "plugin-catalog"
    if plugins.is_symlink() or not plugins.is_dir():
        raise ValueError("plugins require a local sibling plugin-catalog directory")
    removed = load_removed(plugins)
    for dep in deps:
        manifest.check_plugin(plugins, dep, removed)


def resolve_entry(
    data: object, path: Path | None = None
) -> tuple[dict, list[str], list[str]]:
    """Validate and project a listing once for both outputs. Never resolve a remote source."""
    if not isinstance(data, dict):
        return {}, ["top-level document must be a YAML mapping"], []
    errors: list[str] = []
    warnings: list[str] = []
    try:
        manifest.check_manifest_version(data, "")
    except ValueError as exc:
        return {}, [str(exc)], warnings
    _check_listing(data, path, errors)
    if errors:
        return {}, errors, warnings
    try:
        if path is not None and data.get("bundled"):
            data = _bundle_preview(path.parent, data, errors)
        if not errors and (path is not None or "toolsets" in data):
            _check_toolsets(data.get("toolsets"), ALLOWED_AGENT_TOOLSETS, errors)
        _check_metadata(data, errors)
        if not errors and path is not None:
            _check_title_is_free(path, data)
            _check_catalog_refs(path.parent, data)
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
    if errors:
        return {}, errors, warnings
    preview = {k: v for k, v in data.items() if k in KNOWN_KEYS}
    if preview.get("manifest_version") == 1:
        del preview["manifest_version"]
    if "plugins" in preview:
        preview["plugins"] = [{"required": True, **dep} for dep in preview["plugins"]]
    return preview, errors, warnings


def validate_entry(
    data: object, path: Path | None = None
) -> tuple[list[str], list[str]]:
    """Validate one mapping; supply its path for bundle, pin and removal checks."""
    _, errors, warnings = resolve_entry(data, path)
    return errors, warnings


def validate_removed(data: object) -> tuple[list[str], list[str]]:
    """Validate the removed.yaml document. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ["top-level document must be a YAML mapping"], warnings

    removed = data.get("removed")
    if removed is None:
        errors.append("missing required key: removed")
        return errors, warnings
    if not isinstance(removed, list):
        errors.append("removed must be a list")
        return errors, warnings

    seen = set()
    for i, item in enumerate(removed):
        if not isinstance(item, dict):
            errors.append(f"removed[{i}] must be a mapping")
            continue
        name = item.get("name")
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            errors.append(f"removed[{i}].name must be a catalog slug")
        elif name in seen:
            errors.append(f"removed[{i}]: duplicate name {name!r}")
        else:
            seen.add(name)
        for key in ("repo", "reason", "date"):
            if key in item and not isinstance(item[key], str):
                errors.append(f"removed[{i}].{key} must be a string")

    return errors, warnings


def load_removed(directory: Path) -> list[dict]:
    path = directory / "removed.yaml"
    if not path.exists() and not path.is_symlink():
        return []
    data = load_yaml(path)
    errors, _ = validate_removed(data)
    if errors or not isinstance(data, dict):
        raise ValueError(f"{path}: {'; '.join(errors)}")
    return [
        {k: v for k, v in row.items() if k in {"name", "repo", "reason", "date"}}
        for row in data["removed"]
    ]


def validate_file(path: Path) -> tuple[list[str], list[str]]:
    """Validate one YAML file (dispatching on filename). Returns (errors, warnings)."""
    if path.suffix != ".yaml":
        return ["catalog entry files must use the .yaml extension"], []
    try:
        data = load_yaml(path)
    except OSError as exc:
        return [f"cannot read file: {exc}"], []
    except ValueError as exc:
        return [str(exc)], []

    if path.name == "removed.yaml":
        return validate_removed(data)
    return validate_entry(data, path)


def collect_paths(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            # Runtime and docs load only *.yaml; collect *.yml and other letter cases (Windows
            # loads x.YAML) so validate_file fails the gate instead of passing over the file.
            # Matched by name: a file called just ``.yaml`` has no suffix, and the runtime loads it.
            paths.extend(
                sorted(
                    f for f in p.iterdir() if f.name.lower().endswith((".yaml", ".yml"))
                )
            )
        else:
            paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone structural validator for agent-catalog entry files."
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

    report: list[dict] = []
    any_errors = False
    for path in files:
        errors, warnings = validate_file(path)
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
