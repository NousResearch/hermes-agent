"""Offline distribution -> reviewed agent preview, for admission and docs builds.

No runtime, scheduler, network or plugin imports. Only read local data files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from ruamel.yaml import YAML, YAMLError


SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Twin of hermes_cli/distribution_manifest.py. Absent means 1.
SUPPORTED_MANIFEST_VERSION = 1
BUNDLED_KEYS = {
    "name",
    "title",
    "version",
    "description",
    "maintainer",
    "tier",
    "category",
    "bundled",
    "tags",
}
_SETUP = ("connectors", "plugins", "env_requires", "mcp_servers")
_DISTRIBUTION = {
    "manifest_version",
    "name",
    "version",
    "description",
    "author",
    "license",
    "hermes_requires",
    "marketplace",
    *_SETUP,
}
_MARKET = {
    "title",
    "category",
    "tags",
    "toolsets",
    "job",
    "not_my_job",
    "instructions",
    "starters",
    "playbooks",
    "routines",
}


# Every value and character, counted again each time a YAML alias repeats it.
_MAX_SIZE = 1_000_000


def _check_size(data: object, label: str) -> None:
    """Twin of profile_distribution._check_size: nested aliases must not stall a check or a build."""
    left, pending = _MAX_SIZE, [data]
    while pending:
        item = pending.pop()
        left -= 1 + (len(item) if isinstance(item, str) else 0)
        if left < 0:
            raise ValueError(f"{label} is too large")
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, (list, tuple, set)):
            pending.extend(item)


def _yaml(text: str, label: str) -> object:
    reader = YAML(typ="safe")
    reader.version = (1, 1)
    try:
        data = reader.load(text)
    except (YAMLError, ValueError, RecursionError) as exc:
        # Don't copy YAML snippets or credential values into build logs.
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark else ""
        raise ValueError(f"invalid YAML in {label}{location}") from exc
    _check_size(data, label)
    return data


def load_yaml(path: Path) -> object:
    if path.is_symlink():
        raise ValueError(f"symlink not allowed: {path}")
    return _yaml(path.read_text(encoding="utf-8-sig"), str(path))


def _only(row: dict, allowed: set[str], label: str) -> None:
    unexpected = row.keys() - allowed
    if unexpected:
        raise ValueError(
            f"{label}: unexpected field(s): {', '.join(sorted(map(str, unexpected)))}"
        )


def check_manifest_version(data: dict, label: str) -> int:
    """Admission takes only a format this checkout reads."""
    version = data.get("manifest_version", 1)
    if type(version) is not int or version < 1:
        raise ValueError(f"{label}manifest_version must be a positive integer")
    if version > SUPPORTED_MANIFEST_VERSION:
        raise ValueError(
            f"{label}manifest_version {version} is not supported "
            f"(this checkout reads up to {SUPPORTED_MANIFEST_VERSION})"
        )
    return version


def _text(row: dict, field: str, label: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{field} must be a non-empty string")
    return value


def _index(rows: object, key: str, label: str) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be a list")
    result = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{label}[{i}] must be a mapping")
        name = _text(row, key, f"{label}[{i}]")
        if not SLUG.fullmatch(name):
            raise ValueError(f"{label}[{i}].{key} must be a lowercase slug")
        if name in result:
            raise ValueError(f"{label}: duplicate {key} {name!r}")
        result[name] = row
    return result


def _same_ids(preview: dict, package: dict, label: str) -> None:
    diff = preview.keys() ^ package.keys()
    if diff:
        raise ValueError(
            f"{label} must match exactly; unmatched ids: {', '.join(sorted(diff))}"
        )


def skill_metadata(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    match = re.match(r"\A---[ \t]*\n(.*?)^---[ \t]*$", text, re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError(f"{path}: missing skill frontmatter")
    fields = _yaml(match[1], str(path))
    if not isinstance(fields, dict):
        raise ValueError(f"{path}: frontmatter must be a mapping")
    return fields


def _playbooks(bundle: Path, market: dict) -> list[dict]:
    skills = {}
    for path in sorted((bundle / "skills").rglob("SKILL.md")):
        fields = skill_metadata(path)
        name = _text(fields, "name", str(path))
        if name != path.parent.name or not SLUG.fullmatch(name):
            raise ValueError(f"{path}: skill name must match its directory slug")
        if name in skills:
            raise ValueError(f"{path}: duplicate skill name {name!r}")
        skills[name] = {
            "name": name,
            "description": _text(fields, "description", str(path)),
        }
    if "playbooks" not in market:
        return list(skills.values())
    cards = _index(market["playbooks"], "name", "marketplace.playbooks")
    _same_ids(cards, skills, "marketplace.playbooks and skills/*/SKILL.md")
    # A short storefront description may differ from a skill's model-facing trigger.
    return [{**skills[name], **card} for name, card in cards.items()]


def _schedule(job: dict, label: str) -> str:
    schedule = job.get("schedule")
    if isinstance(schedule, dict):
        kind = schedule.get("kind")
        if kind == "cron":
            _only(schedule, {"kind", "expr", "display"}, f"{label}.schedule")
            value = _text(schedule, "expr", f"{label}.schedule")
            if len(value.split()) != 5:
                raise ValueError(f"{label}.schedule.expr must have five cron fields")
        elif (
            kind == "interval"
            and type(schedule.get("minutes")) is int
            and schedule["minutes"] > 0
        ):
            _only(schedule, {"kind", "minutes", "display"}, f"{label}.schedule")
            value = f"every {schedule['minutes']}m"
        else:
            raise ValueError(
                f"{label}.schedule must describe a recurring cron or interval"
            )
        if schedule.get("display", value) != value:
            raise ValueError(f"{label}.schedule.display does not match the schedule")
    else:
        value = _text(job, "schedule", label)
    if job.get("schedule_display", value) != value:
        raise ValueError(f"{label}.schedule_display does not match the schedule")
    return value  # Field validation is shared with community previews.


def check_schedule(value: str, label: str) -> None:
    """Check the portable recurring form; scheduling itself belongs to cron."""
    if re.fullmatch(r"(?:every )?[1-9][0-9]*[mhd]", value):
        return
    fields = value.split()
    limits = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
    if len(fields) != len(limits):
        raise ValueError(
            f"{label}.schedule: use five cron fields or an interval like 'every 30m'"
        )
    for field, (low, high) in zip(fields, limits):
        for term in field.split(","):
            match = re.fullmatch(
                r"(?:\*|([0-9]{1,2})(?:-([0-9]{1,2}))?)(?:/[1-9][0-9]*)?", term
            )
            if not match or any(not low <= int(n) <= high for n in match.groups() if n):
                raise ValueError(
                    f"{label}.schedule: invalid cron field; expected {low}..{high} or '*'"
                )


def _read_jobs(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        store = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid jobs.json") from exc
    if not isinstance(store, dict) or set(store) != {"jobs"}:
        raise ValueError(f"{path}: expected a mapping containing only a jobs list")
    return _index(store["jobs"], "id", "cron/jobs.json jobs")


def _routines(bundle: Path, market: dict, playbooks: list[dict]) -> list[dict]:
    cards = _index(market.get("routines", []), "id", "marketplace.routines")
    jobs = _read_jobs(bundle / "cron/jobs.json")
    _same_ids(cards, jobs, "marketplace.routines and cron/jobs.json")
    names = {card["name"] for card in playbooks}
    result = []
    for key, card in cards.items():
        _only(card, {"id", "description"}, f"marketplace.routines[{key}]")
        _text(card, "description", f"marketplace.routines[{key}]")
        job = jobs[key]
        label = f"cron/jobs.json job {key}"
        # Only portable, authored fields. Never publish prompts or scheduler state.
        _only(
            job,
            {
                "id",
                "name",
                "schedule",
                "schedule_display",
                "prompt",
                "skills",
                "deliver",
            },
            label,
        )
        _text(job, "prompt", label)
        skills = job.get("skills", [])
        if not isinstance(skills, list) or any(
            not isinstance(s, str) or s not in names for s in skills
        ):
            raise ValueError(f"{label}.skills must list bundled skill names")
        deliver = job.get("deliver", "local")
        if deliver not in ("local", "inbox"):
            raise ValueError(f"{label}.deliver must be local or inbox")
        result.append(
            {
                **card,
                "name": _text(job, "name", label),
                "schedule": _schedule(job, label),
                "deliver": deliver,
            }
        )
    return result


def distribution_preview(bundle: Path, listing: dict) -> dict:
    """Expand a thin, official listing, after the caller checks the tree for links."""
    _only(
        listing,
        BUNDLED_KEYS | {"manifest_version"},
        "bundled listing (move behavior to distribution.yaml)",
    )
    if (bundle / "agent.yaml").exists():
        raise ValueError("remove agent.yaml when using distribution.yaml")
    if (bundle / "plugins").exists():
        raise ValueError("declare plugins in distribution.yaml, do not vendor plugins/")
    manifest = load_yaml(bundle / "distribution.yaml")
    version = 1
    if isinstance(manifest, dict):
        version = check_manifest_version(manifest, "distribution.yaml ")
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("marketplace"), dict
    ):
        raise ValueError("distribution.yaml must contain a marketplace mapping")
    _only(manifest, _DISTRIBUTION, "distribution.yaml")
    for field in ("author", "license"):
        if field in manifest:
            _text(manifest, field, "distribution.yaml")
    market = manifest["marketplace"]
    _only(market, _MARKET, "marketplace")
    for field in ("name", "version", "description"):
        if _text(manifest, field, "distribution.yaml") != listing.get(field):
            raise ValueError(f"distribution.yaml {field} must match the listing")
    for field in ("title", "category", "tags"):
        if market.get(field, []) != listing.get(field, []):
            raise ValueError(f"marketplace.{field} must match the listing")
    playbooks = _playbooks(bundle, market)
    return {
        **listing,
        **({"manifest_version": version} if version != 1 else {}),
        **market,
        **{key: manifest.get(key, []) for key in _SETUP},
        "requires_hermes": manifest.get("hermes_requires", ""),
        "playbooks": playbooks,
        "routines": _routines(bundle, market, playbooks),
    }


def _repo_key(repo: str) -> str:
    # Same identity rules as the catalog loader, including old SCP-style removals.
    scp = re.fullmatch(r"(?:[^@/\s]+@)?([^:/\s]+):(?!//)(.+)", repo.strip())
    if scp:
        host, path = scp.groups()
    else:
        parts = urlsplit(repo.strip())
        host, path = parts.hostname or "", parts.path
    path = path.strip("/").lower().removesuffix(".git").rstrip("/")
    return host.lower().removeprefix("www.") + "/" + path


def check_removed(name: str, repo: str, removed: list[dict], label: str) -> None:
    for row in removed:
        if row.get("name") == name or (
            repo and row.get("repo") and _repo_key(row["repo"]) == _repo_key(repo)
        ):
            raise ValueError(
                f"{name} was removed by {label}/removed.yaml (name or repository)"
            )


def valid_subdir(value: object) -> bool:
    if value == "":
        return True
    return (
        isinstance(value, str)
        and bool(re.fullmatch(r"[A-Za-z0-9._/-]+", value))
        and not any(segment in ("", ".", "..") for segment in value.split("/"))
    )


def check_plugin(directory: Path, item: dict, removed: list[dict]) -> None:
    name = item["name"]
    path = directory / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(
            f"plugins: unknown {name!r}; add a reviewed plugin-catalog/{name}.yaml first"
        )
    entry = load_yaml(path)
    if not isinstance(entry, dict) or entry.get("name") != name:
        raise ValueError(f"plugin-catalog/{name}.yaml must declare the same name")
    repo = _text(entry, "repo", f"plugin-catalog/{name}.yaml")
    try:
        parts = urlsplit(repo)
        _ = parts.port
        if (
            not re.fullmatch(r"https://[^\s\\?#]+", repo)
            or not parts.hostname
            or parts.username is not None
            or not parts.path.strip("/")
        ):
            raise ValueError("invalid repository")
    except ValueError:
        raise ValueError(
            f"plugin-catalog/{name}.yaml needs a credential-free HTTPS repo"
        ) from None
    if entry.get("subdir") is not None and not valid_subdir(entry["subdir"]):
        raise ValueError(f"plugin-catalog/{name}.yaml has an invalid subdir")
    # The agent follows the plugin's current commit, so only the listing has to stay active.
    check_removed(name, repo, removed, "plugin-catalog")
