"""Marketplace content ownership, never a snapshot of a profile.

Only the reviewed distribution supplies receipt keys and hashes. In particular,
never seed an update from a scan of a live skills directory or live job store.
``None`` records an item the package must not reclaim on the next update. What the
package put here is recorded apart from that, because a recall still covers it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from packaging.version import Version

import hermes_yaml
from cron import jobs
from cron.job_definition import JOB_DEFINITION_FIELDS, merge_job_definition
from hermes_cli import profile_distribution as dist
from hermes_cli.profiles import profile_path_is_private
from hermes_constants import PROFILE_ID_RE, named_profile_is_live
from pm.filesystem import is_junction, lock_path
from utils import atomic_write_bytes

RECEIPT = ".market-ownership.json"
ORIGIN = ".market-origin.json"  # in an ordinary clone, instead of the receipt
STORE = "cron/jobs.json"
# Both belong to marketplace.lifecycle: its writer lock, and the marker of an unfinished update.
_WRITER_LOCK = ".market-update.lock"
_PENDING = ".market-update.json"
_SAVED_CATALOG = "cache/agent-catalog.json"
_HASH = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
Job = dict[str, Any]
Prints = dict[str, str | None]
logger = logging.getLogger(__name__)

# Coupled knobs must move together: a personalized time must not silently
# change zones, or an edited prompt lose the skills it relies on.
GROUPS = {
    "name": {"name"},
    "schedule": {
        "schedule",
        "schedule_display",
        "timezone",
        "grace_minutes",
        "jitter_seconds",
        "catch_up",
        "repeat",
    },
    "delivery": {
        "deliver",
        "failure_deliver",
        "origin",
        "attach_to_session",
        "wrap_response",
    },
}
GROUPS["prompt"] = set(JOB_DEFINITION_FIELDS).difference(*GROUPS.values())


class LifecycleError(ValueError):
    """No safe automatic update is possible with the supplied inputs."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def job_prints(job: Job) -> Prints:
    # update_job/resume_job mirror skills into the legacy singular field even
    # on a schedule-only edit. Use the same canonical form for comparison.
    authored = jobs._apply_skill_fields(job)
    authored["repeat"] = {"times": (job.get("repeat") or {}).get("times")}
    return {
        group: digest(encoded({k: authored[k] for k in keys if k in authored}))
        for group, keys in GROUPS.items()
    }


def checked_path(home: Path, relative: str) -> Path:
    """Never follow a shared folder/symlink or replace a non-directory parent."""
    path = home
    for part in relative.split("/"):
        if not part or part in (".", "..") or "\\" in part or ":" in part:
            raise LifecycleError("Invalid package path")
        if path.exists() and not path.is_dir():
            raise LifecycleError("A file occupies a required directory")
        path = path / part
        if path.is_symlink() or is_junction(path):
            raise LifecycleError("Refusing linked Marketplace content")
    return path


def read_bytes(home: Path, relative: str) -> bytes | None:
    path = checked_path(home, relative)
    if not path.exists():
        return None
    if not path.is_file():
        raise LifecycleError("Expected a regular file")
    return path.read_bytes()


def profile_meta(home: Path) -> dict[str, Any]:
    """The installed copy's ``profile.yaml``, which names its catalog agent and where it came from."""
    if (
        not home.is_absolute()
        or home.is_symlink()
        or is_junction(home)
        or not named_profile_is_live(home)
    ):
        raise LifecycleError("Expected an existing scoped profile home")
    try:
        meta = hermes_yaml.safe_load(
            (read_bytes(home, "profile.yaml") or b"").decode("utf-8-sig")
        )
    except dist.YAML_READ_ERRORS:
        raise LifecycleError("Unreadable profile identity") from None
    name = meta.get("catalog_id") if isinstance(meta, dict) else None
    if not isinstance(name, str) or not PROFILE_ID_RE.fullmatch(name):
        raise LifecycleError("Not an installed Marketplace agent")
    return meta


def identity(home: Path) -> tuple[str, str]:
    meta = profile_meta(home)
    return meta["catalog_id"], str(meta.get("catalog_version") or "")


def _asset(path: str) -> bool:
    if path in ("SOUL.md", "LICENSE", "assets/avatar.webp", dist.MANIFEST_FILENAME):
        return True
    parts = tuple(path.split("/"))
    if len(parts) < 3 or parts[0] != "skills":
        return False
    return not any(
        not part
        or part.startswith(".")
        or ":" in part
        or "\\" in part
        or profile_path_is_private(parts[i:])
        for i, part in enumerate(parts)
    )


def _prints(value: Any) -> bool:
    return isinstance(value, dict) and all(
        v is None or isinstance(v, str) and _HASH.fullmatch(v) for v in value.values()
    )


def skill_dirs(files: Prints) -> tuple[str, ...]:
    """The skill folders among *files* that the package still owns."""
    return tuple(
        sorted(
            key.removesuffix("/SKILL.md")
            for key, stamp in files.items()
            if stamp is not None
            and key.startswith("skills/")
            and key.endswith("/SKILL.md")
        )
    )


@dataclass(frozen=True)
class Baseline:
    catalog_id: str
    version: str
    files: Prints
    routines: dict[str, Prints | None]
    plugins: tuple[str, ...]
    # Every skill folder the package put here, also once edited or retired, until it is deleted.
    shipped_skills: tuple[str, ...]
    # Every routine the package put here, retired ones too. Not the user's own job with the same ID.
    shipped_routines: tuple[str, ...]
    schema: int = 1

    def serialize(self) -> bytes:
        return encoded(asdict(self)) + b"\n"

    @classmethod
    def parse(cls, data: bytes, catalog_id: str) -> Baseline:
        # Invalid is not equivalent to absent: do not silently adopt or reset it.
        try:
            raw = json.loads(data)
            if raw["schema"] != 1 or raw["catalog_id"] != catalog_id:
                raise ValueError
            Version(raw["version"])
            if not _prints(raw["files"]) or not all(map(_asset, raw["files"])):
                raise ValueError
            for key, groups in raw["routines"].items():
                if not _NAME.fullmatch(key):
                    raise ValueError
                if groups is not None and (
                    not _prints(groups) or groups.keys() != GROUPS.keys()
                ):
                    raise ValueError
            if not isinstance(raw["plugins"], list) or not all(
                map(_NAME.fullmatch, raw["plugins"])
            ):
                raise ValueError
            raw["plugins"] = tuple(raw["plugins"])
            # Older receipts name only what the package may still overwrite.
            shipped = raw.setdefault("shipped_skills", skill_dirs(raw["files"]))
            if not all(_asset(f"{folder}/SKILL.md") for folder in shipped):
                raise ValueError
            raw["shipped_skills"] = tuple(shipped)
            ours = raw.setdefault("shipped_routines", sorted(raw["routines"]))
            if not isinstance(ours, list) or not all(map(_NAME.fullmatch, ours)):
                raise ValueError
            raw["shipped_routines"] = tuple(ours)
            return cls(**raw)
        except (KeyError, AttributeError, TypeError, ValueError):
            raise LifecycleError(
                "Invalid or mismatched Marketplace ownership receipt"
            ) from None


def read_baseline(home: Path) -> Baseline | None:
    """Read the committed Market content version; None denotes a legacy receipt."""
    catalog_id, _ = identity(home)
    data = read_bytes(home, RECEIPT)
    return Baseline.parse(data, catalog_id) if data is not None else None


@dataclass(frozen=True)
class Origin:
    """The Marketplace agent that skills in a home came from: all that a recall needs."""

    catalog_id: str
    catalog_repo: str
    skills: tuple[str, ...]


def _read_origin(home: Path) -> Origin | None:
    data = read_bytes(home, ORIGIN)
    if data is None:
        return None
    try:
        raw = json.loads(data)
        origin = Origin(raw["catalog_id"], raw["catalog_repo"], tuple(raw["skills"]))
        if (
            not PROFILE_ID_RE.fullmatch(origin.catalog_id)
            or not isinstance(origin.catalog_repo, str)
            or not all(_asset(f"{folder}/SKILL.md") for folder in origin.skills)
        ):
            raise ValueError
        return origin
    except (KeyError, TypeError, ValueError):
        raise LifecycleError("Invalid Marketplace skill origin") from None


def skill_origin(home: Path) -> Origin | None:
    """The agent installed in *home*, or the one a clone's skills came from, with the skills a recall of
    it blocks here."""
    if read_bytes(home, RECEIPT) is None:
        return _read_origin(home)
    meta = profile_meta(home)
    repo = meta.get("catalog_repo")
    return Origin(
        meta["catalog_id"],
        repo.strip() if isinstance(repo, str) else "",
        covered_skills(home),
    )


def carry_origin(source: Path, clone: Path) -> None:
    """Keep the Marketplace skills copied from *source* to *clone* covered by a recall.

    The clone gets no receipt and no catalog ID, so it is not an installed agent: no setup, no updates,
    and its routines are the user's."""
    try:
        origin = skill_origin(source)
        if origin is None:
            return
        copied = tuple(k for k in origin.skills if (clone / k / "SKILL.md").is_file())
        if not copied:
            return
        atomic_write_bytes(
            clone / ORIGIN, encoded(asdict(replace(origin, skills=copied))) + b"\n"
        )
        # The source may be the only home that has saved the recall.
        saved = read_bytes(source, _SAVED_CATALOG)
        if saved is not None:
            (clone / _SAVED_CATALOG).parent.mkdir(exist_ok=True)
            atomic_write_bytes(clone / _SAVED_CATALOG, saved)
    except LifecycleError as exc:
        # A recall cannot read a damaged record in the source either.
        logger.warning("Could not record where the cloned skills came from: %s", exc)


@contextmanager
def writer_lock(home: Path) -> Iterator[None]:
    """Keep Marketplace updates and rollbacks out of *home* while the user removes shipped content.

    An update takes this lock and then waits five seconds for each skill's lock, which the caller
    already holds: give up sooner, so that one of the two always goes through."""
    fd = lock_path(checked_path(home, _WRITER_LOCK), timeout=2)
    if fd is None:
        raise LifecycleError("This agent is being updated. Retry in a moment.")
    try:
        yield
    finally:
        os.close(fd)


def release_skill(home: Path, skill_dir: Path) -> None:
    """Record that the user deleted *skill_dir*. The caller holds :func:`writer_lock`.

    A null entry still keeps updates from restoring the skill or writing into one made in its place."""
    folder = skill_dir.resolve().relative_to(home.resolve()).as_posix()
    # A retry recognizes an unfinished update by this receipt, so leave the deletion in its marker.
    marker = read_bytes(home, _PENDING)
    if marker is not None:
        pending = json.loads(marker)
        pending["released"] = sorted({*released_skills(marker), folder})
        atomic_write_bytes(home / _PENDING, encoded(pending), fsync_dir=True)
        return
    if read_bytes(home, RECEIPT) is None:
        origin = _read_origin(home)
        left = unreleased(origin.skills, {folder}) if origin is not None else ()
        if origin is not None and left != origin.skills:
            kept = encoded(asdict(replace(origin, skills=left))) + b"\n"
            atomic_write_bytes(home / ORIGIN, kept, fsync_dir=True)
        return
    baseline = read_baseline(home)
    if baseline is None:
        return
    prefix = f"{folder}/"
    updated = replace(
        baseline,
        files={
            k: None if k.startswith(prefix) else v for k, v in baseline.files.items()
        },
        shipped_skills=unreleased(baseline.shipped_skills, {folder}),
    )
    if updated != baseline:
        atomic_write_bytes(home / RECEIPT, updated.serialize(), fsync_dir=True)


def _marked(marker: bytes | None, field: str) -> set[str]:
    pending = json.loads(marker) if marker is not None else {}
    keys = pending.get(field, []) if isinstance(pending, dict) else None
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        raise LifecycleError("Invalid Marketplace update marker")
    return set(keys)


def released_skills(marker: bytes | None) -> set[str]:
    """The skill folders the user deleted while the update that left *marker* was unfinished."""
    return _marked(marker, "released")


def written_items(marker: bytes | None) -> set[str]:
    """What the unfinished update that left *marker* put here, and any it took over from. An item the user
    already had is not in it."""
    return _marked(marker, "changes") | _marked(marker, "earlier")


def added_routines(marker: bytes | None) -> set[str]:
    """The routines among :func:`written_items`."""
    added = (re.fullmatch(r"routine:(.+):add-paused", k) for k in written_items(marker))
    return {match[1] for match in added if match}


def unreleased(folders: Iterable[str], released: Collection[str]) -> tuple[str, ...]:
    """*folders* without those the user deleted, or that were inside one."""
    gone = tuple(f"{folder}/" for folder in released)
    return tuple(sorted(k for k in folders if not f"{k}/".startswith(gone)))


def covered_skills(home: Path) -> tuple[str, ...]:
    """The skill folders a recall blocks now: the receipt's, as an unfinished update and the deletions made
    during it left them."""
    baseline = read_baseline(home)
    if baseline is None:
        return ()
    ours = baseline.shipped_skills
    try:
        marker = read_bytes(home, _PENDING)
        added = skill_dirs(dict.fromkeys(written_items(marker), ""))
        return unreleased({*ours, *added}, released_skills(marker))
    except (OSError, ValueError):
        return ours  # A damaged marker must not unblock what the receipt lists.


def job_rows(data: bytes | None) -> dict[str, Job]:
    # load_jobs repairs malformed stores on read. Do not mutate a profile in a
    # preview, and never drop junk or collapse duplicate ids during an update.
    if data is None:
        return {}
    try:
        store = json.loads(data.decode("utf-8-sig"))
        rows = store["jobs"] if isinstance(store, dict) else store
        if not isinstance(rows, list):
            raise ValueError
        result = {}
        for row in rows:
            key = row["id"]
            if not isinstance(key, str) or not key or key in result:
                raise ValueError
            result[key] = row
        return result
    except (ValueError, TypeError, KeyError):
        raise LifecycleError("Invalid routine store or duplicate routine ID") from None


def _paused_records(data: bytes | None) -> dict[str, Job]:
    # stage_distribution ran import_job_definitions in the private stage.
    # Only take the paused seed and authored fields. Re-importing into a
    # temporary store here would consult the clock, writing config backups
    # in the live home during a supposedly read-only preview.
    result = {}
    for key, row in job_rows(data).items():
        if (
            not _NAME.fullmatch(key)
            or not row.get("schedule")
            or jobs.job_payload_is_empty(row)
        ):
            raise LifecycleError("Invalid package routine")
        if (
            row.get("enabled") is not False
            or row.get("state") != "paused"
            or not row.get("paused_at")
            or row.get("next_run_at") is not None
        ):
            raise LifecycleError(
                "Expected paused routines from a freshly staged distribution"
            )
        seed = {
            k: row.get(k)
            for k in (
                "id",
                "enabled",
                "state",
                "paused_at",
                "paused_reason",
                "created_at",
                "next_run_at",
            )
        }
        result[key] = merge_job_definition(seed, row)
    return result


@dataclass(frozen=True, repr=False)
class Stage:
    baseline: Baseline
    files: dict[str, bytes]
    routines: dict[str, Job]
    executable: frozenset[str]
    source: str
    revision: str
    subdir: str


def _assets(stage: Path, entries: list) -> dict[str, bytes]:
    files = {}
    # The generic stage has a root avatar. Marketplace moves it into assets
    # before publishing a fresh profile; never claim both paths.
    avatar = read_bytes(stage, "avatar.webp")
    if avatar is None:
        avatar = read_bytes(stage, "assets/avatar.webp")
    if avatar is not None:
        files["assets/avatar.webp"] = avatar
    for source, parts in entries:
        if parts[0] not in {"skills", "SOUL.md", "LICENSE"}:
            continue
        for path in source.rglob("*") if source.is_dir() else (source,):
            if path.is_dir():
                continue
            relative = path.relative_to(stage).as_posix()
            if not _asset(relative):
                continue
            data = read_bytes(stage, relative)
            if data is None or relative in files:
                raise LifecycleError("Missing or overlapping package asset")
            files[relative] = data
    return files


def file_print(key: str, data: bytes) -> str:
    if key != dist.MANIFEST_FILENAME:
        return digest(data)
    # Materializing the same reviewed pin twice gives different installed_at
    # timestamps. Ignore only that volatile field for review and ownership.
    try:
        raw = hermes_yaml.safe_load(data.decode("utf-8-sig"))
        raw.pop("installed_at", None)
        return digest(encoded(raw))
    except (*dist.YAML_READ_ERRORS, AttributeError, TypeError):
        # A manually edited, unreadable installed manifest is a local change.
        return digest(data)


def load_stage(stage: Path, catalog_id: str) -> Stage:
    """Input is stage_distribution(...).target_dir, never a checkout or a live home."""
    if stage.is_symlink() or is_junction(stage) or not stage.is_dir():
        raise LifecycleError("Invalid distribution stage")
    dist._reject_distribution_symlinks(stage)
    manifest = dist.read_manifest(stage, catalog=True)
    if manifest is None or manifest.catalog_id != catalog_id:
        raise LifecycleError("Distribution does not match the installed agent")
    Version(manifest.version)
    entries = list(dist._owned_entries(stage, manifest))
    files = _assets(stage, entries)
    files[dist.MANIFEST_FILENAME] = (stage / dist.MANIFEST_FILENAME).read_bytes()
    executable = frozenset(
        k
        for k in files
        if k.startswith("skills/") and (stage / k).stat().st_mode & 0o100
    )
    store = dist._shipped_cron_store(entries)
    routines = _paused_records(read_bytes(stage, STORE) if store else None)
    plugins = tuple(sorted(p.name for p in manifest.plugins))
    prints: Prints = {k: file_print(k, v) for k, v in files.items()}
    baseline = Baseline(
        catalog_id,
        manifest.version,
        prints,
        {k: job_prints(v) for k, v in routines.items()},
        plugins,
        skill_dirs(prints),
        tuple(sorted(routines)),
    )
    return Stage(
        baseline,
        files,
        routines,
        executable,
        manifest.source,
        manifest.revision,
        manifest.subdir,
    )
