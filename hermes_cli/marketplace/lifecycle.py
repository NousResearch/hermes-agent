"""Non-destructive updates for one already authorized Marketplace profile.

The caller resolves the profile and the reviewed, pinned distribution. On fresh
install call record_install inside provisioning, before publication. For existing
profiles review preview_update(), resolve dependencies and then pass its token to
apply_update(). For an explicit rollback use a reviewed older stage and rollback=True
on both calls. A rollback uses the same three-way merge; it does not restore a
profile backup or uninstall dependencies. Never force-install over a live profile.
"""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import tempfile
from collections.abc import Collection
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from packaging.version import Version

import hermes_yaml

from agent.runtime_scope import bind_profile_scope
from cron import jobs
from cron.job_definition import merge_job_definition
from hermes_cli.marketplace.ownership import (
    GROUPS,
    RECEIPT,
    STORE,
    Baseline,
    Job,
    LifecycleError,
    Prints,
    Stage,
    added_routines,
    checked_path,
    digest,
    encoded,
    file_print,
    identity,
    job_prints,
    job_rows,
    load_stage,
    profile_meta,
    read_bytes,
    released_skills,
    skill_dirs,
    unreleased,
    written_items,
)
from hermes_cli.plugin_catalog import _normalize_repo
from hermes_cli.profile_distribution import MANIFEST_FILENAME
from hermes_time import now as hermes_now
from pm.filesystem import lock_path
from utils.atomic_rename import publish_file_exclusive
from utils.files import fsync_directory

_PENDING = ".market-update.json"
_PROVENANCE = (
    "catalog_tier",
    "catalog_version",
    "catalog_repo",
    "catalog_sha",
    "catalog_subdir",
)
_PAUSED_REASON = "The agent update changed this routine or files it uses. Read the changes, then turn it back on."
_MOVED_REASON = "This agent now comes from another repository. Read its routines, then turn them back on."


class StalePreview(LifecycleError):
    """The profile or the reviewed update changed; preview again."""


class RecoveryRequired(LifecycleError):
    """A concurrent edit or I/O failure prevented a full undo. Preview again."""


@dataclass(frozen=True)
class RoutineChange:
    """One routine the update changes or pauses. ``before`` and ``after`` hold only what differs, and only
    text a package shipped: a field the user edited is kept, so it is never here. ``files`` are the changed
    instruction and skill files the routine uses."""

    id: str
    name: str
    active: bool
    pauses: bool
    can_keep: bool  # the user may choose to leave it running
    before: dict[str, str]
    after: dict[str, str]
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceChange:
    old: str
    new: str


@dataclass(frozen=True)
class UpdatePreview:
    catalog_id: str
    installed_version: str
    version: str
    legacy: bool
    recovering: bool
    rollback: bool
    changes: tuple[str, ...]
    preserved: tuple[str, ...]
    conflicts: tuple[str, ...]
    retired: tuple[str, ...]
    removed_dependencies: tuple[str, ...]
    active_routines: tuple[str, ...]
    routines: tuple[RoutineChange, ...]
    source_change: SourceChange | None
    token: str


@dataclass(frozen=True, repr=False)
class _Write:
    key: str
    before: bytes | None
    after: bytes
    executable: bool = False


@dataclass(repr=False)
class _Merge:
    legacy: bool
    resume: frozenset[str]
    applying: bool
    pauses: bool  # a running routine stops when it, or a file it uses, changes
    changes: list[str] = field(default_factory=list)
    preserved: list[str] = field(default_factory=lambda: ["config.yaml"])
    conflicts: list[str] = field(default_factory=list)
    active: list[str] = field(default_factory=list)
    routines: list[RoutineChange] = field(default_factory=list)
    writes: list[_Write] = field(default_factory=list)

    def keep(self, key: str, *, conflict: bool = True) -> None:
        self.preserved.append(key)
        if conflict:
            self.conflicts.append(key)

    def refresh(
        self, key: str, old: str | None, local: str | None, new: str | None
    ) -> bool:
        if local == new and key in self.resume:
            return True
        if old is None or local != old:
            self.keep(key, conflict=old != new and local != new)
            return False
        if new != old:
            self.changes.append(key)
        return True


def _skill_collisions(
    home: Path, old: Baseline, stage: Stage, resume: frozenset[str]
) -> set[str]:
    # Don't inject package files into a same-named local skill or recreate
    # a removed skill under the guise of adding a new reference.
    protected = set()
    for key in stage.files:
        if key.endswith("/SKILL.md"):
            path = checked_path(home, key)
            if key in resume and (
                not path.exists()
                or digest(read_bytes(home, key) or b"") == stage.baseline.files[key]
            ):
                continue
            if (
                key not in old.files
                and path.parent.exists()
                and any(path.parent.iterdir())
            ) or (key in old.files and (not path.is_file() or old.files[key] is None)):
                protected.add(key.removesuffix("SKILL.md"))
    return protected


def _merge_files(home: Path, old: Baseline, stage: Stage, merge: _Merge) -> Prints:
    result: Prints = {key: None for key in old.files}
    protected = _skill_collisions(home, old, stage, merge.resume)
    for key, incoming in sorted(stage.files.items()):
        before = read_bytes(home, key)
        local = file_print(key, before) if before is not None else None
        new = stage.baseline.files[key]
        if local == new and (merge.legacy or key in merge.resume):
            result[key] = new
            continue
        result[key] = None
        if key in old.files:
            if not merge.refresh(key, old.files[key], local, new):
                continue
        elif (
            (merge.legacy and key != MANIFEST_FILENAME)
            or before is not None
            or key.startswith(tuple(protected))
        ):
            merge.keep(key)
            continue
        else:
            merge.changes.append(key)
        result[key] = new
        if local != new:
            merge.writes.append(_Write(key, before, incoming, key in stage.executable))
    return result


def _shipped_skills(
    home: Path, old: Baseline, files: Prints, written: set[str], released: set[str]
) -> tuple[str, ...]:
    """The skills a recall covers: those the package put here, edited and retired ones too. A folder that is
    gone was deleted, so whatever is made in its place later is the user's."""
    ours = {*old.shipped_skills, *skill_dirs(dict.fromkeys(written, ""))}
    left = {k for k in ours if (home / k / "SKILL.md").is_file()}
    return tuple(sorted({*unreleased(left, released), *skill_dirs(files)}))


def _routine_text(job: Job) -> dict[str, str]:
    schedule = job.get("schedule")
    if isinstance(schedule, dict):
        minutes = schedule.get("minutes")
        schedule = (
            schedule.get("display")
            or schedule.get("expr")
            or (f"every {minutes}m" if minutes else "")
        )
    shown = job.get("schedule_display") or schedule
    zone = job.get("timezone")
    skills = jobs._apply_skill_fields(job).get("skills") or []
    return {
        "prompt": str(job.get("prompt") or ""),
        "schedule": f"{shown or ''} ({zone})" if zone else str(shown or ""),
        "delivery": str(job.get("deliver") or "local"),
        "skills": ", ".join(map(str, skills)),
    }


def _routine_change(
    local: Job, selected: Job, *, active: bool, pauses: bool
) -> RoutineChange:
    before, after = _routine_text(local) if local else {}, _routine_text(selected)
    changed = [key for key in after if before.get(key, "") != after[key]]
    return RoutineChange(
        selected["id"],
        str(selected.get("name") or selected["id"]),
        active,
        pauses,
        pauses,
        {key: before[key] for key in changed if key in before},
        {key: after[key] for key in changed},
    )


def _delivery_prints(job: Job) -> set[str | None]:
    """The prints of this job's delivery. The default has several: left out, null or ``local``."""
    same = [job]
    if _routine_text(job)["delivery"] == "local":
        rest = {k: v for k, v in job.items() if k != "deliver"}
        same += [rest, {**rest, "deliver": None}, {**rest, "deliver": "local"}]
    return {job_prints(row)["delivery"] for row in same}


def _schedule_prints(job: Job) -> set[str | None]:
    """The prints of this job's schedule. Cron fills in ``schedule_display`` when it saves a new schedule on a
    running job, while a package may leave it out. A label that says something else is the user's."""
    schedule = job.get("schedule")
    derived = schedule.get("display") if isinstance(schedule, dict) else schedule
    same = [job]
    if job.get("schedule_display") in (None, derived):
        rest = {k: v for k, v in job.items() if k != "schedule_display"}
        same += [rest, *({**rest, "schedule_display": v} for v in (None, derived))]
    return {job_prints(row)["schedule"] for row in same}


def _update_routine(
    local: Job, old: Prints, incoming: Job, merge: _Merge
) -> tuple[Job, Prints]:
    current = job_prints(local)
    result = job_prints(incoming)
    # Another spelling of the default is no change. The receipt keeps the one it has.
    if {old["delivery"], result["delivery"]} <= _delivery_prints(local):
        current["delivery"] = result["delivery"] = old["delivery"]
    # So is a display cron derived. Compare in the spelling the receipt or the release has.
    same = _schedule_prints(local)
    if {old["schedule"], result["schedule"]} <= same:
        result["schedule"] = old["schedule"]
    for stamp in (result["schedule"], old["schedule"]):
        if stamp in same:
            current["schedule"] = stamp
    selected = dict(local)
    changed = set()
    for group, keys in GROUPS.items():
        if not merge.refresh(
            f"routine:{local['id']}:{group}", old[group], current[group], result[group]
        ):
            result[group] = None
        elif old[group] != result[group]:
            changed.add(group)
            for key in keys:
                selected.pop(key, None)
                if key in incoming:
                    selected[key] = incoming[key]
    if selected == local:
        return local, result
    active = jobs.is_job_runnable(local)
    if active:
        merge.active.append(local["id"])
    # The group also holds settings that do not move the delivery.
    moved = _routine_text(local)["delivery"] != _routine_text(selected)["delivery"]
    if changed & {"prompt", "schedule"} or ("delivery" in changed and moved):
        merge.routines.append(
            _routine_change(
                local, selected, active=active, pauses=active and merge.pauses
            )
        )
    # Re-anchoring a live schedule reads the clock (and can create config
    # backups on a cold cache). Do it only on apply in the target scope.
    if not merge.applying:
        return selected, result
    updated = merge_job_definition(local, selected)
    if "repeat" in local:
        updated["repeat"] = {**(local["repeat"] or {}), **updated["repeat"]}
        if selected.get("repeat") == local.get("repeat"):
            updated["repeat"] = local["repeat"]
    elif selected.get("repeat") is None:
        updated.pop("repeat", None)
    return updated, result


def _merge_jobs(live: dict[str, Job], old: Baseline, stage: Stage, merge: _Merge):
    result: dict[str, Prints | None] = {key: None for key in old.routines}
    rows = dict(live)
    for key, incoming in stage.routines.items():
        local = live.get(key)
        prior = old.routines.get(key)
        stamp = stage.baseline.routines[key]
        if prior is not None and local is not None:
            rows[key], result[key] = _update_routine(local, prior, incoming, merge)
        elif (
            (merge.legacy or f"routine:{key}:add-paused" in merge.resume)
            and local is not None
            and job_prints(local) == stamp
        ):
            result[key] = stamp
        elif merge.legacy or local is not None or key in old.routines:
            merge.keep(f"routine:{key}")
            result[key] = None
        else:
            merge.changes.append(f"routine:{key}:add-paused")
            merge.routines.append(
                _routine_change({}, incoming, active=False, pauses=False)
            )
            rows[key], result[key] = incoming, stamp
    return rows, result


def _shipped_routines(
    old: Baseline, routines: dict[str, Prints | None], legacy: bool, added: set[str]
) -> tuple[str, ...]:
    """The routines a recall or a new source pauses. One kept out because the user already had a job with its ID
    is not the package's. A copy without a receipt cannot tell, so there it counts."""
    ours = {k for k, prints in routines.items() if prints or legacy}
    return tuple(sorted(ours.union(old.shipped_routines, added)))


def _live_routines(home: Path, stage: Stage) -> dict[str, Job]:
    try:
        return job_rows(read_bytes(home, STORE))
    except LifecycleError:
        if stage.routines:
            raise
        return {}  # Not this update's store to judge: it ships no routine.


def _mentioned(text: str, names: set[str]) -> set[str]:
    return {
        name
        for name in names
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE)
    }


def _used_files(
    home: Path, stage: Stage, files: Prints, merge: _Merge, rows: dict[str, Job]
) -> dict[str, tuple[str, ...]]:
    """The changed files each routine uses: SOUL.md, and any file of a skill it lists. A run can also open
    skills it does not list, so one named by the prompt, SOUL.md or a used skill counts, and a routine that
    lists none may use them all."""
    # A resumed update already wrote some files, and a file the user edited has no print.
    changed = [k for k in merge.resume.union(merge.changes) if files.get(k)]
    folders = {key: set(key.split("/")[1:-1]) for key in stage.files}
    names = {key.split("/")[-2] for key in stage.files if key.endswith("/SKILL.md")}

    def text(key: str) -> str:
        shipped = stage.files.get(key) if files.get(key) else None
        return (shipped or read_bytes(home, key) or b"").decode("utf-8", "replace")

    linked: dict[str, set[str]] = {name: set() for name in names}
    for key, parts in folders.items():
        for name in parts & names:
            linked[name] |= _mentioned(text(key), names)
    always = _mentioned(text("SOUL.md"), names)
    used = {}
    for key, job in rows.items():
        if job.get("no_agent"):
            continue  # Only a script runs: it reads neither.
        listed = jobs._apply_skill_fields(job).get("skills") or []
        skills = {str(skill).rsplit("/", 1)[-1] for skill in listed}
        todo = skills | always | _mentioned(str(job.get("prompt") or ""), names)
        while todo:
            skills |= todo
            todo = {n for name in todo for n in linked.get(name, ())} - skills
        used[key] = tuple(
            sorted(
                k
                for k in changed
                if k == "SOUL.md"
                or (k.startswith("skills/") and (not listed or folders[k] & skills))
            )
        )
    return used


def _source_label(source: str, subdir: str) -> str:
    if source.startswith("bundled:"):
        return "Hermes"
    return f"{source} ({subdir})" if subdir else source


def _source_change(meta: dict[str, Any], stage: Stage) -> SourceChange | None:
    # profile.yaml, not distribution.yaml: an interrupted update may already have replaced the manifest.
    source = str(meta.get("catalog_repo") or f"bundled:{meta['catalog_id']}")
    subdir = str(meta.get("catalog_subdir") or "").strip("/")
    if (_normalize_repo(source), subdir) == (
        _normalize_repo(stage.source),
        stage.subdir.strip("/"),
    ):
        return None
    return SourceChange(
        _source_label(source, subdir), _source_label(stage.source, stage.subdir)
    )


def _pause_all(
    routines: list[RoutineChange], ids: set[str], live: dict[str, Job]
) -> list[RoutineChange]:
    """A new repository pauses every running routine of the agent, without the choice to keep one on."""
    known = {row.id for row in routines}
    rest = [
        _routine_change(live[key], live[key], active=True, pauses=True)
        for key in ids - known
    ]
    return [
        replace(row, pauses=row.id in ids, can_keep=False) for row in [*routines, *rest]
    ]


def _moved_profile(meta: dict[str, Any], stage: Stage, tier: str) -> bytes:
    kept = {k: v for k, v in meta.items() if k not in _PROVENANCE}
    bundled = stage.source.startswith("bundled:")
    source = {
        "catalog_tier": tier,
        "catalog_version": stage.baseline.version,
        "catalog_repo": "" if bundled else stage.source,
        "catalog_sha": "" if bundled else stage.revision,
        "catalog_subdir": stage.subdir,
    }
    data = {**kept, **{k: v for k, v in source.items() if v}}
    return hermes_yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode()


@dataclass(frozen=True, repr=False)
class _Plan:
    preview: UpdatePreview
    files: list[_Write]
    before: dict[str, Job]
    after: dict[str, Job]
    profile: _Write | None  # written only when the source or the tier changes
    receipt: _Write
    pending: _Write


def _resume(data: bytes | None, fingerprint: str) -> frozenset[str]:
    # If the process stopped between two atomic renames, re-adopt only the
    # exact postimages of reviewed actions. Never treat arbitrary local changes
    # as the new baseline, even on a retry of the same version.
    if data is None:
        return frozenset()
    try:
        pending = json.loads(data)
        changes = pending["changes"]
        if not isinstance(changes, list) or not all(
            isinstance(k, str) for k in changes
        ):
            raise ValueError
        return (
            frozenset(changes) if pending["fingerprint"] == fingerprint else frozenset()
        )
    except (KeyError, TypeError, ValueError):
        raise RecoveryRequired("Invalid Marketplace update marker") from None


def _plan(
    home: Path,
    stage: Stage,
    rollback: bool,
    tier: str,
    *,
    applying: bool = False,
    keep_running: frozenset[str] = frozenset(),
) -> _Plan:
    catalog_id, version = identity(home)
    new = stage.baseline
    if catalog_id != new.catalog_id:
        raise LifecycleError("Agent identity changed")
    previous = read_bytes(home, RECEIPT)
    old = (
        Baseline.parse(previous, catalog_id)
        if previous is not None
        else Baseline(catalog_id, version, {}, {}, (), (), ())
    )
    older = bool(old.version) and Version(new.version) < Version(old.version)
    if older != rollback:
        raise LifecycleError("An older distribution requires an explicit rollback")
    marker = read_bytes(home, _PENDING)
    fingerprint = digest(
        encoded([digest(previous or b""), sorted(stage.executable), asdict(new)])
    )
    merge = _Merge(
        legacy=previous is None,
        resume=_resume(marker, fingerprint),
        applying=applying,
        # Hosting a copy is not writing it: a routine stays on only for our own agent, from our tree.
        pauses=tier != "official" or not stage.source.startswith("bundled:"),
    )
    files = _merge_files(home, old, stage, merge)
    live = _live_routines(home, stage)
    rows, routines = _merge_jobs(live, old, stage, merge)
    profile = read_bytes(home, "profile.yaml")
    meta = profile_meta(home)
    moved = _source_change(meta, stage)
    running = {k for k, job in live.items() if jobs.is_job_runnable(job)}
    used = _used_files(home, stage, files, merge, {k: rows[k] for k in live})
    changes = merge.routines
    if merge.pauses:
        known = {row.id for row in changes}
        changes = [replace(row, files=used.get(row.id, ())) for row in changes]
        changes += [
            replace(
                _routine_change(rows[k], rows[k], active=True, pauses=True),
                files=used[k],
            )
            for k in running - known
            if used.get(k)
        ]
    # Also when that update was to another release: this one takes over what it already put here.
    written = written_items(marker)
    added = added_routines(marker) & live.keys()
    shipped = _shipped_routines(old, routines, merge.legacy, added)
    if moved:
        stops = {row.id for row in changes if row.pauses}
        changes = _pause_all(changes, running.intersection(shipped) | stops, live)
    if applying:
        stop = {
            "enabled": False,
            "state": "paused",
            "paused_at": hermes_now().isoformat(),
            "paused_reason": _MOVED_REASON if moved else _PAUSED_REASON,
            # A fire claimed before the update must not run what it changed.
            "fire_claim": None,
        }
        for row in changes:
            if row.pauses and row.id not in keep_running:
                rows[row.id] = {**rows[row.id], **stop}
    released = released_skills(marker)
    receipt = replace(
        new,
        files=files,
        routines=routines,
        shipped_skills=_shipped_skills(home, old, files, written, released),
        shipped_routines=shipped,
    ).serialize()
    retired = [k for k, v in old.files.items() if v and k not in new.files]
    retired.extend(
        f"routine:{k}" for k, v in old.routines.items() if v and k not in new.routines
    )
    preview = UpdatePreview(
        catalog_id,
        old.version,
        new.version,
        merge.legacy,
        marker is not None,
        rollback,
        tuple(sorted(merge.changes)),
        tuple(sorted(merge.preserved)),
        tuple(sorted(merge.conflicts)),
        tuple(sorted(retired)),
        tuple(sorted(set(old.plugins) - set(new.plugins))),
        tuple(
            sorted(
                {k for k in running if used.get(k)}.union(
                    merge.active, (row.id for row in changes if row.pauses)
                )
            )
        ),
        tuple(sorted(changes, key=lambda row: row.id)),
        moved,
        "",
    )
    # Bind the review to this copy, its baseline, the exact package and the
    # proposed actions, not volatile counters, credentials or user text.
    info = home.stat()
    token = digest(
        encoded(
            [
                str(home),
                info.st_dev,
                info.st_ino,
                fingerprint,
                digest(marker or b""),
                asdict(preview),
            ]
        )
    )
    pending = encoded(
        {
            "fingerprint": fingerprint,
            "changes": sorted(merge.resume.union(merge.changes)),
            "earlier": sorted(written - merge.resume),
            "released": sorted(released),
        }
    )
    return _Plan(
        replace(preview, token=token),
        merge.writes,
        live,
        rows,
        # The copy keeps its listing's tier for the day that listing is gone.
        _Write("profile.yaml", profile, _moved_profile(meta, stage, tier))
        if moved or meta.get("catalog_tier") != tier
        else None,
        _Write(RECEIPT, previous, receipt),
        _Write(_PENDING, marker, pending),
    )


# What a link or a no-replace rename answers where the platform or the filesystem has neither.
_NO_EXCLUSIVE_PUBLISH = frozenset(
    {
        errno.EPERM,
        errno.EACCES,
        errno.EINVAL,
        errno.ENOSYS,
        errno.ENOTSUP,
        errno.EOPNOTSUPP,
    }
)


def _publish_new(tmp: str, path: Path) -> None:
    """Move the complete *tmp* to *path* unless something is there. Leaves no lock file beside it: the caller
    holds the profile's update lock, or the profile is not published yet."""
    try:
        created = publish_file_exclusive(tmp, str(path))
    except (AttributeError, OSError) as exc:  # Termux's Python has no os.link
        if isinstance(exc, OSError) and exc.errno not in _NO_EXCLUSIVE_PUBLISH:
            raise
        created = not os.path.lexists(path)
        if created:
            os.replace(tmp, path)  # A real permission problem fails here again.
    if not created:
        raise StalePreview("Agent content changed during update")


def _publish(home: Path, write: _Write) -> None:
    """Check the preimage immediately before publication; never clobber a new file."""
    path = checked_path(home, write.key)
    for directory in reversed(path.relative_to(home).parents):
        if directory.parts:
            (home / directory).mkdir(exist_ok=True)
    mode = (
        stat.S_IMODE(path.stat().st_mode)
        if write.before is not None
        else (0o700 if write.executable else 0o600)
    )
    fd, tmp = tempfile.mkstemp(prefix=".market-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(write.after)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        if read_bytes(home, write.key) != write.before:
            raise StalePreview("Agent content changed during update")
        if write.before is None:
            _publish_new(tmp, path)
        else:
            os.replace(tmp, path)
        fsync_directory(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _undo(home: Path, write: _Write) -> None:
    current = read_bytes(home, write.key)
    if current == write.before:
        return
    if current != write.after:
        raise RecoveryRequired("Concurrent changes preserved")
    if write.before is None:
        checked_path(home, write.key).unlink()
    else:
        _publish(home, _Write(write.key, write.after, write.before))


def _restore(
    home: Path, plan: _Plan, attempted: list[_Write], wrote_jobs: bool
) -> None:
    incomplete = False
    if wrote_jobs:
        try:
            current = job_rows(read_bytes(home, STORE))
            if current == plan.after:
                jobs.save_jobs(
                    list(plan.before.values()),
                    removed_ids=plan.after.keys() - plan.before.keys(),
                )
            elif current != plan.before:
                incomplete = True
        # health: allow BLE001 -- a failed undo step must not skip the rest
        except Exception:
            incomplete = True
    for write in reversed(attempted):
        try:
            _undo(home, write)
        # health: allow BLE001 -- a failed undo step must not skip the rest
        except Exception:
            incomplete = True
    if incomplete:
        raise RecoveryRequired(
            "Could not fully undo the update; preview again before retrying"
        ) from None
    _undo(home, plan.pending)


def _commit(home: Path, plan: _Plan) -> None:
    # Undo only our exact postimages, in memory; never back up a live profile,
    # routine history, or config in an ownership receipt. Publish receipt last.
    if (
        not plan.files
        and plan.profile is None
        and plan.before == plan.after
        and plan.receipt.before == plan.receipt.after
    ):
        if plan.pending.before is not None:
            checked_path(home, _PENDING).unlink()
        return
    attempted: list[_Write] = []
    wrote_jobs = False
    _publish(home, plan.pending)
    try:
        for write in plan.files:
            _publish(home, write)
            attempted.append(write)
        if plan.before != plan.after:
            if job_rows(read_bytes(home, STORE)) != plan.before:
                raise StalePreview("Routine store changed during update")
            wrote_jobs = True
            jobs.save_jobs(list(plan.after.values()))
        for write in filter(None, (plan.profile, plan.receipt)):
            if write.before != write.after:
                _publish(home, write)
                attempted.append(write)
        checked_path(home, _PENDING).unlink()
    except BaseException:
        _restore(home, plan, attempted, wrote_jobs)
        raise


def record_install(home: Path, stage: Path) -> Baseline:
    """Stamp a fresh *unpublished* profile, never an existing installation."""
    catalog_id, _ = identity(home)
    with bind_profile_scope(home, hydrate_secrets=False):
        baseline = load_stage(stage, catalog_id).baseline
        _publish(home, _Write(RECEIPT, None, baseline.serialize()))
        return baseline


def _update_stage(home: Path, stage: Path, catalog_id: str) -> Stage:
    source, target = stage.resolve(), home.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise LifecycleError("Updates require a separate private stage")
    return load_stage(stage, catalog_id)


@contextmanager
def _locked(home: Path, stage: Stage, routines: bool):
    # The cron lock can degrade on timeout; serialize Market writers separately.
    # Use the skill manager's basename locks in its own sorted order. Do not
    # resolve through a global skill search or create locks in another profile.
    with ExitStack() as stack:
        locks = {
            f"skills/.locks/{digest(Path(k).parent.name.encode())}.lock"
            for k in stage.files
            if k.endswith("/SKILL.md")
        }
        for name in (".market-update.lock", *sorted(locks)):
            path = checked_path(home, name)
            if name.startswith("skills/"):
                path.parent.parent.mkdir(exist_ok=True)
                path.parent.mkdir(exist_ok=True)
            fd = lock_path(path, timeout=5)
            if fd is None:
                raise LifecycleError("Agent content is busy; retry the update")
            stack.callback(os.close, fd)
        if routines:
            for key in (STORE, "cron/.jobs.lock", "cron/output"):
                checked_path(home, key)
            stack.enter_context(jobs.use_cron_store(home))
            stack.enter_context(jobs._jobs_lock())
        yield


def preview_update(
    home: Path, stage: Path, *, rollback: bool = False, tier: str = "community"
) -> UpdatePreview:
    """No live writes or repairs. Conflicts will be retained, not overwritten.

    *tier* is the release's catalog tier. Only an official release that ships with Hermes leaves a running
    routine on when it changes the routine or a file the routine uses."""
    catalog_id, _ = identity(home)
    with bind_profile_scope(home, hydrate_secrets=False):
        return _plan(
            home, _update_stage(home, stage, catalog_id), rollback, tier
        ).preview


def apply_update(
    home: Path,
    stage: Path,
    *,
    expected_token: str,
    rollback: bool = False,
    tier: str = "community",
    keep_running: Collection[str] = (),
    accept_source: bool = False,
) -> UpdatePreview:
    """Recompute under the target cron store lock, retaining even late runtime updates.

    *keep_running* names the changed routines the user chose to leave on. *accept_source* is the separate
    yes a release from another repository or subfolder needs."""
    catalog_id, _ = identity(home)
    with bind_profile_scope(home, hydrate_secrets=False):
        incoming = _update_stage(home, stage, catalog_id)
        preview = _plan(home, incoming, rollback, tier).preview
        if preview.token != expected_token:
            raise StalePreview("Update changed; review the new preview before retrying")
        if preview.source_change and not accept_source:
            raise LifecycleError("Accept the agent's new source before updating")
        keep = frozenset(keep_running)
        if not keep <= {row.id for row in preview.routines if row.can_keep}:
            raise StalePreview(
                "A routine changed; review the new preview before retrying"
            )
        writes_jobs = bool(
            incoming.routines or preview.source_change or preview.routines
        )
        with _locked(home, incoming, writes_jobs):
            plan = _plan(
                home, incoming, rollback, tier, applying=True, keep_running=keep
            )
            if plan.preview.token != expected_token:
                raise StalePreview(
                    "Update changed; review the new preview before retrying"
                )
            _commit(home, plan)
            return plan.preview
