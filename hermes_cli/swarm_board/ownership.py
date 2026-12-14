"""Worker ownership contracts for a Kanban swarm.

Each worker may declare the paths it writes (``owns``), the paths it only
reads (``reads``), a definition of done and the workers it runs after. Before
any card is created :func:`find_conflicts` flags two workers that could write
the same file: equal paths, or one path nested under the other. Reads never
conflict. An overlap is allowed when the root lists the path as an explicit
shared write, or when one worker is ordered after the other (an approved
serial dependency), so they never run at the same time.

This is a coordination contract checked before launch, not OS isolation:
nothing stops a worker process from writing outside its declared paths.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class WorkerContract:
    """One worker's declared scope, as published in the root scope map."""

    name: str
    owns: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    done_when: str = ""
    after: tuple[str, ...] = ()
    group: str = ""
    task_id: str | None = None


@dataclass(frozen=True)
class OwnershipConflict:
    """Two workers that may write the same path concurrently."""

    first: str
    second: str
    first_path: str
    second_path: str

    def describe(self) -> str:
        if self.first_path == self.second_path:
            where = f"both write {self.first_path}"
        else:
            where = f"{self.first_path} overlaps {self.second_path}"
        return f"{self.first} and {self.second}: {where}"


def normalize_path(raw: str) -> str:
    """Comparable form of a declared path: forward slashes, no ``./``, no
    trailing slash. ``ValueError`` for an empty path or one escaping the
    workspace with ``..``."""
    text = (raw or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("ownership paths must not be empty")
    norm = posixpath.normpath(text)
    if norm == ".." or norm.startswith("../"):
        raise ValueError(f"ownership path {raw!r} leaves the workspace")
    return norm


def _overlaps(a: str, b: str) -> bool:
    if a == b or a == ".":
        return True
    return b.startswith(a.rstrip("/") + "/")


def _covered(path: str, shared: Sequence[str]) -> bool:
    """True when ``path`` lies inside an explicitly shared write path."""
    return any(_overlaps(s, path) for s in shared)


def serial_order(after: Mapping[str, Sequence[str]]) -> dict[str, set[str]]:
    """Transitive ``worker -> every worker it runs after``. ``ValueError`` on an
    unknown name or a cycle."""
    names = set(after)
    for name, deps in after.items():
        for dep in deps:
            if dep not in names:
                raise ValueError(f"worker {name!r} runs after unknown worker {dep!r}")
            if dep == name:
                raise ValueError(f"worker {name!r} cannot run after itself")
    closure: dict[str, set[str]] = {}

    def visit(name: str, trail: tuple[str, ...]) -> set[str]:
        if name in closure:
            return closure[name]
        if name in trail:
            raise ValueError("serial dependencies form a cycle: " + " -> ".join((*trail, name)))
        seen: set[str] = set()
        for dep in after[name]:
            seen.add(dep)
            seen |= visit(dep, (*trail, name))
        closure[name] = seen
        return seen

    for name in after:
        visit(name, ())
    return closure


def find_conflicts(
    owns: Mapping[str, Iterable[str]],
    *,
    after: Mapping[str, Sequence[str]] | None = None,
    shared_writes: Iterable[str] = (),
) -> list[OwnershipConflict]:
    """Every pair of workers whose write paths overlap and that may run at the
    same time. ``owns`` maps worker name -> declared write paths."""
    names = list(owns)
    order = serial_order({n: list((after or {}).get(n, ())) for n in names})
    shared = [normalize_path(p) for p in shared_writes]
    paths = {n: sorted({normalize_path(p) for p in owns[n]}) for n in names}
    conflicts: list[OwnershipConflict] = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if first in order[second] or second in order[first]:
                continue
            for a in paths[first]:
                for b in paths[second]:
                    if not (_overlaps(a, b) or _overlaps(b, a)):
                        continue
                    if _covered(a, shared) and _covered(b, shared):
                        continue
                    conflicts.append(OwnershipConflict(first, second, a, b))
    return conflicts


def scope_map(workers: Sequence[WorkerContract], *, shared_writes: Iterable[str] = ()) -> dict[str, object]:
    """The structured index published on the swarm root."""
    return {
        "workers": contract_rows(workers),
        "shared_writes": sorted({normalize_path(p) for p in shared_writes}),
        "enforcement": "declared contract checked before launch; not OS isolation",
    }


def contract_rows(workers: Sequence[WorkerContract]) -> list[dict[str, object]]:
    """One scope-map row per worker, in input order."""
    entries: list[dict[str, object]] = []
    for w in workers:
        others = sorted({normalize_path(p) for other in workers if other.name != w.name for p in other.owns})
        entries.append({
            "name": w.name,
            "task_id": w.task_id,
            "group": w.group or None,
            "owns": sorted({normalize_path(p) for p in w.owns}),
            "reads": sorted({normalize_path(p) for p in w.reads}),
            "must_not_write": others,
            "done_when": w.done_when,
            "after": list(w.after),
        })
    return entries


def contract_text(entry: Mapping[str, object], shared_writes: Sequence[str]) -> str:
    """The worker-facing contract appended to its card body; ``entry`` is one
    ``scope_map()["workers"]`` row."""
    def listing(values: object) -> str:
        items = [str(v) for v in values] if isinstance(values, (list, tuple)) else []
        return ", ".join(f"`{v}`" for v in items) if items else "(none declared)"

    lines = [
        "\n\n## Ownership contract",
        f"- You own (may write): {listing(entry.get('owns'))}",
        f"- You may read: {listing(entry.get('reads'))} and anything else you need to read",
        f"- Do not write (owned by another worker): {listing(entry.get('must_not_write'))}",
    ]
    if shared_writes:
        lines.append(f"- Shared writes (coordinate on the blackboard first): {listing(list(shared_writes))}")
    if entry.get("after"):
        lines.append(f"- You run after: {listing(entry.get('after'))}")
    if entry.get("done_when"):
        lines.append(f"- Done when: {entry['done_when']}")
    lines.append("- This contract is checked before launch; it is not enforced by the operating system.")
    return "\n".join(lines) + "\n"
