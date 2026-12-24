"""Installation-wide decisions, with paths in portable engine coordinates."""

from contextlib import closing
from dataclasses import dataclass
from itertools import chain

from hermes_upgrade import RELEASES
from hermes_upgrade.detect.files import PROMPT
from hermes_upgrade.detect.markers import Scan
from hermes_upgrade.detect.shapes import BASE, CACHE, SHARED, STATE
from hermes_upgrade.engine.home import Installation
from hermes_upgrade.engine.versions import chain_between, index_of

type Key = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Datum:
    home: str
    path: str
    status: str
    level: str | None
    next_change: str | None
    markers: tuple[str, ...]
    unrecognised_objects: tuple[str, ...] = ()

    @property
    def diagnostic(self) -> str | None:
        """A per-datum reason suitable for preflight (no stamp contents)."""
        return "Disagreeing version stamps; store held." if self.status == "ambiguous-stamp" else None

    @property
    def key(self) -> Key:
        return self.home, self.path


@dataclass(frozen=True, slots=True)
class Detection:
    data: tuple[Datum, ...]
    floor: str | None
    detected: str
    start: str
    target: str
    below_floor: tuple[Key, ...]
    too_new: tuple[Key, ...]
    unknown: tuple[Key, ...]
    conflicts: tuple[Key, ...]
    no_evidence: bool
    allowed: bool
    ambiguous_stamps: tuple[Key, ...] = ()
    information: tuple[str, ...] = ()
    # Additional binding evidence, not independent installation-start witnesses.
    components: tuple[Datum, ...] = ()
    unrecognised: tuple[Key, ...] = ()
    unusable_stamp_structures: tuple[Key, ...] = ()

    def status(self, home: str, datum: str) -> str:
        """A missing managed path is not a damaged or unversioned one."""
        return next((d.status for d in chain(self.data, self.components) if d.key == (home, datum)), "absent")

    def level(self, home: str, datum: str) -> str | None:
        return next((d.level for d in chain(self.data, self.components) if d.key == (home, datum)), None)

    def path_admissible(self, home: str, path: str) -> bool:
        """Use physical range evidence independently of per-component levels."""
        key = home, path
        return key not in self.below_floor and key not in self.too_new

    def later_than(self, home: str, datum: str, target: str) -> bool:
        level = self.level(home, datum)
        return level is not None and index_of(level) > index_of(target)

    def has(self, marker_id: str) -> bool:
        return any(marker_id in d.markers for d in self.data)

    def at_least(self, release: str) -> bool:
        return self.floor is not None and index_of(self.floor) >= index_of(release)


def _rows(view: Scan) -> list[Datum]:
    # The migration packages import our factory. Resolve the registry only
    # after those imports have finished, so the declared tuples are authoritative.
    from hermes_upgrade.migrations import MIGRATIONS

    hits = {path: [] for path in view.inventory}
    for migration in MIGRATIONS:
        target = migration.target
        for marker in migration.markers:
            if marker.scope == "root" and not view.is_root:
                continue
            if marker.members:
                paths = marker.members(view)
            elif marker.present and marker.present(view) and marker.datum:
                paths = (marker.datum,)
            else:
                continue
            for path in paths:
                hits[path].append(f"{target}:{marker.id}")
    rows = []
    for path, shape in sorted(view.inventory.items()):
        markers = tuple(hits[path])
        level = markers[-1].partition(":")[0] if markers else shape.level
        pending = next((r for r in shape.milestones if not shape.proves(r)), None)
        if shape.status in ("older", "unknown"):
            pending = RELEASES[1]
        rows.append(Datum(view.id, path, shape.status, level, pending, markers, shape.unrecognised_objects))
    return rows


def _source(rows: list[Datum]) -> str:
    latest = max((d.level for d in rows if d.level), key=index_of, default=BASE)
    # A lagging store may also need unversioned work in the gap before its
    # next milestone. Don't borrow an intermediate witness from a sibling.
    levels = {d.path: d.level for d in rows}
    source = latest
    for datum in rows:
        if not datum.next_change or index_of(datum.next_change) > index_of(latest):
            continue
        bound = datum.level or BASE
        # A projection inside a pre-change store is already compatible with
        # that store. Only rewind it independently if the store outran it.
        store = datum.path.partition("#")[0]
        store = store.removesuffix(":delivery_obligations").removesuffix(":hosted_rooms")
        parent = levels.get(store)
        if parent and index_of(bound) < index_of(parent) < index_of(datum.next_change):
            bound = parent
        source = min(source, bound, key=index_of)
    return source


def detect(
    installation: Installation,
    *,
    from_release: str | None = None,
    to_release: str = RELEASES[-1],
    force_older_data: bool = False,
) -> Detection:
    """Return JSON-ready evidence (dataclasses.asdict) without taking the installation lock."""
    target = RELEASES[index_of(to_release)]
    requested = RELEASES[index_of(from_release)] if from_release is not None else None
    if requested:
        chain_between(requested, target)
    rows = []
    components = []
    work_keys = {f"{path}:hosted_room_work_records_source" for path in (STATE, SHARED)}
    sources = []
    conflicts = []
    names: dict = {}  # the store names of all homes, examined once (engine.home.View._group)
    for home in installation.homes:
        with closing(Scan(home, installation.root / ".upgrade", installation=installation)) as view:
            view.names = names
            # Work already contributes to the physical store ladder. Keep its exact
            # binding for pass gating without counting the same fact again in _source.
            local = []
            for row in _rows(view):
                if row.path in work_keys:
                    components.append(row)
                else:
                    local.append(row)
        rows.extend(local)
        if not any(d.level or d.next_change for d in local):
            continue
        source = _source(local)
        sources.append(source)
        if requested and index_of(requested) > index_of(source):
            blocked = [
                d.key for d in local if d.next_change and index_of(d.next_change) <= index_of(requested)
            ]
            conflicts.extend(blocked or [d.key for d in local if d.level == source])
    detected = min(sources, key=index_of, default=BASE)
    start = requested or min((detected, target), key=index_of)
    floor = max((d.level for d in rows if d.level), key=index_of, default=None)
    below = tuple(d.key for d in rows if d.status == "older")
    newer = tuple(dict.fromkeys((d.home, d.path.partition('#')[0]) for d in rows if d.status == 'newer'))
    unknown = tuple(d.key for d in rows if d.status == "unknown")
    no_evidence = not any(d.level and d.path not in (CACHE, PROMPT) for d in rows)
    ambiguous = tuple(d.key for d in rows if d.status == "ambiguous-stamp")
    roots = {home.id: home.path for home in installation.homes}
    unrecognised = tuple(d.key for d in rows if d.status == 'unrecognised')
    unusable = tuple(d.key for d in rows if d.status == 'unusable-stamp-structure')
    held_paths = {(home, path.partition('#')[0]) for home, path in (*unrecognised, *unusable)}
    information = tuple(
        f"unrecognised objects in {roots[d.home] / d.path}: {', '.join(map(repr, d.unrecognised_objects))}; "
        "not used as version evidence"
        for d in rows if d.unrecognised_objects and (d.home, d.path.partition('#')[0]) not in held_paths
    )
    allowed = not (
        no_evidence or newer or ambiguous or unrecognised or unusable or conflicts
        or (below and not force_older_data)
    )
    return Detection(
        tuple(rows),
        floor,
        detected,
        start,
        target,
        below,
        newer,
        unknown,
        tuple(conflicts),
        no_evidence,
        allowed,
        ambiguous,
        information,
        tuple(components),
        unrecognised,
        unusable,
    )
