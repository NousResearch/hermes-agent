"""Submit proposed plugin selections to the independent PM publisher."""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Optional


class AdmissionRefused(RuntimeError):
    """The candidate set was refused; config and environment untouched."""


class SelectionRaced(AdmissionRefused):
    """Another writer changed the plugin selection while PM prepared this one; nothing was published,
    so re-reading the selection and proposing again is safe."""


class DependencyConflict(AdmissionRefused):
    """PM's resolver proved the candidate set cannot co-install with the pinned dependency set.

    The raw ``uv lock`` output names hashed workspace members, not the plugin the user asked for, so
    the message leads with the plugin and keeps the resolver's cause for the details.
    """

    def __init__(self, cause: str, *, plugin: Optional[str] = None):
        self.cause = cause
        self.plugin = plugin
        who = f"Plugin '{plugin}'" if plugin else "The plugin selection"
        super().__init__(
            f"{who} conflicts with the dependencies pinned by Hermes core or an enabled plugin, "
            f"so it was not admitted. Resolver: {cause}")


def candidate_member_dirs(
    candidate_enabled: Iterable[str],
    candidate_disabled: Iterable[str] = (),
    *,
    active_plugins_dir: Optional[Path] = None,
    extra_dirs: Iterable[Path] = (),
) -> list[Path]:
    """Shipped callers' member-list adapter; new discovery belongs to PM.

    Without an active plugins dir, preserve every home's recorded selection.
    """
    from pm.publication import candidate_members

    active = Path(active_plugins_dir) if active_plugins_dir else None
    return candidate_members(
        extra_dirs,
        proposed_home=active.parent if active else None,
        enabled=candidate_enabled,
        disabled=candidate_disabled,
    )


def admit_plugin_set_change(
    candidate_enabled: set,
    candidate_disabled: set,
    *,
    active_plugins_dir: Optional[Path] = None,
    extra_dirs: Iterable[Path] = (),
    expected_config: str | None = None,
    plugin: Optional[str] = None,
    settled: Iterable[str] = (),
) -> None:
    """PM discovers and validates the proposed union under its install lock.

    No config or dependency selection is written by this application process. *plugin* names the
    plugin being admitted so a resolver conflict is reported against it (:class:`DependencyConflict`).
    *settled* names the plugins the user just decided on, so an update never undoes that decision.
    """
    from hermes_constants import get_hermes_home
    from pm.client import sync_venv
    from pm.plugin_inputs import Selection

    home = Path(active_plugins_dir).parent if active_plugins_dir is not None else get_hermes_home()
    try:
        sync_venv(explicit=True, plugins=Selection({
            "home": str(home.resolve()), "enabled": sorted(candidate_enabled),
            "disabled": sorted(candidate_disabled), "extra_dirs": [str(Path(d).resolve()) for d in extra_dirs],
            "settled": sorted(settled),
            **({"expected_config": expected_config} if expected_config is not None else {}),
        }))
    except Exception as exc:
        from pm.publication import SelectionChanged
        from pm.workspace import ResolutionConflict

        if isinstance(exc, ResolutionConflict):
            raise DependencyConflict(exc.cause, plugin=plugin) from exc
        raise (SelectionRaced if isinstance(exc, SelectionChanged) else AdmissionRefused)(str(exc)) from exc


# How long an enable that rebuilds the environment waits for this process's other installs to catch up.
_GATHER_SECONDS = 5.0


class QueuedEnable:
    """One plugin waiting to be enabled. ``published``: another install's selection already carried it."""

    def __init__(self, name: str, aliases: Iterable[str]):
        self.name, self.aliases, self.published = name, frozenset(aliases), False


class EnableQueue:
    """The enables one Hermes home has waiting in this process that rebuild the environment. It is rebuilt
    per published selection, not per plugin, so whoever publishes next takes every one waiting with it."""

    def __init__(self):
        self._changed = threading.Condition()
        self._arriving = 0
        self._waiting: list[QueuedEnable] = []

    @contextmanager
    def arriving(self) -> Iterator[Callable[[], None]]:
        """An install is on its way to its enable. The yielded callable ends that early: when the install
        starts waiting here itself, or is enabled without a rebuild."""
        pending = [True]

        def arrived() -> None:
            with self._changed:
                if pending:
                    pending.clear()
                    self._arriving -= 1
                    self._changed.notify_all()

        with self._changed:
            self._arriving += 1
        try:
            yield arrived
        finally:
            arrived()

    @contextmanager
    def waiting(self, name: str, aliases: Iterable[str], arrived: Callable[[], None]) -> Iterator[QueuedEnable]:
        """Queue *name*, ending its own :meth:`arriving` in the same step, then wait (bounded) for the installs still arriving: a rebuild started now would hold
        them all, the ones that need no rebuild included, and then be repeated for the rest."""
        entry = QueuedEnable(name, aliases)
        with self._changed:
            self._waiting.append(entry)
            arrived()
        try:
            with self._changed:
                self._changed.wait_for(lambda: not self._arriving, timeout=_GATHER_SECONDS)
            yield entry
        finally:
            with self._changed:
                if entry in self._waiting:
                    self._waiting.remove(entry)

    def take(self, own: QueuedEnable) -> list[QueuedEnable]:
        """*own*, then every other waiting enable."""
        with self._changed:
            taken = [own, *(entry for entry in self._waiting if entry is not own)]
            self._waiting.clear()
        return taken


_ENABLE_QUEUES: dict[str, EnableQueue] = {}
_ENABLE_QUEUES_GUARD = threading.Lock()


def enable_queue() -> EnableQueue:
    """The active Hermes home's queue."""
    from hermes_constants import hermes_home_key

    with _ENABLE_QUEUES_GUARD:
        return _ENABLE_QUEUES.setdefault(hermes_home_key(), EnableQueue())
