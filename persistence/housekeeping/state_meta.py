"""Core-owned key/value bookkeeping contract.

The production store keeps a small ``state_meta`` table of core-owned bookkeeping keys: scheduler and repair gates (``cli.py`` startup repairs, the kanban retag gate), per-session goal, loop, and heartbeat state (``hermes_cli/goals/``, ``hermes_cli/loops.py``, ``hermes_cli/heartbeat.py``), and storage-version stamps. Callers reach those keys through ``StateMetaRepository``, a typed, scope-aware single- and fixed-multi-get and set interface.

Scope of the promise: this is a store for keys the CORE OWNS, addressed by literal string, scope-isolated like every other capability. It is NOT a plugin escape hatch and NOT a generic query surface: there is no enumeration of the whole table, no typed values, no expiry, and no general transactional composition with other capabilities (the retag verb that gates itself on a meta key owns that atomicity inside ``SessionRepository.retag_worker_sessions``). A plugin needing durable state uses its own storage; a new core key is a code change in the owning module, never a runtime registration.

Prefix listing (caller ``hermes_cli/loops.py`` reading the ``loop:`` rows): ``list_prefix`` is the ONE bounded read the family admits, because the /loop registry stores one core-owned key per session under a fixed prefix and must find them all without knowing the session ids. It is a read over a caller-named literal prefix, never an enumeration: the prefix is required (empty is a ``ValueError``, so the no-enumeration rule is "a prefix is required"), and in matching wildcard characters in it are literal (``%`` and ``_`` never match anything but themselves) and ASCII letters match either case (``loop:`` also reads ``LOOP:x``), every other character only itself. Entries come back as records in the order the keys were first stored (``set`` on a stored key keeps its place); an unknown prefix reads an empty tuple.

Outcome semantics: ``get`` of an unknown key is the typed ``None`` return (never ``NotFound``); ``set`` is an upsert, so the second write of a key overwrites and the read sees the latest value. Values are opaque strings; the repository never parses them. Keys must be non-empty (``ValueError`` at the boundary, an input-shape violation per the persistence records' convention): no caller writes one, and admitting it would make the empty key a hidden singleton.


Error taxonomy: a store failure surfaces as the store errors (``TransientStoreError`` / ``PermanentStoreError`` / ``StoreUnavailable``); on a read-only assembly ``set`` refuses typed through the same boundary with ``PermanentStoreError`` (a read-only attach never accepts the write on retry; the SQLite adapter translates the attach's ``sqlite3.OperationalError``) while ``get`` keeps working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, runtime_checkable


__all__ = ["StateMetaEntry", "StateMetaRepository"]


@dataclass(frozen=True, slots=True)
class StateMetaEntry:
    """One stored key/value pair as ``list_prefix`` returns it."""

    key: str
    value: str


@runtime_checkable
class StateMetaRepository(Protocol):
    """Core-owned bookkeeping keys per scope; see the module docstring for what this is not."""

    def get(self, key: str) -> Optional[str]:
        """The stored value for ``key`` in this scope, or ``None`` when the key was never set. Empty ``key`` raises ``ValueError`` before any store access."""
        ...

    def get_many(self, keys: tuple[str, ...]) -> tuple[Optional[str], ...]:
        """Read a fixed key set in one committed statement, returning values in request order. Unknown keys are ``None``; duplicate keys repeat their value. Empty input and empty keys raise ``ValueError``. This is a pure multi-get, not a general transaction API."""
        ...

    def set(self, key: str, value: str, *, patience_s: Optional[float] = None,
            on_rolled_back: Optional[Callable[[], None]] = None,
            on_attempt_settled: Optional[Callable[[bool], None]] = None) -> None:
        """Upsert ``key`` to ``value`` in this scope: a first write creates, a later write overwrites, and a following ``get`` reads the latest value. ``patience_s`` bounds the wait for a busy store (exhausted: ``StoreContention``, nothing written); ``None`` is the store's default. Empty ``key`` raises ``ValueError`` before any store access; a read-only assembly refuses with a typed store error and writes nothing.

        ``on_rolled_back``, when supplied, runs only for an attempt that CERTAINLY stored nothing
        (its transaction was still open when it failed, and rolled back). It is the store's proof of
        a noncommit, so a caller that must tell a refused write from a committed one can act on it;
        it does not run for a successful write, nor for a failure whose settlement is unknown. The
        store's default is to know nothing: a raised error alone never proves a noncommit.
        """
        ...

    def replace(self, key: str, expected: str, value: str, *,
                on_rolled_back: Optional[Callable[[], None]] = None,
                on_attempt_settled: Optional[Callable[[bool], None]] = None) -> bool:
        """Compare-and-set: write ``value`` only when ``key`` still holds exactly ``expected``; ``True`` when it wrote,
        ``False`` (nothing written) when the key holds anything else or was never set. The check and the write are one
        store operation, so a writer that read ``expected`` loses cleanly to any write made since. Empty ``key`` raises
        ``ValueError`` before any store access; a read-only assembly refuses with a typed store error.

        ``False`` is itself a certain noncommit, as is ``on_rolled_back`` firing; a raised error
        alone is not.
        """
        ...

    def create_if_absent(self, key: str, value: str, *,
                         on_rolled_back: Optional[Callable[[], None]] = None,
                         on_attempt_settled: Optional[Callable[[bool], None]] = None) -> bool:
        """Write ``value`` only while ``key`` was never set; ``True`` when it wrote, ``False`` when a
        row already exists. The absence check and the insert are ONE store operation, so a caller
        promoting a memory-only state can never overwrite a goal another writer created meanwhile —
        the loss a read-then-write sequence would allow. Empty ``key`` raises ``ValueError`` before
        any store access; a read-only assembly refuses with a typed store error.

        ``False`` is a certain noncommit; a raised error alone is not. ``on_rolled_back`` and
        ``on_attempt_settled`` carry the signals ``set`` documents.
        """
        ...

    def set_at_admission_boundary(self, key: str, encode: Callable[[int], str], *, expected: str | None = None,
                                  on_rolled_back: Optional[Callable[[], None]] = None,
                                  on_attempt_settled: Optional[Callable[[bool], None]] = None) -> bool:
        """Atomically store encode(highest admission sequence), optionally only over expected.

        Later admissions have strictly greater sequences. The encoder must be safe to retry
        and must not perform I/O. A failed comparison writes nothing and returns False;
        ``on_rolled_back`` carries the same certain-noncommit signal ``set`` documents.
        """
        ...

    def list_prefix(self, prefix: str) -> tuple[StateMetaEntry, ...]:
        """Every key in this scope that starts with ``prefix`` (wildcard characters are literal; ASCII letters match either case, every other character only itself), with its value, in the order the keys were first stored (``set`` on a stored key keeps its place); an unmatched prefix reads an empty tuple. Empty ``prefix`` raises ``ValueError`` before any store access: this is a bounded read, never an enumeration. Read-only assemblies serve this read."""
        ...
