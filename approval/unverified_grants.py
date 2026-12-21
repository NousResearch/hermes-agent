"""``command_allowlist`` keys this process wrote but has not verified: no read of the file honours them.

A ``require_written`` save (``gate.save_permanent_allowlist``) marks the keys it is about to write as
*pending* and clears them once the re-read holds every one. When the save fails after the write may
have landed (the re-read failed, held only some keys, or the rollback could not be confirmed), the
keys still on disk, or possibly on disk, move to *stale*: they stay hidden until a later save verifies
them (a retry, or a live Always for the key) or a confirmed read shows them gone. A key the operator
adds by hand after that is honoured again.

Markers are keyed by the identity of the config file (``hermes_home_key()``, the resolved home), not by
the governing-set bucket: the launch profile reached unscoped and the same home bound explicitly read
one file. Every change happens under ``gate._lock``; callers pass the state they read under it. Every
mark, verification and settlement (always under ``gate._allowlist_write_lock``, a save's) advances the
file's :data:`generation`, so a read that spans any of them is detectably not a settled view.
"""
import itertools

from hermes_constants import hermes_home_key

pending: dict[str, set] = {}  # file identity -> keys an in-flight save wrote, not yet re-read
stale: dict[str, dict[str, int]] = {}  # file identity -> {key: stamp} a failed save may have left on disk
generation: dict[str, int] = {}  # file identity -> count of marker changes a save made
_stamps = itertools.count(1)


class UnconfirmedAllowlist(set):
    """An allowlist read that is not the file's authoritative list of keys: it governs ordinary checks as
    before, but it never confirms that a stale key is gone, nor what a failed save left on disk."""


class FallbackAllowlist(UnconfirmedAllowlist):
    """Read from a fail-open fallback (``FailedConfigRead``): not the file."""


class MalformedAllowlist(UnconfirmedAllowlist):
    """A ``command_allowlist`` value that is not a list of strings: read as empty, yet a key may still be in it."""


def file_key() -> str:
    """Identity of the ``config.yaml`` the active profile reads, whichever scope reached it."""
    return hermes_home_key()


def hidden(ident: str) -> set:
    return pending.get(ident, set()) | set(stale.get(ident, ()))


def snapshot(ident: str) -> tuple[set, dict, int]:
    """Markers (and :data:`generation`) as a read starts, for :func:`visible`'s *since* and :func:`unchanged`."""
    return set(pending.get(ident, ())), dict(stale.get(ident, {})), generation.get(ident, 0)


def unchanged(ident: str, since: tuple[set, dict, int]) -> bool:
    """No save marked, verified or settled a key since *since*: a read in between saw no marker's lifetime
    begin or end, so hiding what was hidden at either end is enough."""
    return generation.get(ident, 0) == since[2]


def _changed(ident: str) -> None:
    generation[ident] = generation.get(ident, 0) + 1


def visible(ident: str, on_disk: set, since: tuple[set, dict, int] | None = None) -> set:
    """*on_disk* without every key hidden now, or (*since*) when the read began. A read of the file
    itself (not an :class:`UnconfirmedAllowlist`) that lacks a stale key confirms it gone and retires it,
    but only a key marked by the same failure for the whole read and pending at neither end: a read
    that may predate that failure's write proves nothing."""
    since_pending, since_stale = since[:2] if since is not None else (pending.get(ident, set()), stale.get(ident, {}))
    now_pending, now_stale = pending.get(ident, set()), stale.get(ident, {})
    if not isinstance(on_disk, UnconfirmedAllowlist):
        for key in [k for k, stamp in now_stale.items() if since_stale.get(k) == stamp and k not in on_disk
                    and k not in now_pending and k not in since_pending]:
            del now_stale[key]
    return set(on_disk) - now_pending - set(now_stale) - since_pending - set(since_stale)


def reload(ident: str, read, lock, write_lock, publish, *, settled: bool = False):
    """``publish(keys)`` under *lock* for what a bulk reload may install: *read()* (taken outside *lock*, so
    checks keep running) minus what was hidden as it began or is now. A read spanning any mark, verification
    or settlement may hold a write whose whole unverified life fell inside it, invisible at both ends: it
    proves nothing, and is redone under *write_lock* (``gate._allowlist_write_lock``), where no save runs."""
    with lock:
        since = snapshot(ident)
    got = read()
    with lock:
        if settled or unchanged(ident, since):
            return publish(visible(ident, got, since))
    with write_lock:
        return reload(ident, read, lock, write_lock, publish, settled=True)


def mark_pending(ident: str, keys: set) -> None:
    if keys:
        _changed(ident)
        pending.setdefault(ident, set()).update(keys)


def verified(ident: str, keys: set) -> None:
    """A read of the file holds *keys* as this process meant them: stop hiding them."""
    if keys & hidden(ident):
        _changed(ident)
    pending.get(ident, set()).difference_update(keys)
    for key in keys:
        stale.get(ident, {}).pop(key, None)


def settle(ident: str, keys: set, present: set | None) -> None:
    """A save that wrote *keys* ends unverified: *present* stay hidden as stale, under a new stamp (all of
    them when it is None, the read failed, or an :class:`UnconfirmedAllowlist`), and the save's pending
    marks end."""
    if keys:
        _changed(ident)
    pending.get(ident, set()).difference_update(keys)
    left = keys if present is None or isinstance(present, UnconfirmedAllowlist) else keys & present
    if left:
        stamp = next(_stamps)
        stale.setdefault(ident, {}).update(dict.fromkeys(left, stamp))
