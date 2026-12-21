"""``command_allowlist`` keys this process wrote but has not verified: no read of the file honours them.

A ``require_written`` save (``gate.save_permanent_allowlist``) marks the keys it is about to write as
*pending* and clears them once the re-read holds every one. When the save fails after the write may
have landed (the re-read failed, held only some keys, or the rollback could not be confirmed), the
keys still on disk, or possibly on disk, move to *stale*: they stay hidden until a later save verifies
them (a retry, or a live Always for the key) or a confirmed read shows them gone. A key the operator
adds by hand after that is honoured again.

Markers are keyed by the identity of the config file (``hermes_home_key()``, the resolved home), not by
the governing-set bucket: the launch profile reached unscoped and the same home bound explicitly read
one file. Every change happens under ``gate._lock``; callers pass the state they read under it.
"""
import itertools

from hermes_constants import hermes_home_key

pending: dict[str, set] = {}  # file identity -> keys an in-flight save wrote, not yet re-read
stale: dict[str, dict[str, int]] = {}  # file identity -> {key: stamp} a failed save may have left on disk
_stamps = itertools.count(1)


class FallbackAllowlist(set):
    """An allowlist read from a fail-open fallback (``FailedConfigRead``): it governs ordinary checks as
    before, but it is not the file, so it never confirms that a stale key is gone."""


def file_key() -> str:
    """Identity of the ``config.yaml`` the active profile reads, whichever scope reached it."""
    return hermes_home_key()


def hidden(ident: str) -> set:
    return pending.get(ident, set()) | set(stale.get(ident, ()))


def snapshot(ident: str) -> tuple[set, dict]:
    """Markers as a read starts, for :func:`visible`'s *since*."""
    return set(pending.get(ident, ())), dict(stale.get(ident, {}))


def visible(ident: str, on_disk: set, since: tuple[set, dict] | None = None) -> set:
    """*on_disk* without every key hidden now, or (*since*) when the read began. A read of the file
    itself (not a :class:`FallbackAllowlist`) that lacks a stale key confirms it gone and retires it,
    but only a key marked by the same failure for the whole read and pending at neither end: a read
    that may predate that failure's write proves nothing."""
    since_pending, since_stale = since if since is not None else (pending.get(ident, set()), stale.get(ident, {}))
    now_pending, now_stale = pending.get(ident, set()), stale.get(ident, {})
    if not isinstance(on_disk, FallbackAllowlist):
        for key in [k for k, stamp in now_stale.items() if since_stale.get(k) == stamp and k not in on_disk
                    and k not in now_pending and k not in since_pending]:
            del now_stale[key]
    return set(on_disk) - now_pending - set(now_stale) - since_pending - set(since_stale)


def reloaded(ident: str, read: set, since: tuple[set, dict], baseline: set) -> set:
    """What a bulk reload that read *read* may publish: :func:`visible`, plus a key hidden as the read began
    whose save settled during it only if that save published it (*baseline*) and the read holds it."""
    settled = (since[0] | set(since[1])) - hidden(ident)
    return visible(ident, read, since) | (settled & read & baseline)


def mark_pending(ident: str, keys: set) -> None:
    pending.setdefault(ident, set()).update(keys)


def verified(ident: str, keys: set) -> None:
    """A read of the file holds *keys* as this process meant them: stop hiding them."""
    pending.get(ident, set()).difference_update(keys)
    for key in keys:
        stale.get(ident, {}).pop(key, None)


def settle(ident: str, keys: set, present: set | None) -> None:
    """A save that wrote *keys* ends unverified: *present* (None: unknown, the read failed) stay hidden as
    stale, under a new stamp, and the save's pending marks end."""
    pending.get(ident, set()).difference_update(keys)
    left = keys if present is None else keys & present
    if left:
        stamp = next(_stamps)
        stale.setdefault(ident, {}).update(dict.fromkeys(left, stamp))
