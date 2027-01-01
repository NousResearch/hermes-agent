"""A profile's ``approvals.mode`` on canonical ``session.info``, pushed to its open chats when it moves.

The mode is a profile setting with many writers: a settings save, ``config.set``, ``/approvals``,
``hermes config set``, a hand edit of ``config.yaml``. Most of them run in another process, so the
config layer is the only shared signal: the change watcher polls each served profile's config
signature, re-reads the mode only when the signature moved, and re-publishes ``session.info`` only
when the mode itself changed. The owner's own write publishes at once and records the mode here, so
the watcher does not publish it a second time.

A chat's own ``/yolo`` rides the same frame: ``session_yolo`` is what it reports, and a toggle
re-publishes that one chat.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_lock = threading.Lock()
# Profile home -> (config signature the mode was read at, that mode). The signature is ``_UNREAD``
# when the mode was recorded without one (the owner's own write): the next poll reads it again.
_UNREAD = object()
_seen: dict[str, tuple[object, str]] = {}


def profile_approval_mode(authority) -> str:
    """``manual`` / ``smart`` / ``off``: the profile's own ``approvals.mode`` (managed overlay
    included), read under the owning profile's scope. A hosted-room turn's policy is not the
    profile's setting, so it never shows here."""
    from approval.context import _get_approval_config, _normalize_approval_mode
    from gateway.session_authorities import owner_scope
    with owner_scope(authority):
        return _normalize_approval_mode(_get_approval_config().get('mode', 'manual'))


def note_approval_mode(authority, mode: str) -> None:
    """The owner wrote *mode* and publishes it itself: the next poll must not repeat it."""
    with _lock:
        _seen[str(authority.profile_id)] = (_UNREAD, mode)


def publish_approval_mode(authority) -> None:
    """Re-publish ``session.info`` to every attached chat of *authority*'s profile. Owner loop.

    The whole publish runs in the owning profile's scope: the watcher queues it as a bare loop
    callback, and a session whose agent is not built yet reads its model route from config."""
    _repaint(authority, list(authority.sessions.items()))


def _repaint(authority, sessions) -> None:
    from gateway.session_authorities import owner_scope
    from gateway.session_contract import SessionRef
    from gateway.session_local import publish_local_session_info
    with owner_scope(authority):
        for session_id, live in sessions:
            if not live.subscribers:  # a later attach reads the current mode in its snapshot
                continue
            try:
                publish_local_session_info(authority, SessionRef(authority.profile_id, session_id), live=live)
            except Exception:  # health: allow BLE001 -- one session's failed repaint must not skip the profile's others
                logger.warning('Approval mode repaint failed for %s', session_id, exc_info=True)


def session_yolo(runner, route, policy) -> bool:
    """Whether *route*'s next turn bypasses approvals: its stored ``/yolo``, else its ``--yolo`` launch,
    by the precedence turn preparation arms them with."""
    from approval.yolo import gateway_yolo_enabled
    store = getattr(runner, 'session_store', None)
    entry = store.lookup_by_session_key(route) if store is not None else None
    return gateway_yolo_enabled(route, getattr(entry, 'yolo', None), launch=bool(policy is not None and policy.yolo))


def publish_session_yolo(runner, route) -> None:
    """``/yolo`` changed on *route*: every window showing that chat repaints. Off the loop."""
    from gateway.session_authorities import serving_authorities
    for authority in serving_authorities(runner):
        shown = [(sid, live) for sid, live in list(authority.sessions.items()) if live.route == route]
        if shown:
            _repaint(authority, shown)


def _managed_config_signature():
    """The administrator's config lies over every profile's own; None while there is none."""
    from hermes_cli.managed_scope import get_managed_dir
    from utils import file_cache_version
    folder = get_managed_dir()
    try:
        return None if folder is None else file_cache_version(folder / 'config.yaml')
    except OSError:
        return None


def poll_approval_modes(runner) -> None:
    """One change-watcher pass (its thread): for each served profile, one config signature read (its own
    and the administrator's); the mode is read only when that moved, and published only when the mode
    changed. First sight seeds. A seeded profile with no viewer is not read: a repaint would reach
    nobody, and a later attach reads the current mode in its snapshot."""
    from gateway.session_authorities import has_viewer, serving_authorities
    from hermes_cli.config_backend import config_cache_version_or_none
    managed = _managed_config_signature()
    served = set()
    for authority in serving_authorities(runner):
        key = str(authority.profile_id)
        served.add(key)
        try:
            with _lock:
                if key in _seen and not has_viewer(authority):
                    continue
            signature = (config_cache_version_or_none(Path(key) / 'config.yaml'), managed)
            with _lock:
                seen = _seen.get(key)
            if seen is not None and seen[0] == signature:
                continue
            mode = profile_approval_mode(authority)
            with _lock:
                seen = _seen.get(key)
                _seen[key] = (signature, mode)
            if seen is None or seen[1] == mode:
                continue
            loop = getattr(authority, '_loop', None) or getattr(runner, '_gateway_loop', None)
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(publish_approval_mode, authority)
        except Exception:  # health: allow BLE001 -- one profile's unreadable config must not blind the others
            logger.debug('Approval mode poll failed for %s', key, exc_info=True)
    with _lock:
        for key in set(_seen) - served:
            del _seen[key]
