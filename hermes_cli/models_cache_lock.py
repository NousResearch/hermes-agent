"""In-process and cross-process coordination for the model catalog cache.

Parallel prefetch workers, SWR refresh threads and other Hermes processes (dashboard, desktop,
CLI) all rewrite the one cache file; each write must re-read it under this lock or a slow writer
puts back the snapshot it loaded before its fetch, dropping rows written meanwhile. Refresh jobs
are deduplicated per profile and cache key so nonblocking picker reads do not fan out requests.
"""

import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_thread_lock = threading.Lock()
_holder = threading.local()
_refresh_inflight: set = set()
_refresh_retry_after: dict[Any, float] = {}
_refresh_lock = threading.Lock()
_REFRESH_RETRY_AFTER_MAX = 256


@contextmanager
def provider_models_cache_lock(path: Path):
    from hermes_cli.auth import _file_lock
    with _thread_lock, _file_lock(path.with_name(path.name + ".lock"), _holder, 10.0,
                                  f"Timed out waiting for the provider models cache lock ({path})"):
        yield


def write_under_cache_lock(path: Path, write: Callable[[], None]) -> None:
    """Run ``write`` (re-read, set one row, save) under the thread + cross-process lock.

    The file is a cache: an unwritable home or a wedged lock skips the write instead of failing
    the model listing that triggered it."""
    try:
        with provider_models_cache_lock(path):
            write()
    except (OSError, TimeoutError):
        logger.debug("provider models cache write skipped (%s)", path, exc_info=True)


def spawn_cache_refresh(
    cache_key: str,
    refresh: Callable[[], dict | None],
    store: Callable[[str, dict], None],
    *,
    thread_factory: Callable[..., Any],
    failure_backoff_seconds: float = 0.0,
    thread_name: str,
) -> None:
    """Run one profile-scoped cache refresh in the background and store its result."""
    from hermes_constants import get_hermes_home_override, hermes_home_key

    inflight_key = cache_key if get_hermes_home_override() is None else (hermes_home_key(), cache_key)
    now = time.monotonic()
    with _refresh_lock:
        if inflight_key in _refresh_inflight:
            return
        if _refresh_retry_after.get(inflight_key, 0.0) > now:
            return
        _refresh_retry_after.pop(inflight_key, None)
        _refresh_inflight.add(inflight_key)

    def _run() -> None:
        stored = False
        try:
            entry = refresh()
            if entry:
                store(cache_key, entry)
                stored = True
        except Exception:
            logger.debug("model catalog refresh failed for %s", cache_key, exc_info=True)
        finally:
            with _refresh_lock:
                _refresh_inflight.discard(inflight_key)
                if failure_backoff_seconds > 0:
                    if stored:
                        _refresh_retry_after.pop(inflight_key, None)
                    else:
                        if len(_refresh_retry_after) >= _REFRESH_RETRY_AFTER_MAX:
                            oldest = min(_refresh_retry_after, key=_refresh_retry_after.get)
                            _refresh_retry_after.pop(oldest, None)
                        _refresh_retry_after[inflight_key] = (
                            time.monotonic() + failure_backoff_seconds
                        )

    thread_factory(_run, name=thread_name).start()
