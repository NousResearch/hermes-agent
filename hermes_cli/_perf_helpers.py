"""Shared lightweight caching and fast-path helpers for Hermes CLI / Web routers."""

from __future__ import annotations

import copy
import stat
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional


def fast_git_branch(cwd: str) -> Optional[str]:
    """Read the current git branch directly from ``.git/HEAD`` (~0.05 ms vs ~16 ms ``git`` spawn).

    Returns ``None`` if the directory layout is unusual so the caller falls back to ``git``.
    """
    try:
        cur = Path(cwd).resolve()
    except OSError:
        return None
    for _ in range(32):
        dot_git = cur / ".git"
        if dot_git.is_dir():
            head_path = dot_git / "HEAD"
        elif dot_git.is_file():
            try:
                first = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            except (OSError, IndexError, ValueError):
                return None
            if not first.startswith("gitdir:"):
                return None
            gitdir = Path(first[7:].strip())
            if not gitdir.is_absolute():
                gitdir = (cur / gitdir).resolve()
            head_path = gitdir / "HEAD"
        else:
            parent = cur.parent
            if parent == cur:
                return ""
            cur = parent
            continue
        try:
            head_line = head_path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
        except (OSError, IndexError, ValueError):
            return None
        if head_line.startswith("ref: refs/heads/"):
            return head_line[len("ref: refs/heads/"):]
        return ""
    return None


def read_timeout_config(read_raw_config_fn: Callable[[], dict]) -> dict:
    """Use read-only config caching unless ``read_raw_config`` was monkeypatched."""
    from hermes_cli import config as _cfg_mod
    from hermes_cli import gateway_service_writes

    reader = (
        _cfg_mod.read_raw_config_readonly
        if read_raw_config_fn is _cfg_mod.read_raw_config
        else read_raw_config_fn
    )
    return gateway_service_writes.timeout_config(reader)


_ALIAS_MAP_CACHE_TTL_S = 5.0
_alias_map_cache_lock = threading.Lock()
_alias_map_cache: Optional[tuple[float, tuple[str, int, int], dict[str, str]]] = None


def cached_alias_map(wrapper_dir: Path, compute_fn: Callable[[], dict[str, str]]) -> dict[str, str]:
    global _alias_map_cache
    try:
        dir_st = wrapper_dir.stat()
    except OSError:
        return {}
    if not stat.S_ISDIR(dir_st.st_mode):
        return {}
    cache_key = (str(wrapper_dir), dir_st.st_mtime_ns, dir_st.st_size)
    now = time.monotonic()
    with _alias_map_cache_lock:
        cached = _alias_map_cache
        if cached is not None and cached[1] == cache_key and (now - cached[0]) < _ALIAS_MAP_CACHE_TTL_S:
            return dict(cached[2])
    result = compute_fn()
    with _alias_map_cache_lock:
        _alias_map_cache = (time.monotonic(), cache_key, dict(result))
    return result


def same_path_cached(left: Path, right: Path) -> bool:
    if left == right:
        return True
    from hermes_cli.secret_snapshot import _RESOLVED_PATH_BATCH

    batch = _RESOLVED_PATH_BATCH.get()
    if batch is not None:
        lk = str(left)
        lres = batch.get(lk)
        if lres is None:
            lres = batch[lk] = left.resolve(strict=False)
        rk = str(right)
        rres = batch.get(rk)
        if rres is None:
            rres = batch[rk] = right.resolve(strict=False)
        return lres == rres
    return left.resolve(strict=False) == right.resolve(strict=False)


def load_auth_store_cached(auth_file: Path, loader: Callable[[Path], dict[str, Any]]) -> dict[str, Any]:
    from hermes_cli.secret_snapshot import _AUTH_STORE_BATCH

    auth_batch = _AUTH_STORE_BATCH.get()
    if auth_batch is None:
        return loader(auth_file)
    auth_key = str(auth_file)
    cached = auth_batch.get(auth_key)
    if cached is not None:
        return cached
    res = loader(auth_file)
    auth_batch[auth_key] = res
    return res


def note_env_policy_batched(home: Path, load_env_fn: Callable[[], Any]) -> None:
    from hermes_cli.secret_snapshot import _ENV_POLICY_NOTED_BATCH

    noted = _ENV_POLICY_NOTED_BATCH.get()
    if noted is None:
        load_env_fn()
        return
    hkey = str(home)
    if hkey not in noted:
        load_env_fn()
        noted.add(hkey)


def get_config_batch_hit(
    fast_key: str, fail_closed: bool, backup: bool, want_deepcopy: bool
) -> tuple[Optional[dict], Optional[tuple], Optional[dict[str, Any]]]:
    from hermes_cli.secret_snapshot import _CONFIG_LOAD_BATCH

    cfg_batch = _CONFIG_LOAD_BATCH.get()
    if cfg_batch is None:
        return None, None, None
    bkey = (fast_key, fail_closed, backup)
    b_hit = cfg_batch.get(bkey)
    if b_hit is not None:
        return cfg_batch, bkey, copy.deepcopy(b_hit) if want_deepcopy else b_hit
    return cfg_batch, bkey, None


def try_fast_config_hit(
    fast_path: Path,
    ignored: bool,
    fail_closed: bool,
    backup: bool,
    want_deepcopy: bool,
    cache_dict: dict,
    sig_fn: Callable[..., tuple],
    usable_fn: Callable[..., Optional[dict[str, Any]]],
) -> Optional[dict[str, Any]]:
    fast_key = f"{fast_path}\0ignored" if ignored else str(fast_path)
    cfg_batch, cfg_batch_key, b_hit = get_config_batch_hit(fast_key, fail_closed, backup, want_deepcopy)
    if b_hit is not None:
        return b_hit
    if fast_key in cache_dict:
        _, fast_sig = sig_fn(fast_path, ignore_user=ignored)
        if (hit := usable_fn(fast_key, fast_sig, fail_closed)) is not None:
            if cfg_batch is not None and cfg_batch_key is not None:
                cfg_batch[cfg_batch_key] = hit
            return copy.deepcopy(hit) if want_deepcopy else hit
    return None


def load_config_for_batch_read() -> dict[str, Any]:
    """Read-only config access skipping deepcopy inside ``secret_snapshot_batch()``."""
    from hermes_cli import config as _cfg_mod
    from hermes_cli.secret_snapshot import _CONFIG_LOAD_BATCH

    if _cfg_mod.load_config is _cfg_mod._DEFAULT_LOAD_CONFIG and _CONFIG_LOAD_BATCH.get() is not None:
        return _cfg_mod.load_config_readonly()
    return _cfg_mod.load_config()


def auth_store_batch_get(auth_file: Path) -> Optional[dict[str, Any]]:
    from hermes_cli.secret_snapshot import _AUTH_STORE_BATCH

    batch = _AUTH_STORE_BATCH.get()
    return batch.get(str(auth_file)) if batch is not None else None


def auth_store_batch_put(auth_file: Path, value: dict[str, Any]) -> dict[str, Any]:
    from hermes_cli.secret_snapshot import _AUTH_STORE_BATCH

    batch = _AUTH_STORE_BATCH.get()
    if batch is not None:
        batch[str(auth_file)] = value
    return value
