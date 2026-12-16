"""Behaviour shared by both plugins-nest-catalog-record variants (identical offline; see since_0_23_5)."""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib.writers import jsonfiles
from hermes_upgrade.passes.plugin_receipts_memory import KEY, State, migrated, owed_keys, read_sidecar

__all__: list[str] = []


# Original: the release's Path splits keys on backslashes only on Windows.
def _windows(state_or_none: State | None) -> bool:
    return state_or_none is not None and state_or_none.machine.family == "win32"


# Original: pending is the read-only form of run's decision.
def pending(work: HomeView, state: State | None = None) -> bool:
    sidecar = read_sidecar(work)
    if sidecar.kind in ("undecodable", "unsupported"):
        return True
    return sidecar.kind == "ok" and bool(owed_keys(work, sidecar.metadata or {}, windows=_windows(state)))


# Changes in detail: one write for every reachable record (v0.21.6 hermes_cli/plugins_cmd_git.py:73-88
# `_update_install_record` re-reads the sidecar and rewrites it whole per record, so the last write
# equals this one); no lock file (`plugins/.install-metadata.json.lock`, created by hermes_cli/auth.py:
# 678-691 on first locking) and no write through a symlinked sidecar (declared deviations).
# Copied from hermes-agent v0.21.6 hermes_cli/plugins_cmd_git.py:51-55; changes: see the lines above.
def run(work: HomeView, state: State) -> None:
    sidecar = read_sidecar(work)
    if sidecar.kind == "undecodable":
        # UnicodeDecodeError is neither OSError nor JSONDecodeError: it escapes `_read_install_metadata`
        # (v0.21.6 hermes_cli/plugins_cmd_git.py:42-45) and `_install_record` (catches only
        # PluginOperationError, v0.21.6 hermes_cli/plugins_cmd_catalog.py:97-100).
        state.stop("plugin-receipts", f"{KEY}: not UTF-8; every catalog lookup of the release fails on it.")
    if sidecar.kind == "unsupported":
        state.stop("plugin-receipts", f"{KEY}: not a regular file; left as it is.")
    if sidecar.kind != "ok" or sidecar.metadata is None:
        return
    keys = owed_keys(work, sidecar.metadata, windows=_windows(state))
    if not keys:
        return
    if sidecar.link:
        state.stop("plugin-receipts", f"{KEY}: symlinked sidecar with flat catalog records left as it is.")
    metadata = dict(sidecar.metadata)
    for key in keys:
        metadata[key] = migrated(metadata[key])
    old = work.info(KEY)
    image = jsonfiles.plugin_metadata(
        state.target,
        metadata,
        platform=state.machine.platform,
        old=old.mode if old is not None else None,
        umask=state.machine.umask,
    )
    work.write_bytes(KEY, image.data)
    if image.mode is not None:
        work.chmod(KEY, image.mode)
