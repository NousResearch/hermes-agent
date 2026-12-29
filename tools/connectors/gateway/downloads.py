"""Bounded file delivery. An explicit directory is published only after every entry verifies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import hashlib
import os
import re
import secrets
import shutil
import threading
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from terminal_backends.workspace_paths import _terminal_env_type_for_task
from agent import file_safety
from agent.memory_provider import ctx_bound
from hermes_constants import CONNECTOR_DOWNLOADS_SUBDIR, get_hermes_home, mkdir_under_hermes_home
from tools.connectors.gateway import wire
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.gateway.file_paths import Location, check_tree_paths, require_target
from tools.connectors.gateway.file_storage import require_storage

DOWNLOAD_MAX_BYTES = 50 * 1024 * 1024
_MAX_TOTAL = 200 * 1024 * 1024
_MAX_FILES = 20
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# Search access is all a folder on the way needs, as when it is named in a path (O_PATH is Linux's spelling).
_FOLDER = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY)) | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW
# A terminal sandbox can rename and relink the entries of a folder it shares while files are saved there, so the
# folder is opened once and its entries are named relative to that descriptor: no path is looked up twice.
# Windows has no descriptor-relative calls; there an open folder is its path and entries keep their full paths.
_PINNED = os.name != "nt"


@dataclass(frozen=True)
class Destination:
    folder: Location
    mode: wire.FileMode


def _automatic_folder() -> Path:
    folder = mkdir_under_hermes_home(get_hermes_home() / CONNECTOR_DOWNLOADS_SUBDIR)
    cutoff = time.time() - 7 * 86400
    with os.scandir(folder) as entries:
        for entry in entries:
            if re.match(r"^\d{8}T\d{6}Z-", entry.name):
                with contextlib.suppress(OSError):
                    if entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < cutoff:
                        os.unlink(entry.path)
    return folder


def _filename(name: str) -> str:
    base = re.split(r"[\\/]", name)[-1]
    # Remote names arrive in whatever form the sender used (macOS sends NFD); the path gate below
    # admits NFC only, so compose before truncating and again after (a byte cut can strand a mark).
    base = unicodedata.normalize("NFC", base)
    safe = re.sub(r'[\x00-\x1f\x7f<>:"|?*]', '_', base).strip().strip('.') or 'file'
    return unicodedata.normalize("NFC", safe.encode()[:180].decode(errors="ignore"))


class _DownloadBudget:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    def consume(self, n: int) -> None:
        with self._lock:
            self._used += n
            if self._used > self._limit:
                raise ToolGatewayError(f"file is larger than {self._limit // (1024 * 1024)} MiB", code="TOO_LARGE")


def _open_folder(parts, start=None, *, create: bool = False):
    """A folder reached one component at a time with no link followed. With *create* a missing one is made:
    the last private, those above it at the default mode, as ``Path.mkdir(0o700, parents=True)`` makes them."""
    if not _PINNED:
        path = Path(start or "", *parts)
        if create:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return str(path)
    parts = list(parts)
    fd = os.open(parts.pop(0), _FOLDER) if start is None else os.open(".", _FOLDER, dir_fd=start)
    try:
        for index, part in enumerate(parts):
            try:
                child = os.open(part, _FOLDER, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                with contextlib.suppress(FileExistsError):  # another pull made it in the meantime
                    os.mkdir(part, 0o700 if index == len(parts) - 1 else 0o777, dir_fd=fd)
                child = os.open(part, _FOLDER, dir_fd=fd)
            os.close(fd)
            fd = child
    except BaseException:
        os.close(fd)
        raise
    return fd


def _in(folder, name: str):
    """*name* inside an open folder, as the ``(path, dir_fd)`` pair the ``os`` calls take."""
    return (name, folder) if _PINNED else (os.path.join(folder, name), None)


def _close(folder) -> None:
    if _PINNED:
        os.close(folder)


def _fetch(
    client: ConnectorClient, item: wire.DeliveredFile, staging, name: str, max_bytes: int, deadline: float, *,
    storage_client=None, budget: _DownloadBudget | None = None, cancel: threading.Event | None = None,
) -> int:
    digest = hashlib.sha256()
    *folders, last = name.split("/")
    inner = _open_folder(folders, staging)
    try:
        path, fd = _in(inner, last)
        output = open(path, 'xb', opener=lambda p, flags: os.open(p, flags | _NOFOLLOW, 0o600, dir_fd=fd))
    finally:
        _close(inner)
    with output:
        def write(chunk: bytes) -> None:
            if budget is not None:
                budget.consume(len(chunk))
            digest.update(chunk)
            output.write(chunk)
        client.get_file(item.url, write, max_bytes=max_bytes, deadline=deadline,
                        storage_client=storage_client, cancel=cancel)
        size = output.tell()
    if (item.size is not None and item.size != size) or (item.sha256 and digest.hexdigest() != item.sha256):
        raise ToolGatewayError("Downloaded file did not match its manifest.", code="FILE_CHECKSUM_MISMATCH")
    return size


def _names(items: list[wire.DeliveredFile], directory: bool, automatic: bool) -> list[str]:
    if directory:
        if any(not item.path or item.sha256 is None or item.size is None for item in items):
            raise ToolGatewayError("Incomplete directory manifest.", code="DOWNLOAD_FAILED")
        paths = [unicodedata.normalize("NFC", item.path or "") for item in items]
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") if automatic else ""
        paths = [stamp + _filename(item.name) for item in items]
        if automatic:
            seen: set[str] = set()
            for index, name in enumerate(paths):
                path = Path(name)
                for suffix in range(len(paths)):
                    candidate = name if not suffix else f"{path.stem}-{suffix}{path.suffix}"
                    key = candidate.upper().lower()
                    if key not in seen:
                        seen.add(key)
                        paths[index] = candidate
                        break
    check_tree_paths(paths)
    return paths


def _summary(paths: list[str]) -> str:
    groups: dict[str, list[str]] = {}
    for name in paths:
        root, _, rest = name.partition("/")
        groups.setdefault(root, []).append(rest)
    lines = []
    for name, children in sorted(groups.items()):
        if not children[0]:
            lines.append(name)
        elif len(children) > 20:
            lines.append(f"{name}/ ({len(children)} files)")
        else:
            lines.append(name + "/")
            lines.extend("  " + child for child in sorted({re.sub('/.*', '/', c) for c in children}))
    return "\n".join(lines).encode()[:2048].decode(errors="ignore")


def _publish_file(staging, folder, name: str, automatic: bool) -> str:
    source, source_fd = _in(staging, name)
    for i in range(1000 if automatic else 1):
        target = name if not i else f"{Path(name).stem}-{i}{Path(name).suffix}"
        path, fd = _in(folder, target)
        try:
            os.link(source, path, src_dir_fd=source_fd, dst_dir_fd=fd, follow_symlinks=False)
            return target
        except FileExistsError:
            continue
    raise ToolGatewayError("Destination file already exists.", code="PULL_TARGET_NOT_EMPTY")


def _publish_attachments(staging, folder, names: list[str], automatic: bool) -> list[str]:
    published: dict[str, os.stat_result] = {}
    try:
        for name in names:
            original, fd = _in(staging, name)
            snapshot = os.stat(original, dir_fd=fd, follow_symlinks=False)
            published[_publish_file(staging, folder, name, automatic)] = snapshot
    except (OSError, ToolGatewayError):
        for target, snapshot in published.items():
            with contextlib.suppress(OSError):
                path, fd = _in(folder, target)
                current = os.stat(path, dir_fd=fd, follow_symlinks=False)
                if (os.path.samestat(snapshot, current) and current.st_size == snapshot.st_size
                        and current.st_mtime_ns == snapshot.st_mtime_ns):
                    os.unlink(path, dir_fd=fd)
        raise
    return list(published)


def _preflight(folder: Path, names: list[str], items: list[wire.DeliveredFile], automatic: bool) -> None:
    if not automatic:
        for name in names:
            target = str(folder / name)
            if os.path.lexists(target):
                raise ToolGatewayError("Destination file already exists.", code="PULL_TARGET_NOT_EMPTY")
            if file_safety.is_write_denied(target) or file_safety.is_write_approval_required(target):
                raise ToolGatewayError("Protected file in download.", code="PULL_TARGET_NOT_ALLOWED")
    for item in items:
        require_storage(item.url)
    if sum(i.size or 0 for i in items) > shutil.disk_usage(folder.parent).free:
        raise ToolGatewayError("Insufficient free space.", code="DOWNLOAD_FAILED")


def pull(client: ConnectorClient, items: list[wire.DeliveredFile], dest: Destination | None) -> dict:
    directory = dest is not None and dest.mode == "directory"
    if not items or len(items) > (wire.TREE_MAX_FILES if directory else _MAX_FILES):
        raise ToolGatewayError("Unexpected number of downloads.", code="TREE_TOO_LARGE")
    names = _names(items, directory, dest is None)
    folder = dest.folder.host if dest else _automatic_folder()
    if dest:
        require_target(dest.folder, directory=directory)
    parent = folder.parent if directory else folder
    # A chosen folder was just checked to hold no link; the automatic one may sit behind the user's own.
    opened = _open_folder((parent if dest else parent.resolve()).parts, create=True)
    try:
        return _pull_into(client, items, dest, folder, opened, names, directory)
    finally:
        _close(opened)


def _pull_into(client: ConnectorClient, items: list[wire.DeliveredFile], dest: Destination | None, folder: Path,
               opened, names: list[str], directory: bool) -> dict:
    _preflight(folder, names, items, dest is None)
    total = 0
    deadline = time.monotonic() + (3600 if directory else 180)
    limit = wire.TREE_MAX_BYTES if directory else _MAX_TOTAL
    single = wire.CONNECTOR_FILE_MAX_BYTES if dest else DOWNLOAD_MAX_BYTES
    tmp, tmp_fd = _in(opened, f".partial-{secrets.token_hex(4)}")
    os.mkdir(tmp, 0o700, dir_fd=tmp_fd)
    staging = None
    try:
        staging = _open_folder([os.path.basename(tmp)], opened)
        targets = list(zip(items, names, strict=True))
        for name in names:  # in manifest order, before the downloads start: folder modes do not depend on timing
            _close(_open_folder(name.split("/")[:-1], staging, create=True))
        budget = _DownloadBudget(limit)
        with client.storage_session() as storage_client:
            if len(targets) == 1:
                item, name = targets[0]
                total += _fetch(client, item, staging, name, min(single, limit), deadline,
                                storage_client=storage_client, budget=budget)
            else:
                cancel = threading.Event()
                with ThreadPoolExecutor(max_workers=min(8, len(targets)), thread_name_prefix="connector-download") as pool:
                    pending = [
                        pool.submit(ctx_bound(_fetch), client, item, staging, name, min(single, limit), deadline,
                                    storage_client=storage_client, budget=budget, cancel=cancel)
                        for item, name in targets
                    ]
                    try:
                        for future in as_completed(pending):
                            total += future.result()
                    except BaseException:
                        cancel.set()
                        for future in pending:
                            future.cancel()
                        raise
        if dest:
            require_target(dest.folder, directory=directory)
        parent = folder.parent if directory else folder
        if _PINNED and not os.path.samefile(parent, opened):
            raise ToolGatewayError("Destination changed during download.", code="DOWNLOAD_FAILED")
        if directory:
            target = _in(opened, folder.name)[0]
            os.replace(tmp, target, src_dir_fd=tmp_fd, dst_dir_fd=tmp_fd)
            # A rename takes the staging folder by name, so it moves whatever holds that name by then.
            if _PINNED and not os.path.samestat(os.stat(target, dir_fd=opened, follow_symlinks=False), os.fstat(staging)):
                raise ToolGatewayError("The downloaded folder was replaced before it was saved.", code="DOWNLOAD_FAILED")
        else:
            names = _publish_attachments(staging, opened, names, dest is None)
    finally:
        if staging is not None:
            _close(staging)
        shutil.rmtree(tmp, ignore_errors=True, dir_fd=tmp_fd)
    visible = dest.folder.visible if dest else str(folder)
    return {"pulled_to": visible, "files": len(names), "bytes": total, "tree": _summary(names),
            "paths": [] if directory else [str(Path(visible) / name) for name in names]}


def _replace(value: Any, saved: list[dict]) -> Any:
    if isinstance(value, list):
        return [_replace(child, saved) for child in value]
    if not isinstance(value, dict):
        return value
    index = value.get("hermes_file")
    if len(value) == 1 and type(index) is int and 0 <= index < len(saved):
        return saved[index]
    return {k: _replace(child, saved) for k, child in value.items()}


def save_outputs(client, result, dest: Destination | None, device, task: str):
    if not isinstance(result, dict) or result.get("error") is not None or "notice" in result:
        return result
    items: list[wire.DeliveredFile] = result.get("files", [])
    data = result.get("data")
    if not items:
        if dest:
            raise ToolGatewayError("The tool returned no downloadable files.", code="DOWNLOAD_FAILED")
        return {**result,"data": data}
    saved = [{"name": item.name, "mimetype": item.mimetype} for item in items]
    try:
        if device and dest:
            receipt = device({"operation":"pull", "path":dest.folder.visible, "mode":dest.mode,
                              "files":[item.model_dump(by_alias=True) for item in items]})
        elif device:
            raise ToolGatewayError("Specify pull_to on the connected computer.", code="PULL_TARGET_NOT_ALLOWED")
        else:
            if not dest:
                if _terminal_env_type_for_task(task) != "local":
                    raise ToolGatewayError("Choose a mounted destination with pull_to.", code="PULL_TARGET_NOT_ALLOWED")
            receipt = pull(client, items, dest)
        if dest and dest.mode == "directory":
            return {**result,"data":{k:v for k,v in receipt.items() if k != "paths"}}
        for record, path in zip(saved, receipt["paths"], strict=True):
            record["path"] = path
    except (ToolGatewayError, OSError) as exc:
        if dest:
            raise
        for record in saved:
            record["error"] = f"download failed: {exc.code if isinstance(exc, ToolGatewayError) else 'I/O error'}"
    return {**result,"data":_replace(data, saved)}