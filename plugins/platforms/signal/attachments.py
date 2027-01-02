"""Shared-path staging for Signal daemons running outside Hermes' filesystem."""

import asyncio
import logging
import shutil
import tempfile
from contextlib import ExitStack, asynccontextmanager
from contextvars import copy_context
from pathlib import Path

logger = logging.getLogger(__name__)


class AttachmentStagingError(Exception):
    """A local copy failed before the daemon was contacted."""


def _remove_copy(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
    except OSError as exc:
        # A cleanup error must not turn a completed send into a retry.
        logger.warning("Signal: could not remove staged attachment (%s)", exc.strerror)


def _staging_directory(staging_dir: str) -> Path:
    directory = Path(staging_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _stage_file(path: str, directory: Path, cleanup: ExitStack) -> str:
    source = Path(path).resolve()
    if source.is_relative_to(directory):
        return str(source)

    # signal-cli uses the basename as the filename. Isolate even same-name files.
    folder = Path(tempfile.mkdtemp(prefix="hermes-signal-", dir=directory))
    target = folder / Path(path).name
    cleanup.callback(_remove_copy, target)
    shutil.copyfile(source, target)
    # The daemon may run as a different UID. Expose only the finished copy.
    target.chmod(0o644)
    folder.chmod(0o711)
    return str(target)


async def _staging_io(func, *args):
    # A worker can still register a new copy after its caller is cancelled. Wait for
    # ownership to settle before cleanup, even if shutdown cancels the send again.
    worker = asyncio.get_running_loop().run_in_executor(None, copy_context().run, func, *args)
    cancelled = None
    while not worker.done():
        try:
            await asyncio.wait({worker})
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        worker.exception()  # Retrieve any copy error while propagating cancellation.
        raise cancelled
    return worker.result()


@asynccontextmanager
async def staged_signal_attachments(paths, staging_dir):
    """Keep sidecar-readable copies alive through one RPC; never remove caller-owned files."""
    if not paths or not staging_dir:
        yield paths
        return
    cleanup = ExitStack()
    try:
        try:
            directory = await _staging_io(_staging_directory, staging_dir)
            staged = [await _staging_io(_stage_file, path, directory, cleanup) for path in paths]
        except OSError as exc:
            raise AttachmentStagingError(f"Signal attachment staging failed: {exc}") from exc
        yield staged
    finally:
        await _staging_io(cleanup.close)
