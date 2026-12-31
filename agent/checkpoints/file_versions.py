"""One file's retained checkpoint contents: list them, read one, put one back.

``CheckpointManager.restore`` checks out a pathspec and only logs a failed safety snapshot. A
single-file restore started from a viewer promises more: the file on disk is still the one the user
was shown, its bytes are proven to be in the newest checkpoint before anything is written, and the
bytes on disk afterwards are the selected ones. Paths are exact names, never pathspecs.
"""
from __future__ import annotations

import hashlib
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from agent.checkpoints.manager import (
    _GIT_TIMEOUT,
    _MAX_FILES,
    CheckpointManager,
    _dir_file_count,
    _git_env,
    _hash_file,
    _normalize_path,
    _ref_name,
    _project_hash,
    _resolve_checkpoint_base,
    _store_has_head,
    _store_path,
)
from agent.checkpoints.pruning import PruneError, store_lock
from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_platform.resolver.git import resolve_usable_git
from utils import atomic_write_bytes

_REGULAR_MODES = frozenset({"100644", "100755"})
# How long a restore waits for the store. The daily prune held it 8-9 s for its gc of a 180 MB store; past
# this the user hears "busy" while Desktop still listens (its request deadline is 30 s).
_RESTORE_LOCK_WAIT_S = 15.0


class FileVersionError(ValueError):
    """The request cannot be served for this file; the message is shown to the user."""


@dataclass(frozen=True)
class FileVersion:
    hash: str
    timestamp: float
    reason: str
    blob: str


def _relative_name(root: Path, working_dir: str, path: str) -> str:
    """``path`` (absolute or relative) as its name under ``root``. No ``..`` and no symlink below the
    root: git tracks the link itself, so the file it points at has no versions under this name."""
    raw = Path(path)
    if raw.parts[:1] == ("~",):  # a chat may name its file ``~/notes.md``: this host's own home, as the file reads do
        raw = raw.expanduser()
    if "\0" in path or ".." in raw.parts:
        raise FileVersionError("This is not a valid file path.")
    if raw.is_absolute():
        base = next((b for b in (Path(working_dir), root) if raw.is_relative_to(b)), None)
        if base is None:
            raise FileVersionError("This file is outside the session's folder.")
        raw = raw.relative_to(base)
    if not raw.parts or raw.anchor:
        raise FileVersionError("This is not a valid file path.")
    target = root
    for part in raw.parts:
        target /= part
        if target.is_symlink():
            raise FileVersionError("Symbolic links have no file versions.")
    real = target.resolve()
    if not real.is_relative_to(root):
        raise FileVersionError("This file is outside the session's folder.")
    return real.relative_to(root).as_posix()


class CheckpointedFile:
    """One regular file under a checkpointed working directory. Raises ``FileVersionError`` for a
    file this cannot serve and ``OSError`` when the disk or the store fails."""

    def __init__(self, manager: CheckpointManager, working_dir: str, path: str):
        session_root = _normalize_path(working_dir)
        self.path = session_root / _relative_name(session_root, working_dir, path)
        self.size()
        # File edits may have established a nested checkpoint store before the first
        # session-root snapshot. Never let a parent store widen the restore scope.
        owner = _normalize_path(manager.get_working_dir_for_path(str(self.path)))
        self.root = owner if owner.is_relative_to(session_root) else session_root
        self.rel = self.path.relative_to(self.root).as_posix()
        self._store = _store_path()
        self._ref = _ref_name(_project_hash(str(self.root)))
        self._max_snapshots = manager.max_snapshots
        self._env = _git_env(self._store, str(self.root)) | {"GIT_LITERAL_PATHSPECS": "1"}

    def size(self) -> int:
        """Size on disk; refuses anything that is not a regular file."""
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            raise FileVersionError("This file is no longer on disk.") from None
        if not stat.S_ISREG(info.st_mode):
            raise FileVersionError("Only regular files have versions.")
        return info.st_size

    def _git(self, args: list[str], *, env: Optional[dict] = None, cwd: Optional[str] = None,
             ok: tuple[int, ...] = (0,)) -> bytes:
        env = env or self._env
        git = resolve_usable_git(env)
        if git is None:
            raise OSError("git is not installed or not on PATH")
        try:
            result = subprocess.run([git, *args], capture_output=True, stdin=subprocess.DEVNULL, env=env,
                                    cwd=cwd or str(self.root), timeout=_GIT_TIMEOUT,
                                    creationflags=windows_hide_flags(), check=False)
        except subprocess.TimeoutExpired as exc:
            raise OSError(f"git {args[0]} timed out") from exc
        if result.returncode not in ok:
            raise OSError(f"git {args[0]} failed: {result.stderr.decode('utf-8', 'replace').strip()}")
        return result.stdout

    def _tip(self) -> str:
        """The newest checkpoint of this directory, ``""`` when it has none."""
        if not _store_has_head(self._store):
            return ""
        return self._git(["for-each-ref", "--format=%(objectname)", self._ref]).decode().strip()

    def versions(self) -> list[FileVersion]:
        """Each retained content of the file, newest first, named by the first checkpoint that holds it
        (git's path history: a checkpoint in which the file did not change is not another version).

        Retained means in a checkpoint ``/rollback`` lists: the ref can hold older ones until the next
        count trim. That window is the project's newest ``max_snapshots`` checkpoints, so it is cut before
        the path filter; ``-n`` beside a path would count this file's changes instead."""
        if not (tip := self._tip()):
            return []
        window = self._git(["log", tip, "-n", str(self._max_snapshots), "--format=%x00%H %at %s"])
        oldest, taken, reason = window.decode("utf-8", "replace").rsplit("\0", 1)[1].rstrip("\n").split(" ", 2)
        log = self._git(["log", f"{oldest}..{tip}", "--raw", "--no-abbrev", "--no-renames", "--no-color",
                         "--format=%x00%H %at %s", "--", self.rel]).decode("utf-8", "replace")
        found = []
        for entry in log.split("\0")[1:]:
            header, _, changes = entry.partition("\n")
            commit, when, subject = header.split(" ", 2)
            # ``:<old mode> <new mode> <old blob> <new blob> <status>\t<path>``
            raw = next((line for line in changes.splitlines() if line.startswith(":")), "")
            if raw and (fields := raw.split("\t", 1)[0].split())[1] in _REGULAR_MODES:
                if fields[2] != fields[3]:  # else only the mode changed
                    found.append(FileVersion(commit, float(when), subject, fields[3]))
        # The window starts here whatever came before it: the file's content at its oldest checkpoint is
        # a version even when that checkpoint did not change it.
        if blob := self._blob_at(oldest):
            found.append(FileVersion(oldest, float(taken), reason, blob))
        return found

    def _blob_at(self, commit: str) -> str:
        """The file's blob in ``commit``, ``""`` when it holds no regular file under this name."""
        entry = self._git(["ls-tree", commit, "--", self.rel]).decode("utf-8", "replace").split("\t", 1)[0].split()
        return entry[2] if len(entry) == 3 and entry[0] in _REGULAR_MODES else ""

    def select(self, versions: list[FileVersion], commit_hash: str) -> FileVersion:
        for version in versions:
            if version.hash == commit_hash:
                return version
        raise FileVersionError("This version is no longer kept. Reload the file's versions.")

    def stored_size(self, version: FileVersion) -> int:
        return int(self._git(["cat-file", "-s", version.blob]))

    def content(self, blob: str) -> bytes:
        """The bytes a checkout of ``blob`` at this path writes (line endings per ``.gitattributes``)."""
        return self._git(["cat-file", "--filters", f"--path={self.rel}", blob])

    def matching(self, versions: list[FileVersion], digest: str) -> Optional[FileVersion]:
        """The newest version whose bytes are the ones on disk (``digest``)."""
        blob = self._git(["hash-object", f"--path={self.rel}", "--", str(self.path)]).decode().strip()
        version = next((v for v in versions if v.blob == blob), None)
        return version if version and hashlib.sha256(self.content(blob)).hexdigest() == digest else None

    def digest(self) -> str:
        self.size()
        if (digest := _hash_file(self.path)) is None:
            raise OSError("The file could not be read.")
        return digest

    def diff(self, current: bytes, selected: bytes) -> str:
        """Unified diff that turns ``current`` into ``selected``."""
        with tempfile.TemporaryDirectory(prefix="hermes-file-version-") as scratch:
            (Path(scratch) / "current").write_bytes(current)
            (Path(scratch) / "selected").write_bytes(selected)
            env = {k: v for k, v in self._env.items() if k not in ("GIT_DIR", "GIT_WORK_TREE")}
            env["GIT_CEILING_DIRECTORIES"] = str(Path(scratch).resolve().parent)
            out = self._git(["diff", "--no-index", "--no-ext-diff", "--no-textconv", "--no-color", "--text",
                             "--", "current", "selected"], env=env, cwd=scratch, ok=(0, 1)).decode("utf-8")
        start = out.find("\n@@ ")
        return "" if start < 0 else f"--- a/{self.rel}\n+++ b/{self.rel}{out[start:]}"

    def restore(self, manager: CheckpointManager, commit_hash: str, current_hash: str) -> None:
        """Write the version at ``commit_hash``, or raise and leave the file alone. ``current_hash`` is
        the digest the user saw; other content on disk is work they have not compared."""
        try:
            # The user asked for this one write: wait out another chat's snapshot or the gateway's own
            # periodic prune instead of refusing. ``current_hash`` is checked once the lock is held.
            with store_lock(_resolve_checkpoint_base(), timeout=_RESTORE_LOCK_WAIT_S):
                self._restore(manager, commit_hash, current_hash)
        except PruneError as exc:
            raise OSError(str(exc)) from exc

    def _restore(self, manager: CheckpointManager, commit_hash: str, current_hash: str) -> None:
        self._refuse_changed(current_hash)
        selected = self.content(self.select(self.versions(), commit_hash).blob)
        wanted = hashlib.sha256(selected).hexdigest()
        if wanted == current_hash:
            return
        # Not pruned until the write is done: the selected version may be the oldest one kept.
        manager._take(str(self.root), f"pre-rollback snapshot (restoring {self.rel} to {commit_hash[:8]})",
                      oversized=_dir_file_count(str(self.root), fresh=True) > _MAX_FILES, prune=False)
        # ``_take`` answers False both for "nothing new" and for a failure, and leaves out ignored and
        # oversize files: only the stored bytes prove that the current content can be brought back.
        if not self._backed_up(current_hash):
            raise FileVersionError("The current file could not be backed up, so it was not replaced.")
        atomic_write_bytes(self.path, selected, preserve_owner=True,
                           before_replace=lambda: self._refuse_changed(current_hash))
        if self.digest() != wanted:
            raise OSError("The restored file does not match the selected version.")
        manager._prune(self._store, str(self.root), self._ref)

    def _refuse_changed(self, current_hash: str) -> None:
        if self.path.is_symlink() or self.digest() != current_hash:
            raise FileVersionError("The file changed on disk since you opened this version. Compare it again.")

    def _backed_up(self, current_hash: str) -> bool:
        if not (tip := self._tip()):
            return False
        blob = self._blob_at(tip)
        return bool(blob) and hashlib.sha256(self.content(blob)).hexdigest() == current_hash
