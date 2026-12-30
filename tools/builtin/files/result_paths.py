"""The paths of one search answer, checked against the read denylist together.

A search names the same folders and files many times. Each path is resolved and judged once per answer, and
the denylist is resolved once, after the search returned: a credential file or link that appeared while the
search ran is refused, as if every row had been checked alone. Make a new one for each answer.
"""

from __future__ import annotations

import os
import sys
from functools import cached_property
from pathlib import Path

from agent.read_deny_index import ReadDenyIndex, read_block_error, read_deny_index, resolve_below
from terminal_backends.hosted_scope import hosted_scope
from tools.builtin.files.profile_scope import ProfileScope
from terminal_backends.workspace_paths import _resolve_path_for_task


class ResultPaths:
    def __init__(self, task_id: str) -> None:
        self._task_id = task_id
        self._folders: dict[str, str | None] = {}
        self._resolved: dict[str, tuple[str, bool]] = {}
        self._blocked: dict[str, bool] = {}
        self._other_profile = False  # a path was refused only as another profile's file

    @cached_property
    def _index(self) -> ReadDenyIndex:
        return read_deny_index()

    @cached_property
    def _profiles(self) -> ProfileScope:
        return ProfileScope(self._task_id, self._index.homes)

    def _folder(self, folder: str) -> str | None:
        """*folder* resolved for the task, or None when its files are not this host's to follow links in."""
        if folder not in self._folders:
            resolved = _resolve_path_for_task(folder, self._task_id)
            on_host = isinstance(resolved, Path) and sys.platform != "win32" and hosted_scope() is None
            self._folders[folder] = str(resolved) if on_host else None
        return self._folders[folder]

    def _resolve(self, path: str) -> tuple[str, bool]:
        """``(resolved path, whether every link in it was followed on this host)``."""
        if path not in self._resolved:
            folder, name = os.path.split(path)
            try:
                if folder and name not in ("", ".", "..") and (base := self._folder(folder)) is not None:
                    answer = resolve_below(base, name), True
                else:
                    answer = str(_resolve_path_for_task(path, self._task_id)), False
            except (OSError, ValueError, RuntimeError):
                answer = path, False  # the raw path is still worth classifying
            self._resolved[path] = answer
        return self._resolved[path]

    def resolved(self, path: str) -> str:
        """*path* resolved against the task's directory (searches may answer with relative paths while the
        process runs elsewhere); as given when it cannot be resolved."""
        return self._resolve(path)[0]

    def blocked(self, path: str) -> bool:
        """Whether ``get_read_block_error`` refuses *path*, or it is another profile's file that
        ``file_tools.allow_cross_profile`` keeps out of reach."""
        if path not in self._blocked:
            resolved, followed = self._resolve(path)
            denied = bool(read_block_error(resolved, self._index, resolved=resolved if followed else None))
            if not denied and self._profiles.refusal(resolved):
                denied = self._other_profile = True
            self._blocked[path] = denied
        return self._blocked[path]

    def omitted_note(self, count: int) -> str:
        """What the model is told about *count* rows ``blocked`` took out of the answer."""
        note = (f"{count} result(s) omitted because they target credential, "
                "token, cache, or secret-bearing environment files.")
        if self._other_profile:
            note += " Some are in another profile's home (file_tools.allow_cross_profile)."
        return note
