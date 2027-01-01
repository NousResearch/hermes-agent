from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from gateway.platforms.docker_media_paths import docker_media_mounts
from gateway.session_context import get_session_env
from terminal_backends.config import _tenv
from terminal_backends.docker import _split_volume_spec
from terminal_backends.hosted_scope import hosted_scope
from terminal_backends.workspace_paths import (
    _expand_tilde, _resolve_base_dir, _resolve_path_for_task, _terminal_env_type_for_task)
from gateway.platforms.base import _path_under_denied_prefix
from hermes_constants import get_hermes_home
from agent import file_safety
from tools.connectors.gateway.errors import ToolGatewayError

_CHOOSE_TARGET = ("Choose a new empty folder in the project you are working on, outside the Hermes home "
                  "or in its workspace folder.")
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", re.IGNORECASE)


def check_tree_paths(paths: list[str]) -> None:
    seen: dict[str, tuple[str, bool]] = {}
    for path in paths:
        parts = path.split("/")
        if (len(path.encode()) > 1024 or len(parts) > 32 or not unicodedata.is_normalized("NFC", path)
                or any(_invalid_segment(part) for part in parts)):
            raise ToolGatewayError("Invalid relative file path.", code="FILE_NOT_ALLOWED")
        for depth in range(1, len(parts) + 1):
            original = "/".join(parts[:depth])
            key = original.upper().lower()
            is_file = depth == len(parts)
            if key in seen and (is_file or seen[key] != (original, False)):
                raise ToolGatewayError("Conflicting file paths.", code="FILE_NOT_ALLOWED")
            seen[key] = (original, is_file)


def _invalid_segment(part: str) -> bool:
    return (not part or len(part.encode()) > 255 or part.endswith((".", " "))
            or bool(_RESERVED.fullmatch(part)) or bool(re.search(r'[\x00-\x1f\x7f-\x9f<>:"|?*\\]', part)))


@dataclass(frozen=True)
class Location:
    visible: str
    host: Path
    workspace: Path | None = None


def _docker_location(path: Path, task: str, writing: bool) -> Location:
    mounts = docker_media_mounts(path, get_session_env("HERMES_SESSION_KEY", ""), "", "", task)
    matches = [(host, guest) for host, guest in mounts if path.is_relative_to(guest)]
    if not matches:
        raise ToolGatewayError("Choose a mounted Docker path.", code="FILE_NOT_ALLOWED")
    host, guest = max(matches, key=lambda pair: len(pair[1].parts))
    for spec in json.loads(_tenv("TERMINAL_DOCKER_VOLUMES", "") or "[]"):
        pair = _split_volume_spec(spec)
        if not pair or not path.is_relative_to(pair[1]):
            continue
        volume = Path(pair[1])
        if len(volume.parts) < len(guest.parts):
            continue
        if volume != guest or not Path(pair[0]).expanduser().is_absolute():
            raise ToolGatewayError("Docker volume is not accessible.", code="FILE_NOT_ALLOWED")
        if writing and "ro" in spec.rsplit(":", 1)[-1].split(","):
            raise ToolGatewayError("Docker volume is read-only.", code="PULL_TARGET_NOT_ALLOWED")
    mapped = host / path.relative_to(guest)
    if not mapped.resolve().is_relative_to(host.resolve()):
        raise ToolGatewayError("Path outside mounted directory.", code="FILE_NOT_ALLOWED")
    return Location(str(path), mapped, host if guest == Path("/workspace") else None)


def location(raw: str, task: str, *, writing: bool) -> Location:
    backend = _terminal_env_type_for_task(task)
    if hosted_scope() is not None or backend not in {"local", "docker"}:
        raise ToolGatewayError(f"File transfer unavailable on {backend}. Choose a local or mounted Docker path.",
                               code="PULL_TARGET_NOT_ALLOWED" if writing else "FILE_NOT_ALLOWED")
    if not raw.strip() or file_safety.is_nt_namespace_path(raw):
        raise ToolGatewayError("Invalid file path.", code="FILE_NOT_ALLOWED")
    visible = _resolve_path_for_task(raw, task)
    if backend == "docker":
        return _docker_location(Path(visible), task, writing)
    if writing:
        unresolved = Path(_expand_tilde(raw, task))
        if not unresolved.is_absolute():
            unresolved = Path(_resolve_base_dir(task)) / unresolved
        if Path(os.path.abspath(unresolved)) != visible:
            raise ToolGatewayError(f"{raw} passes through a symbolic link. {_CHOOSE_TARGET}",
                                   code="PULL_TARGET_NOT_ALLOWED")
    return Location(str(visible), Path(visible))


def _target_refusal(path: Path, workspace: Path | None, home: Path) -> str | None:
    """Why ``path`` may not receive pulled files, or None."""
    sandbox = (workspace is not None and workspace.parent.parent == home / "sandboxes" / "docker"
               and workspace.name == "workspace" and path.is_relative_to(workspace))
    if not path.is_absolute() or file_safety.is_broad_root(str(path)):
        return "is a filesystem root or a home folder"
    # In the Docker image the home is the only writable place, and workspace is its folder for the agent's files.
    if path.is_relative_to(home) and not sandbox and not path.is_relative_to(home / "workspace"):
        return f"is inside the Hermes home ({home}), which holds Hermes state and its temporary files"
    if path.resolve() != path:
        return "passes through a symbolic link"
    if (_path_under_denied_prefix(path) or file_safety.is_write_denied(str(path))
            or file_safety.is_write_approval_required(str(path))):
        return "is a protected system or credential location"
    return None


def require_target(folder: Location, *, directory: bool) -> None:
    path = folder.host
    if reason := _target_refusal(path, folder.workspace, get_hermes_home().resolve()):
        raise ToolGatewayError(f"{folder.visible} {reason}. {_CHOOSE_TARGET}", code="PULL_TARGET_NOT_ALLOWED")
    if path.exists() and (not path.is_dir() or (directory and any(path.iterdir()))):
        raise ToolGatewayError("Choose an empty or missing directory.", code="PULL_TARGET_NOT_EMPTY")