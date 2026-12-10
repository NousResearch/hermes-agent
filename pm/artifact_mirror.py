"""Public, content-addressed copies of reviewed binary inputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING

from pm.index_config import npm_registry, npm_registry_url

if TYPE_CHECKING:
    from pm.downloader import Source

_LAYOUT = json.loads(Path(__file__).with_name("artifact-mirror.json").read_text(encoding="utf-8-sig"))
KEY_PREFIX = _LAYOUT["prefix"]
PUBLIC_PREFIX = _LAYOUT["origin"] + "/" + KEY_PREFIX
SIGNED_KEY_PREFIX = _LAYOUT.get("signed_prefix", "signed/sha256/")
SIGNED_PUBLIC_PREFIX = _LAYOUT["origin"] + "/" + SIGNED_KEY_PREFIX
SIGNED_ARTIFACTS_PATH = Path(__file__).with_name("signed-artifacts.json")
SIGNED_ARTIFACTS_SCHEMA = 1
_SHA256_RE = re.compile(r"[a-f0-9]{64}")


def _require_sha256(sha256: str) -> str:
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ValueError("A pinned input requires a full lowercase SHA256")
    return sha256


def object_key(sha256: str) -> str:
    return KEY_PREFIX + _require_sha256(sha256)


def mirror_url(sha256: str) -> str:
    return PUBLIC_PREFIX + _require_sha256(sha256)


def signed_object_key(sha256: str) -> str:
    return SIGNED_KEY_PREFIX + _require_sha256(sha256)


def signed_mirror_url(sha256: str) -> str:
    return SIGNED_PUBLIC_PREFIX + _require_sha256(sha256)


def load_signed_artifacts(path: Path | None = None) -> dict[str, str]:
    target = SIGNED_ARTIFACTS_PATH if path is None else path
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    data = json.loads(raw)
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "win32"}
        or data.get("schema") != SIGNED_ARTIFACTS_SCHEMA
        or not isinstance(data.get("win32"), dict)
    ):
        raise ValueError(f"Invalid signed artifacts manifest: {target}")
    return {_require_sha256(upstream): _require_sha256(signed) for upstream, signed in data["win32"].items()}


def pinned_source(url: str, dest: Path, sha256: str) -> Source:
    # pm.install imports resolve_artifacts on CLI startup; keep pm.downloader off that path.
    from pm.downloader import Source

    archive = mirror_url(sha256)
    # The lock records registry.npmjs.org; a user's npm mirror serves the same pinned bytes (#123132).
    mirrored = npm_registry_url(url, os.environ)
    # A LAN registry is often plain http (#150032). Only its rewritten URL may use it.
    registry = npm_registry(os.environ) if mirrored != url else ""
    return Source(mirrored, dest, sha256, fallbacks=() if mirrored == archive else (archive,),
                  http_mirror=registry if registry.startswith("http://") else "")


def resolve_artifacts(artifacts: list[dict], target: str, *, path: Path | None = None) -> list[dict]:
    if not target.startswith("win32-") or not artifacts:
        return list(artifacts)
    mapping = load_signed_artifacts(path)
    if not mapping:
        return list(artifacts)
    resolved: list[dict] = []
    for artifact in artifacts:
        digest = artifact.get("sha256")
        signed = mapping.get(digest) if isinstance(digest, str) else None
        if signed is None:
            resolved.append(artifact)
        else:
            # Keep ``url`` as the lockfile URL so archive suffix extraction and progress labels stay intact.
            resolved.append({**artifact, "sha256": signed, "source_url": signed_mirror_url(signed)})
    return resolved
