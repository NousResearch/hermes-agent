"""Where local models live on disk, and which files a configured model name refers to."""

from __future__ import annotations

import json
import re
from pathlib import Path

from hermes_cli.local_runtime.bootstrap import models_dir, staged_models
from hermes_cli.local_runtime.gguf import model_id_from_stem
from hermes_cli.local_runtime.sideload import companion_kind, name_base

_WEIGHTS = ("*.gguf", "*.safetensors")
_LMSTUDIO_PROVIDER = "lmstudio"


def lmstudio_models_dir() -> Path | None:
    """The folder LM Studio downloads to, as its settings say, else its default."""
    home = Path.home()
    try:
        app = Path((home / ".lmstudio-home-pointer").read_text(encoding="utf-8-sig").strip())
    except (OSError, UnicodeError):
        app = home / ".lmstudio"
    try:
        settings = json.loads((app / "settings.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        settings = None
    configured = settings.get("downloadsFolder") if isinstance(settings, dict) else None
    folder = Path(configured) if isinstance(configured, str) and configured else app / "models"
    return folder if folder.is_dir() else None


def default_folders() -> list[Path]:
    """The model folders ``hermes security scan-model`` covers when it is given no path."""
    return [folder for folder in (lmstudio_models_dir(), models_dir()) if folder is not None and folder.is_dir()]


def source_of(path: Path) -> str:
    """``publisher/repository`` as the folders name it, or "". A folder name is not proof of origin."""
    for part in path.parts:
        if part.startswith("models--") and part.count("--") >= 2:   # the Hugging Face cache layout
            return part.removeprefix("models--").replace("--", "/", 1)
    root = lmstudio_models_dir()
    if root is not None and path.is_relative_to(root):
        parts = path.relative_to(root).parts
        if len(parts) >= 3:
            return f"{parts[0]}/{parts[1]}"
    return ""


def _fold(name: str) -> str:
    return re.sub(r"(?:gguf|mlx)$", "", re.sub(r"[^a-z0-9]", "", name.lower()))


def _lmstudio_folders(model: str, root: Path) -> list[Path]:
    """Repository folders LM Studio could mean by ``model``: its keys drop the publisher, the quant and
    the letter case, so several can match, and every match is returned."""
    key = model.split("@", 1)[0]
    wanted = {_fold(key.rsplit("/", 1)[-1]), name_base(key.rsplit("/", 1)[-1])} - {""}
    repos = [repo for repo in root.glob("*/*") if repo.is_dir()]
    matches = [
        repo for repo in repos
        if _fold(repo.name) in wanted
        or any(name_base(f.name) in wanted for pattern in _WEIGHTS for f in repo.glob(pattern)
               if companion_kind(f.name) is None)
    ]
    publisher = key.split("/", 1)[0].lower() if "/" in key else ""
    return [repo for repo in matches if repo.parent.name.lower() == publisher] or matches


def files_for_model(model: str, provider: str) -> list[Path]:
    """Files or folders on this computer that ``model`` refers to; empty when none can be named."""
    if provider == _LMSTUDIO_PROVIDER:
        root = lmstudio_models_dir()
        return _lmstudio_folders(model, root) if root is not None else []
    first = next((p for p in staged_models() if model_id_from_stem(p.stem) == model), None)
    if first is None:
        return []
    return sorted(p for p in first.parent.glob("*.gguf") if model_id_from_stem(p.stem) == model)
