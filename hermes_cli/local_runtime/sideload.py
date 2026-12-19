"""Companion files for GGUFs the catalog has never heard of: the vision projector (mmproj) and the
MTP head a model drafts from.

A catalog entry declares its companions. A model fetched from "Find more models" or linked in
with "Add model file" has no entry, so without this module nothing ever attached its projector:
the model ran text-only, and a hand-added ``mmproj =`` line vanished the next time the router
regenerated ``presets.ini``.

A sideloaded model's companions come from, in order:

1. ``<runtimes_root>/sideload_assets.json``::

       {"<model_id>": {"mmproj": "<name or absolute path>", "mtp_head": "<name or absolute path>"}}

   Relative names live in ``models/assets/``. Hermes writes an entry when it fetches or links a
   companion for a model and never regenerates the file, so a hand edit survives restarts.
2. A co-located file: beside the model's own file, beside the file a symlinked model points at,
   or in ``models/assets/``. A companion whose name names the model
   (``mmproj-<model>-F16.gguf``, ``mtp-<model>-Q8_0.gguf``) belongs to it wherever it sits; a
   generic one (``mmproj-F16.gguf``) only in a folder that holds that one model, since a projector
   attached to the wrong model fails the model's load. A co-located companion whose recorded width
   differs from the model's is skipped either way (``fits_model``).

Deleting a model removes only the companions Hermes downloaded for it (recorded in
``<runtimes_root>/sideload_downloads.json``, apart from the declarations) and only once no remaining
model loads them (``in_use``).
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

SIDELOAD_ASSETS_FILE = "sideload_assets.json"
SIDELOAD_DOWNLOADS_FILE = "sideload_downloads.json"
KINDS = ("mmproj", "mtp_head")

_MMPROJ_RE = re.compile(r"(?:^|[-_.])mmproj(?:[-_.]|$)", re.IGNORECASE)
_MTP_HEAD_RE = re.compile(r"^mtp[-_.]", re.IGNORECASE)
_SPLIT_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
# Precision and quant tokens, which differ between a model and its companions.
_QUANT_TOKEN_RE = re.compile(
    r"(?:^|[-_.])(?:UD[-_])?(?:I?Q\d[A-Z0-9_]*|BF16|FP16|F16|F32|FP32)(?=[-_.]|$)", re.IGNORECASE)
_COMPANION_TOKEN_RE = re.compile(r"(?:^|[-_.])(?:mmproj|mtp)(?=[-_.]|$)", re.IGNORECASE)
# Which of several projectors to take: full precision first, it is what llama.cpp's own recipes load.
_PRECISION_RANK = ("f16", "bf16", "f32", "q8")


def companion_kind(name: str) -> str | None:
    """``"mmproj"`` or ``"mtp_head"`` for a companion GGUF's file name, None for a model file."""
    if not name.lower().endswith(".gguf"):
        return None
    if _MMPROJ_RE.search(name):
        return "mmproj"
    if _MTP_HEAD_RE.search(name):
        return "mtp_head"
    return None


def is_companion_file(name: str, siblings: list[Path]) -> bool:
    """Whether a GGUF among ``siblings`` is a companion rather than a model. A projector never
    serves on its own. An ``mtp-`` file is a head only beside a model it names (or when its name
    names nothing): a model of its own may start with those letters too."""
    kind = companion_kind(name)
    if kind is None:
        return False
    base = name_base(name)
    if kind == "mmproj" or not base:
        return True
    return any(companion_kind(s.name) is None and name_base(s.name) == base for s in siblings)


def name_base(name: str) -> str:
    """What a model and its companions' file names share: the name without its extension,
    split-part suffix, quant, precision and companion tokens, folded to lowercase alphanumerics.
    Empty for a generic companion name such as ``mmproj-F16.gguf`` or ``mmproj-model-f16.gguf``."""
    stem = re.sub(r"\.gguf$", "", name, flags=re.IGNORECASE)
    stem = _SPLIT_RE.sub("", stem)
    stem = _QUANT_TOKEN_RE.sub("", stem)
    stem = _COMPANION_TOKEN_RE.sub("", stem)
    folded = re.sub(r"[^a-z0-9]", "", stem.lower())
    # llama.cpp's converter names a projector ``mmproj-model-f16.gguf`` by default (ggml-org's
    # repos ship it so): "model" names no model, so it is generic.
    return "" if folded == "model" and companion_kind(name) else folded


def _rank(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    for i, token in enumerate(_PRECISION_RANK):
        if re.search(rf"(?:^|[-_.]){token}", name):
            return i, name
    return len(_PRECISION_RANK), name


def _models_in(folder: Path) -> int:
    from hermes_cli.local_runtime.bootstrap import staged_in

    try:
        return len(staged_in(folder, require_complete=False))
    except OSError:
        return 0


# llama.cpp's converters record the text model's embedding width as a projector's projection dim,
# and the engine refuses a pair whose widths differ. An MTP head shares its target's width.
_PROJECTION_KEYS = ("clip.vision.projection_dim", "clip.audio.projection_dim")


@functools.lru_cache(maxsize=128)
def _width_at(path: str, kind: str, mtime_ns: int, size: int) -> int | None:
    from hermes_cli.local_runtime.gguf import read_gguf_header

    try:
        header = read_gguf_header(path)
    except (ValueError, OSError):
        return None
    if kind == "mmproj":
        widths = [header.metadata.get(key) for key in _PROJECTION_KEYS]
        return next((int(w) for w in widths if isinstance(w, int) and w > 0), None)
    return header.n_embd or None


def embedding_width(path: Path, kind: str | None) -> int | None:
    """The width ``path`` joins at: a projector's output, or a model's or MTP head's embedding.
    None when the file does not record it or cannot be read."""
    try:
        st = path.stat()
    except OSError:
        return None
    return _width_at(str(path), kind or "model", st.st_mtime_ns, st.st_size)


def fits_model(companion: Path, kind: str, gguf: Path) -> bool:
    """False only when both widths are recorded and differ: the engine would refuse the pair and
    the model would fail to load. Unknown widths fall back to the naming rules. A legacy LLaVA
    projector records CLIP's own projection dim instead; declare one of those explicitly."""
    theirs, ours = embedding_width(companion, kind), embedding_width(gguf, None)
    if theirs is None or ours is None or theirs == ours:
        return True
    logger.info("%s %s skipped for %s: width %d, model %d", kind, companion.name, gguf.name, theirs, ours)
    return False


def _candidates(folder: Path, kind: str) -> list[Path]:
    try:
        files = [p for p in folder.glob("*.gguf") if p.is_file()]
    except OSError:
        return []
    return sorted((p for p in files if companion_kind(p.name) == kind and is_companion_file(p.name, files)),
                  key=_rank)


def find_colocated(gguf: Path, kind: str) -> Path | None:
    """A ``kind`` companion lying beside ``gguf`` (or the file it links to) or in assets/."""
    from hermes_cli.local_runtime.bootstrap import assets_dir

    base = name_base(gguf.name)
    folders = [gguf.parent]
    if gguf.is_symlink():
        try:
            folders.append(gguf.resolve().parent)
        except OSError:
            pass
    folders.append(assets_dir())
    seen: set[Path] = set()
    for folder in folders:
        if folder in seen:
            continue
        seen.add(folder)
        candidates = [p for p in _candidates(folder, kind) if fits_model(p, kind, gguf)]
        named = [p for p in candidates if base and name_base(p.name) == base]
        if named:
            return named[0]
        generic = [p for p in candidates if not name_base(p.name)]
        if generic and folder != assets_dir() and _models_in(folder) == 1:
            return generic[0]
    return None


def sideload_assets_path() -> Path:
    from hermes_cli.local_runtime.binaries import runtimes_root

    return runtimes_root() / SIDELOAD_ASSETS_FILE


def load_declared() -> dict[str, dict[str, str]]:
    """The declaration file; missing or malformed reads as empty (sideloading stays opt-in)."""
    try:
        data = json.loads(sideload_assets_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): {kk: str(vv) for kk, vv in v.items() if kk in KINDS and vv}
            for k, v in data.items() if isinstance(v, dict)}


def _declared_path(value: str) -> Path | None:
    from hermes_cli.local_runtime.bootstrap import assets_dir

    try:
        path = Path(value).expanduser()
    except (RuntimeError, ValueError) as exc:  # ``~nosuchuser/...`` in a hand edit
        logger.warning("declared companion %r skipped: %s", value, exc)
        return None
    return path if path.is_absolute() else assets_dir() / path


def canonical(path: Path) -> Path:
    """One identity per file however a path spells it (``../assets/x``, a symlink, case on Windows)."""
    try:
        return Path(os.path.normcase(path.resolve()))
    except (OSError, RuntimeError):
        return path


def declared_companion(model_id: str, kind: str) -> Path | None:
    value = load_declared().get(model_id, {}).get(kind)
    if not value:
        return None
    path = _declared_path(value)
    if path is None:
        return None
    if not path.is_file():
        logger.warning("declared %s for %s not found: %s", kind, model_id, path)
        return None
    return path


def companions_for(gguf: Path) -> dict[str, Path]:
    """Every companion of a sideloaded model that is on disk now: declared first, then co-located."""
    from hermes_cli.local_runtime.gguf import model_id_from_stem

    model_id = model_id_from_stem(gguf.stem)
    found: dict[str, Path] = {}
    for kind in KINDS:
        path = declared_companion(model_id, kind) or find_colocated(gguf, kind)
        if path is not None:
            found[kind] = path
    return found


def companions_for_model_id(model_id: str) -> dict[str, Path]:
    from hermes_cli.local_runtime.bootstrap import staged_models
    from hermes_cli.local_runtime.gguf import model_id_from_stem

    for gguf in staged_models():
        if model_id_from_stem(gguf.stem) == model_id:
            return companions_for(gguf)
    return {}


def _write_declared(data: dict[str, dict[str, str]]) -> None:
    from utils import atomic_write_text

    path = sideload_assets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n",
                      tmp_prefix=f".{path.name}_")


def declare(model_id: str, kind: str, value: str | Path) -> None:
    """Record a companion for ``model_id``, keeping every other declaration as it is."""
    if kind not in KINDS:
        raise ValueError(f"unknown companion kind: {kind}")
    data = load_declared()
    data.setdefault(model_id, {})[kind] = str(value)
    _write_declared(data)


def _downloads_path() -> Path:
    from hermes_cli.local_runtime.binaries import runtimes_root

    return runtimes_root() / SIDELOAD_DOWNLOADS_FILE


def _load_downloads() -> dict[str, list[str]]:
    try:
        data = json.loads(_downloads_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): [str(n) for n in v] for k, v in data.items() if isinstance(v, list)}


def _write_downloads(data: dict[str, list[str]]) -> None:
    from utils import atomic_write_text

    path = _downloads_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n",
                      tmp_prefix=f".{path.name}_")


def record_download(model_id: str, name: str) -> None:
    """Note that Hermes downloaded assets/``name`` for ``model_id``: the only companions a delete may remove."""
    data = _load_downloads()
    names = data.setdefault(model_id, [])
    if name not in names:
        names.append(name)
    _write_downloads(data)


def forget(model_id: str) -> list[Path]:
    """Drop ``model_id``'s declarations and download records. Returns the companions Hermes
    downloaded for it; the caller removes those no remaining model uses (``in_use``)."""
    from hermes_cli.local_runtime.bootstrap import assets_dir

    data = load_declared()
    if data.pop(model_id, None) is not None:
        _write_declared(data)
    downloads = _load_downloads()
    names = downloads.pop(model_id, None)
    if names is None:
        return []
    _write_downloads(downloads)
    return [assets_dir() / n for n in names if n and Path(n).name == n]


def in_use() -> set[Path]:
    """Canonical paths of every companion a staged model would load now (catalog assets, then a
    sideloaded model's declared or co-located ones) plus every declared path."""
    from hermes_cli.local_runtime import catalog
    from hermes_cli.local_runtime.bootstrap import assets_dir, models_dir, staged_in
    from hermes_cli.local_runtime.gguf import model_id_from_stem

    used: list[Path] = []
    for gguf in staged_in(models_dir(), require_complete=False):
        hit = catalog.find_entry_for_model(model_id_from_stem(gguf.stem))
        if hit is None:
            used += companions_for(gguf).values()
        else:
            used += [assets_dir() / a.local_name for a in (hit[0].mmproj, hit[0].draft, hit[0].mtp_head)
                     if a is not None]
    declared = (_declared_path(v) for entry in load_declared().values() for v in entry.values())
    used += [p for p in declared if p is not None]
    return {canonical(p) for p in used}


def adopt_beside(src: Path, model_id: str) -> dict[str, Path]:
    """For a model added from ``src``: declare the companions lying beside the original file, by
    absolute path, so they stay attached however the model was linked or copied in."""
    found: dict[str, Path] = {}
    for kind in KINDS:
        if declared_companion(model_id, kind) is not None:
            continue
        path = find_colocated(src, kind)
        if path is not None:
            declare(model_id, kind, path.resolve())
            found[kind] = path
    return found


def pick_repo_companions(paths: list[str], model_path: str) -> dict[str, str]:
    """Which companions to fetch with ``model_path`` from a repo listing ``paths``: one projector
    and one MTP head. One that names the model wins; a generic one only in a repo of that one model
    (in a repo of several it may belong to any of them). The model's folder, then precision, break ties."""
    def name(p: str) -> str:
        return p.rsplit("/", 1)[-1]

    def folder(p: str) -> str:
        return p.rsplit("/", 1)[0] if "/" in p else ""

    base = name_base(name(model_path))
    models = {name_base(name(p)) for p in paths
              if name(p).lower().endswith(".gguf") and companion_kind(name(p)) is None}
    picked: dict[str, str] = {}
    for kind in KINDS:
        options = [p for p in paths if companion_kind(name(p)) == kind]
        named = [p for p in options if base and name_base(name(p)) == base]
        pool = named or ([p for p in options if not name_base(name(p))] if len(models) == 1 else [])
        if pool:
            picked[kind] = min(pool, key=lambda p: (folder(p) != folder(model_path), _rank(Path(name(p)))))
    return picked
