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

Deleting a sideloaded model removes its model file and its declaration entry. A companion Hermes
fetched for it goes too, but only one the fetch itself created: the fetch names it
``<model_id>.<name in the repo>`` in ``assets/``, declares it by that relative name, and records
its size and mtime as ``<kind>_fetched`` beside the declaration. A file that was already at that
path when the fetch ran gets no record, and a file whose size or mtime has changed since is no
longer the one Hermes fetched — both stay, as does a companion of the user's own (declared by
absolute path). A fetched companion another staged model still loads is handed to that model
instead — the declaration and its record move, the file does not — and goes when the last model
loading it does.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

SIDELOAD_ASSETS_FILE = "sideload_assets.json"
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


def _load_raw() -> dict | None:
    """The file as written: ``{}`` when it does not exist, None when it cannot be read or is not a
    JSON object. None means hands off: the writers below skip rather than overwrite the user's file."""
    path = sideload_assets_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("%s unreadable, left as is: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("%s is not a JSON object, left as is", path)
        return None
    return data


def load_declared() -> dict[str, dict[str, str]]:
    """The declaration file; missing or malformed reads as empty (sideloading stays opt-in). A path
    that cannot name a file (a NUL byte, ``~nosuchuser/...``) is skipped here, at read time."""
    out: dict[str, dict[str, str]] = {}
    for k, v in (_load_raw() or {}).items():
        if isinstance(v, dict):
            kept = {kk: str(vv) for kk, vv in v.items() if kk in KINDS and vv and _declared_path(str(vv))}
            out[str(k)] = kept
    return out


def _declared_path(value: str) -> Path | None:
    from hermes_cli.local_runtime.bootstrap import assets_dir

    try:
        if "\0" in value:
            raise ValueError("embedded NUL byte")
        path = Path(value).expanduser()
    except (RuntimeError, ValueError) as exc:  # a hand edit: ``~nosuchuser/...``, a NUL byte
        logger.warning("declared companion %r skipped: %s", value, exc)
        return None
    return path if path.is_absolute() else assets_dir() / path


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


# Declares (download and sideload workers) and forgets (delete) rewrite the whole file.
_WRITE_LOCK = threading.Lock()


def _write_declared(data: dict) -> None:
    from utils import atomic_write_text

    path = sideload_assets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n",
                      tmp_prefix=f".{path.name}_")


def declare(model_id: str, kind: str, value: str | Path,
            fetched: tuple[int, int] | None = None) -> None:
    """Record a companion for ``model_id``, keeping every other entry exactly as it is. ``fetched``
    is the (size, mtime_ns) of a file the browsed download itself created: recorded beside the
    declaration so the delete route can tell that file from one of the user's own. Declaring
    without it drops any earlier record for the kind — it described a different file."""
    if kind not in KINDS:
        raise ValueError(f"unknown companion kind: {kind}")
    with _WRITE_LOCK:
        data = _load_raw()
        if data is None:
            return
        entry = data.get(model_id)
        entry = {**(entry if isinstance(entry, dict) else {}), kind: str(value)}
        if fetched is None:
            entry.pop(f"{kind}_fetched", None)
        else:
            entry[f"{kind}_fetched"] = {"size": fetched[0], "mtime_ns": fetched[1]}
        data[model_id] = entry
        _write_declared(data)


def _fetched_stat(entry: dict, kind: str) -> tuple[int, int] | None:
    """The (size, mtime_ns) recorded when the fetch created ``kind``'s file, or None when there is
    no usable record (never recorded, or a hand edit that does not parse)."""
    record = entry.get(f"{kind}_fetched")
    if not isinstance(record, dict):
        return None
    size, mtime_ns = record.get("size"), record.get("mtime_ns")
    if type(size) is int and type(mtime_ns) is int and size >= 0:
        return size, mtime_ns
    return None


def forget(model_id: str) -> None:
    """Drop ``model_id``'s declaration entry. Companion files are not touched here: the delete
    route removes the ones Hermes fetched (``fetched_companions``) once the model files are gone."""
    with _WRITE_LOCK:
        data = _load_raw()
        if data is not None and data.pop(model_id, None) is not None:
            _write_declared(data)


def fetched_companions(model_id: str) -> dict[str, tuple[Path, tuple[int, int]]]:
    """Companions Hermes fetched for ``model_id``, by kind, each with the (size, mtime_ns) recorded
    when the fetch created it: declared by a relative name in ``assets/`` and carrying that record.
    A companion of the user's own is declared by absolute path (``adopt_beside``) and never
    matches; neither does a relative name with no record — a file that was already there when the
    fetch ran, or one fetched before records existed, cannot be told from the user's own."""
    from hermes_cli.local_runtime.bootstrap import assets_dir

    entry = (_load_raw() or {}).get(model_id)
    if not isinstance(entry, dict):
        return {}
    out: dict[str, tuple[Path, tuple[int, int]]] = {}
    for kind in KINDS:
        name, stat = entry.get(kind), _fetched_stat(entry, kind)
        if (stat is not None and isinstance(name, str) and name.lower().endswith(".gguf")
                and "/" not in name and "\\" not in name and not name.startswith("~")):
            out[kind] = (assets_dir() / name, stat)
    return out


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


def delete_fetched_companions(model_id: str, fetched: dict[str, tuple[Path, tuple[int, int]]],
                              also_in_use: list[Path] | tuple[Path, ...] = ()) -> None:
    """Remove ``fetched`` (from ``fetched_companions``, captured before ``forget``) now that
    ``model_id``'s own files are gone — but only a file still matching the size and mtime recorded
    when the fetch created it; one the user has since replaced is theirs and stays. One a
    remaining staged model still loads — declared for it, or lent by ``find_colocated`` to another
    quant — is handed to every such model instead: declared for each with the record, the file
    itself unmoved, so it goes when the last of them does and no model's declaration is left
    pointing at a name the file no longer has. One in ``also_in_use`` (a catalog model's asset of
    the same name) is left alone. Failures are logged, never raised: the model is already
    deleted."""
    from hermes_cli.local_runtime.bootstrap import staged_models
    from hermes_cli.local_runtime.gguf import model_id_from_stem

    if not fetched:
        return
    users: dict[str, list[str]] = {}  # fetched kind -> model ids still loading it
    for gguf in staged_models():
        loaded = list(companions_for(gguf).values())
        for kind, (path, _stat) in fetched.items():
            if any(_same_file(path, used) for used in loaded):
                users.setdefault(kind, []).append(model_id_from_stem(gguf.stem))
    for kind, (path, recorded) in fetched.items():
        try:
            if any(_same_file(path, used) for used in also_in_use):
                continue
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            if (st.st_size, st.st_mtime_ns) != recorded:
                logger.info("fetched %s for %s changed since the fetch, left as the user's own: %s",
                            kind, model_id, path)
                continue
            heirs = list(dict.fromkeys(users.get(kind) or []))
            if not heirs:
                path.unlink(missing_ok=True)
            else:
                for heir in heirs:
                    declare(heir, kind, path.name, fetched=recorded)
        except OSError as exc:
            logger.warning("fetched %s for %s left behind: %s", kind, model_id, exc)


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
