"""Optional HyperFlare runtime for compatible Windows systems."""
from __future__ import annotations

import json
import logging
import sys
import platform
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError

from hermes_cli.local_runtime import hyperflare_assets


logger = logging.getLogger(__name__)
_PENDING = ContextVar("hyperflare_pending_model", default=None)


def _unique(ids):
    seen = set()
    for value in ids:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"Invalid local model ID: {value!r}")
        key = value.casefold()
        if key in seen:
            raise ValueError(f"Duplicate local model ID: {value}")
        seen.add(key)
    return seen


def stock_ids(entries):
    return _unique(
        value for entry in entries
        for value in (entry.id, *(variant.model_id for variant in entry.variants))
    )


BUILD = "b13296"
SERVER_DIR = Path(__file__).resolve().with_name("hyperflare-server")


def catalog_path(machine):
    suffix = "-x64" if machine.lower() in ("amd64", "x86_64") else ""
    return Path(__file__).with_name(f"catalog-hyperflare{suffix}.json")


CATALOG_PATH = catalog_path(platform.machine())


@lru_cache(maxsize=2)
def _catalog(path, modified):
    from hermes_cli.local_runtime import catalog
    doc = json.loads(path.read_bytes())
    entries = catalog._load_catalog(doc)
    _unique(entry.id for entry in entries)
    for model in doc["models"]:
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*-fast", model["id"]):
            raise ValueError("Invalid Fast ID")
        files = model["variants"][0]["files"]
        _unique(f["path"] for f in files)
        if files[0]["path"] != "model.safetensors" or files[0]["repo"] != model["repo"]:
            raise ValueError("Invalid HyperFlare primary file")
        for f in files:
            if (f["path"] not in ("model.safetensors", "publisher.json") or
                    not re.fullmatch(r"[\w-]+/[\w.-]+", f["repo"]) or
                    not re.fullmatch(r"[0-9a-f]{40}", f["revision"]) or
                    not re.fullmatch(r"[0-9a-f]{64}", f["sha256"])):
                raise ValueError("Invalid pinned HyperFlare asset")
    return {m["id"]: m for m in doc["models"]}, doc["hyperflare"]


def _read():
    try:
        return _catalog(CATALOG_PATH, CATALOG_PATH.stat().st_mtime_ns)
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Ignoring unusable HyperFlare catalog: %s", exc)
        return {}, {}


def validate_refresh(entries):
    """Reject an ambiguous stock refresh before it replaces the working catalog."""
    ids = stock_ids(entries)
    if directory():
        conflicts = ids.intersection(name.casefold() for name in _read()[0])
        if conflicts:
            raise ValueError(f"Stock IDs collide with HyperFlare: {sorted(conflicts)}")


def _index():
    from hermes_cli.local_runtime import catalog
    models, shared = _read()
    reserved = stock_ids(catalog.CATALOG)
    return {key: m for key, m in models.items() if key.casefold() not in reserved}, shared


def contains(name):
    return bool(name and directory() and name in _index()[0])


def candidates(budget):
    if not directory() or budget.platform != "win32" or not budget.gpu_pci_id:
        return {}
    arch = {"arm64": "aarch64", "aarch64": "aarch64", "amd64": "x86_64",
            "x86_64": "x86_64"}.get(platform.machine().lower())
    models, shared = _index()
    result = {}
    pci = budget.gpu_pci_id
    # Discrete recipes specify card capacity. UMA recipes use the CUDA pool after headroom.
    capacity = budget.usable_vram_bytes if budget.uma else budget.total_device_bytes
    for name, model in models.items():
        recipe = model["hyperflare"]["recipe"]
        req = recipe["requires"]
        artifact = shared["packages"]["hyperflare"]["artifacts"][0]
        matches = any(
            key in req["gpu"]["platform"] and int(gpu["vendor"], 16) == (pci & 0xffff) == 0x10de
            and (pci >> 16) in {int(v, 16) for v in gpu["pci_ids"]}
            for key, gpu in shared["platforms"].items())
        if (recipe["engine"] == "hyperflare" and matches and arch and artifact["arch"] == arch
                and "windows" in req["os"] and arch in req.get("arch", [arch])
                and req["gpu"].get("integrated", False) == budget.uma
                and capacity >= req["vram_mb_min"] * 1024**2):
            result[name] = recipe
    return result


def assets(name):
    models, shared = _index()
    return models[name], shared["packages"]["hyperflare"]


def load_body(name, recipe):
    model, package = assets(name)
    return {"model": name, "recipe": recipe["id"],
            "engine_dir": str(hyperflare_assets.engine_dir(package).resolve()),
            "model_path": str(hyperflare_assets.folder(model).resolve())}


def runtime_catalog(state, selected=None):
    """Translate the single Hermes catalog into the router's wire schema, retaining Fast IDs."""
    if selected and not hyperflare_assets.ready(*assets(selected)):
        raise RuntimeError("Download the Fast model in Hermes before loading it")
    models, shared = _index()
    doc = dict(shared, schema=1, models=[], checkpoints={})
    for name, model in models.items():
        ext = model["hyperflare"]
        recipe = ext["recipe"]
        core, *extras = model["variants"][0]["files"]
        required = dict(path=core["path"], size=core["size_bytes"], sha256=core["sha256"])
        extra = [dict(path=f["path"], size=f["size_bytes"], sha256=f["sha256"],
                      repo=f["repo"], revision=f["revision"]) for f in extras]
        required_files = [required]
        if ext.get("publisher_in_repo"):
            publisher, = extra
            required_files.append({k: publisher[k] for k in ("path", "size", "sha256")})
            extra = []
        doc["checkpoints"][recipe["checkpoint"]] = dict(
            ext["checkpoint"], repo=model["repo"], revision=core["revision"], required=required_files, extra=extra)
        doc["models"].append(dict(name=name, modalities=ext["modalities"], recipes=[recipe]))
    state.mkdir(parents=True, exist_ok=True)
    path = state / "catalog.flare.json"
    with NamedTemporaryFile(mode="w", dir=state, delete=False, encoding="utf8") as temp:
        json.dump(doc, temp)
    Path(temp.name).replace(path)
    return path


def merge(rows, budget):
    available = candidates(budget)
    merged = []
    for row in rows:
        name = row["id"] + "-fast"
        if name in available:
            req = available[name]["requires"]
            model, package = assets(name)
            total = hyperflare_assets.download_size(model, package)
            ready = hyperflare_assets.ready(model, package)
            fast = dict(id=name, model_id=name, hyperflare_fast=True,
                        display_name=model["display_name"],
                        description=row["description"],
                        recommended=row["recommended"], fits=True, downloaded=ready,
                        downloaded_model_id=name if ready else None,
                        size_bytes=total, size_label=f"{total / (1 << 30):.1f} GB", native_context=0,
                        native_context_label="", vision="image" in model["hyperflare"]["modalities"], mtp=False,
                        fit_summary=f'HyperFlare · {req["vram_mb_min"]:,} MB usable memory required')
            merged.append(fast)
        merged.append(row)
    return merged


def directory() -> Path | None:
    """Only opt in when the Windows distribution includes the server."""
    if sys.platform == "win32" and (SERVER_DIR / "llama-server.exe").is_file():
        return SERVER_DIR
    return None


def local_default(config):
    model = (config or {}).get("model") or {}
    if isinstance(model, dict) and str(model.get("provider", "")).strip().lower() in (
            "llamacpp", "llama.cpp", "llama-cpp"):
        return str(model.get("default") or model.get("name") or "").strip() or None
    return None


def selected(config=None):
    """Use only the current profile's default, except while its setup job is running."""
    pending = _PENDING.get()
    if pending is not None:
        return pending or None  # empty string explicitly selects stock
    if not directory():
        return None
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    name = local_default(config)
    if contains(name):
        from hermes_cli.local_runtime import hardware
        if name in candidates(hardware.probe_budget(planning=True)):
            return name
    return None


def switching():
    return _PENDING.get() is not None


@contextmanager
def route(target, stop):
    """Expose a pending choice only to this job until Hermes commits its default."""
    if not target and not directory():
        yield
        return
    from hermes_cli.local_runtime import bootstrap
    running = bootstrap.get_supervisor()
    previous = running.hyperflare_model if running is not None else selected()
    changed = previous != target
    if changed:
        stop()
    token = _PENDING.set(target or "")
    try:
        yield
    except Exception:
        if changed:
            stop()
        raise
    finally:
        _PENDING.reset(token)


def select_recipe(catalog, model):
    expected = assets(model)[0]["hyperflare"]["recipe"]["id"]
    rows = next((m["recipes"] for m in catalog["data"] if m["name"] == model), [])
    for row in rows:
        if not row.get("compatible"):
            continue
        if row["id"] == expected and row["engine"] == "hyperflare":
            return row
    raise RuntimeError(f"No compatible HyperFlare recipe for {model}. Check available memory and driver.")


def loaded(request, model, engine):
    for row in request("/models")["data"]:
        if row["id"] == model and row["status"]["value"] in ("loaded", "ready"):
            if row.get("engine") != engine:
                raise RuntimeError("HyperFlare loaded the wrong engine")
            return True
    return False


def activate(request, model, step):
    """Wait for real readiness before reporting success or changing the default."""
    try:
        recipe = select_recipe(request("/models/catalog"), model)
        if loaded(request, model, recipe["engine"]):
            return
        body = load_body(model, recipe)
        step("starting-server", "Loading HyperFlare")
        result = request("/models/load?wait=1", dict(body, ready_timeout_s=3600), 3900)
        if not result.get("success") or not loaded(request, model, recipe["engine"]):
            raise RuntimeError("The server did not confirm the requested HyperFlare engine")
    except HTTPError as exc:
        try:
            reason = json.loads(exc.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            reason = str(exc)
        raise RuntimeError(f"HyperFlare {exc.code}: {reason}") from exc
