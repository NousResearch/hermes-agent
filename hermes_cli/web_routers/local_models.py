"""Local-models dashboard routes — the desktop's window into the managed llama.cpp runtime.

Every payload carries plain-language, pre-formatted facts the UI shows verbatim
(what will this model do ON THIS MACHINE, how big is the download, what is the
runtime doing), never raw internals. Long jobs follow the repo's job pattern:
start-POST -> {job_id} -> GET poll with byte progress.
"""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import psutil
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from starlette.concurrency import run_in_threadpool

from hermes_cli import config as config_mod, web_deps
from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
from hermes_cli.web_routers._common import (
    _config_profile_scope, config_scoped_to_thread, config_write_allowed_or_409,
)
class _LazyModule:
    """Defer importing heavy local_runtime submodules until a local-models route is called."""

    __slots__ = ("_name", "_mod")

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", None)

    def _load(self):
        mod = object.__getattribute__(self, "_mod")
        if mod is None:
            import importlib
            mod = importlib.import_module(object.__getattribute__(self, "_name"))
            object.__setattr__(self, "_mod", mod)
        return mod

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._load(), attr)

    def __setattr__(self, attr: str, value: Any) -> None:
        setattr(self._load(), attr, value)

    def __delattr__(self, attr: str) -> None:
        delattr(self._load(), attr)


binaries = _LazyModule("hermes_cli.local_runtime.binaries")
bootstrap = _LazyModule("hermes_cli.local_runtime.bootstrap")
catalog = _LazyModule("hermes_cli.local_runtime.catalog")
context_policy = _LazyModule("hermes_cli.local_runtime.context_policy")
estimator = _LazyModule("hermes_cli.local_runtime.estimator")
growth = _LazyModule("hermes_cli.local_runtime.growth")
hardware = _LazyModule("hermes_cli.local_runtime.hardware")
hf_browse = _LazyModule("hermes_cli.local_runtime.hf_browse")
load_progress = _LazyModule("hermes_cli.local_runtime.load_progress")
presets = _LazyModule("hermes_cli.local_runtime.presets")
sideload = _LazyModule("hermes_cli.local_runtime.sideload")
supervisor = _LazyModule("hermes_cli.local_runtime.supervisor")

spawn_context_thread = web_deps.late("spawn_context_thread", "agent.memory_provider")
_state_endpoint = web_deps.late("_state_endpoint", "hermes_cli.local_runtime.endpoint")
child_query = web_deps.late("child_query", "hermes_cli.local_runtime.endpoint")
split_parts = web_deps.late("split_parts", "hermes_cli.local_runtime.gguf")
model_id_from_stem = web_deps.late("model_id_from_stem", "hermes_cli.local_runtime.gguf")

from hermes_cli.web_routers.files import _is_local_sensitive_path
from hermes_cli.web_server_files import _managed_files_policy, _path_is_under
from agent.i18n import t
import pm
recovery = _LazyModule("hermes_cli.local_runtime.recovery")
_stop_generation = web_deps.late("stop_generation", "hermes_cli.local_runtime.bootstrap")
from pm.filesystem import lock_path
from utils import atomic_write_text

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "Download": ("pm.downloader", "Download"),
    "DownloadPaused": ("pm.downloader", "DownloadPaused"),
    "Source": ("pm.downloader", "Source"),
    "SPLIT_PART_RE": ("hermes_cli.local_runtime.gguf", "SPLIT_PART_RE"),
    "model_id_from_stem": ("hermes_cli.local_runtime.gguf", "model_id_from_stem"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        import importlib
        val = getattr(importlib.import_module(target[0]), target[1])
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


logger = logging.getLogger(__name__)

router = APIRouter()

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_RUNNING: dict[str, dict[str, Any]] = {}
# One quickstart at a time: the job sequences installs, downloads, a server bounce and a config write — two
# racing runs would interleave all four. Held for the job's lifetime, released in the worker.
_QUICKSTART_LOCK = threading.Lock()
_LLAMACPP_PROVIDERS = ("llamacpp", "llama.cpp", "llama-cpp")
_SPLIT_PART_RE = r"-\d{5}-of-\d{5}"
_DOWNLOAD_PHASES = frozenset({"starting", "installing-runtime", "downloading-runtime", "downloading"})
# Trailing window the transfer rate averages over. Long enough that a bursty
# tick (a chunk flush, a mirror switch) doesn't spike the estimate, short
# enough that the number tracks what the link is doing NOW.
_RATE_WINDOW = 8.0
_RATE_MIN_ELAPSED = 0.5  # below this a two-sample slope is noise, not a rate
_SERVER_START_FAILED = "The local server could not start — check the local runtime logs"
_RESCAN_ENGINE_MISSING = (
    "The running local server does not list this model yet, and the selected llama.cpp runtime is missing. "
    "Choose Install runtime in the Hermes desktop app under Local models, or run "
    "`hermes model` → Local models in a terminal."
)


class RuntimeInstallBody(BaseModel):
    backend: Optional[str] = None   # None/auto -> detect


class ModelDownloadBody(BaseModel):
    model_id: str


class JobIdBody(BaseModel):
    job_id: str


class QuickstartBody(BaseModel):
    model_id: str | None = None   # default: the catalog's recommended entry


class ServerActionBody(BaseModel):
    action: str                 # "stop" | "start"


class ModelEjectBody(BaseModel):
    model_id: str


class ModelActivateBody(BaseModel):
    model_id: str               # exact variant id (a staged .gguf stem)


class BrowsedDownloadBody(BaseModel):
    repo: str
    paths: list[str]            # one GGUF, or every part of a split, in order


class SideloadBody(BaseModel):
    path: str                   # absolute path to a .gguf on this machine


def _human_gb(n: float) -> str:
    return f"{n / (1 << 30):.1f} GB"


def _k_label(tokens: int) -> str:
    return f"{tokens // 1024}K"


@contextlib.contextmanager
def _http_error(status: int, prefix: str = ""):
    """Map any exception to ``HTTPException(status, f"{prefix}{exc}")``."""
    try:
        yield
    except Exception as exc:
        raise HTTPException(status_code=status, detail=f"{prefix}{exc}") from exc


def _quiet(fn: Callable[[], Any], default: Any, *, warn: str | None = None, debug: str | None = None) -> Any:
    """``fn()`` or ``default`` on any exception — for garnish that must never 500. ``warn`` logs a
    warning with the exception (%s), ``debug`` a debug line with traceback; silent otherwise."""
    try:
        return fn()
    except Exception as exc:
        if warn:
            logger.warning(warn, exc)
        if debug:
            logger.debug(debug, exc_info=True)
        return default


# ── jobs ─────────────────────────────────────────────────────
def _job(kind: str, target: str, model_id: str | None = None) -> dict[str, Any]:
    job = {
        "job_id": uuid.uuid4().hex[:12], "kind": kind, "target": target,
        "model_id": model_id,       # catalog id for downloads; None otherwise
        "status": "running",        # running | paused | done | error
        "phase": "starting",        # human-readable step name
        "detail": "", "total_bytes": None, "done_bytes": 0, "started_at": time.time(), "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job["job_id"]] = job
    return job


def _rate_and_eta(samples: collections.deque[tuple[float, int]], done: int,
                  total: int | None) -> tuple[float | None, int | None]:
    """Transfer rate and remaining seconds from a trailing sample window.

    The rate is the slope across the window, not the last two ticks, so a
    burst reads as throughput rather than a spike. Anything that cannot be
    turned into an honest number (one sample, a window too short to divide
    by, a transfer that hasn't moved) reports unknown rather than a guess.
    """
    first_at, first_done = samples[0]
    elapsed = samples[-1][0] - first_at
    if elapsed < _RATE_MIN_ELAPSED or done <= first_done:
        return None, None
    rate = (done - first_done) / elapsed
    if total:
        return rate, max(0, round(max(0, total - done) / rate))
    return rate, None


def _record_rate(job: dict[str, Any], done: int) -> None:
    """Refresh the job's smoothed rate + ETA from the sample it just reported.

    Samples live on the running entry, not the job, so the wire payload stays
    the derived facts and the history dies with the transfer.
    """
    running = _RUNNING.get(job["job_id"])
    if running is None:
        return
    now = time.monotonic()
    samples = running.setdefault("samples", collections.deque())
    samples.append((now, done))
    while len(samples) > 1 and now - samples[0][0] > _RATE_WINDOW:
        samples.popleft()
    rate, eta = _rate_and_eta(samples, done, job.get("total_bytes"))
    if rate is None:
        job.pop("bytes_per_sec", None)
        job.pop("eta_seconds", None)
    else:
        job["bytes_per_sec"] = rate
        job["eta_seconds"] = eta


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    out = dict(job)
    out.pop("_stop_generation", None)
    out.pop("_restarted", None)
    running = _RUNNING.get(job["job_id"], {})
    pause = running.get("pause")
    out["pause_requested"] = bool(pause is not None and pause.is_set() and out["status"] == "running")
    out["can_pause"] = bool(pause is not None and out["status"] == "running"
                            and out["phase"] in _DOWNLOAD_PHASES and not out["pause_requested"])
    out["can_resume"] = out["status"] == "paused" and "resume" in running
    if out["total_bytes"]:
        out["percent"] = min(100, round(out["done_bytes"] / out["total_bytes"] * 100))
    # A rate and ETA describe a transfer in motion; a parked or settled job
    # would otherwise freeze a stale speed that reads as the live one.
    if out["status"] != "running":
        out.pop("bytes_per_sec", None)
        out.pop("eta_seconds", None)
    return out


def _check_job_pause(job: dict[str, Any]) -> None:
    pause = _RUNNING.get(job["job_id"], {}).get("pause")
    if pause is not None and pause.is_set():
        from pm.downloader import DownloadPaused
        raise DownloadPaused("download paused")


def _step(job: dict[str, Any], phase: str, detail: str) -> None:
    with _JOBS_LOCK:
        if job.get("phase") in _DOWNLOAD_PHASES and phase not in _DOWNLOAD_PHASES:
            _check_job_pause(job)
        job["phase"] = phase
        job["detail"] = detail


def _finish(job: dict[str, Any], detail: str) -> None:
    # The worker publishes terminal status after releasing its resources.
    _step(job, "done", detail)


def _spawn_job(job: dict[str, Any], name: str, body: Callable[[], None], *, fail_msg: str | None = None,
               on_exit: Callable[[], None] | None = None, download_label: str | None = None,
               resumable: bool = False, profile: Optional[str] = None) -> None:
    """One worker per job. Pauses retain ownership; terminal outcomes release it."""
    guard = threading.Lock()
    pause = threading.Event()

    def _run():
        from pm.downloader import DownloadPaused
        status = "done"
        try:
            body()
            if download_label is not None:
                _finish(job, f"{download_label} ready")
                _refresh_runtime("post-download runtime refresh skipped", profile)
        except DownloadPaused:
            status = "paused"
        except Exception as exc:
            if fail_msg:
                logger.warning(fail_msg, exc)
            status = "error"
            job["error"] = str(exc)
        finally:
            try:
                if status != "paused" and on_exit is not None:
                    on_exit()
            finally:
                with _JOBS_LOCK:
                    if status != "paused":
                        _RUNNING.pop(job["job_id"], None)
                    job["status"] = status
                    guard.release()

    def start(*, initial: bool = False) -> bool:
        if not guard.acquire(blocking=False):
            return False
        with _JOBS_LOCK:
            if not initial and job["status"] != "paused":
                guard.release()
                return False
            pause.clear()
            # A resume starts a fresh window: the gap parked in the queue
            # would otherwise read as a rate of roughly zero bytes/sec.
            running = _RUNNING.get(job["job_id"])
            if running is not None:
                running.pop("samples", None)
            job["status"] = "running"
            job["error"] = None
        try:
            spawn_context_thread(_run, name=name).start()
        except Exception:
            _RUNNING.pop(job["job_id"], None)
            if on_exit is not None:
                on_exit()
            job["status"] = "error"
            guard.release()
            raise
        return True

    if resumable:
        _RUNNING[job["job_id"]] = {"resume": start, "pause": pause}
    start(initial=True)


# ── runtime / router plumbing ────────────────────────────────
def _has_installed_engine(config: dict | None) -> bool:
    section = (config or {}).get("local_runtime") or {}
    return binaries.installed_engine(section.get("backend", "auto")) is not None


def _refresh_runtime(skip_msg: str, profile: Optional[str] = None, *, require_engine: bool = True) -> None:
    """Bounce a running router so it rescans the models dir (it only scans at spawn).
    Never raises — the file operation already succeeded."""
    def refresh() -> None:
        # A resumed download may finish on a different request's worker.
        # Stop must not land between the refresh's shutdown and forced restart.
        # Preserve an incumbent server when adding a model without an installed engine;
        # delete still stops a server that may still hold the unlinked file.
        with _config_profile_scope(profile), _server_control():
            if require_engine and not _has_installed_engine(config_mod.load_config_readonly()):
                return
            bootstrap.refresh_local_runtime()

    _quiet(refresh, None, debug=skip_msg)


def _router_request(endpoint: dict[str, Any], path: str, *, timeout: float, payload: dict | None = None) -> Any:
    """Call the local router (base_url minus ``/v1``) with its bearer key; GET (no payload) -> parsed JSON, POST -> None."""
    headers = {"Authorization": f"Bearer {endpoint.get('api_key', '')}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = urllib.request.Request(endpoint["base_url"].rsplit("/v1", 1)[0] + path, data=data, headers=headers,
                                 method="POST" if payload is not None else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return None if payload is not None else json.loads(r.read())


def _load_config() -> dict:
    """Read-only config for status/garnish paths that must render degraded, never 500."""
    return _quiet(config_mod.load_config_readonly, {})


def _runtime_section() -> dict:
    return (_load_config() or {}).get("local_runtime") or {}


def _set_runtime_enabled(enabled: bool) -> dict:
    """Persist ``local_runtime.enabled`` and return the config written."""
    # Runs on quickstart/activate/stop job threads; the RMW span races the dashboard's
    # debounced PUT /api/config autosave without the lock.
    with CONFIG_MUTATION_LOCK:
        config_write_allowed_or_409("save the local runtime setting")
        config = config_mod.load_config()
        config.setdefault("local_runtime", {})["enabled"] = enabled
        config_mod.save_config(config)
    return config


def _runtime_target(requested: str | None = None) -> tuple[str, str]:
    """Resolve only reviewed PM artifacts; hardware work stays off the event loop."""
    section = _runtime_section()
    backend = requested or section.get("backend", "auto")
    with _http_error(400):
        backend = binaries.resolve_backend(backend)
        return binaries.pinned_tag(backend), backend


def _engine_too_old(min_engine: str) -> bool:
    if not min_engine:
        return False
    requested = _runtime_section().get("backend", "auto")
    engine = binaries.installed_engine(requested)
    tag = engine.tag if engine is not None else _runtime_target()[0]
    return int(tag.removeprefix("b")) < int(min_engine.removeprefix("b"))


def _eligible_entries():
    """Catalog entries this engine can activate today (engine-gated ones can't be the recommendation either)."""
    return tuple(e for e in catalog.CATALOG if not _engine_too_old(e.min_engine))


def _entry_or_404(model_id: str):
    entry = catalog.catalog_by_id().get(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown model {model_id}")
    return entry


def _start_local_server(config: dict, fail_detail: str):
    """Force-start the local server; raise ``fail_detail`` when neither we nor another process ended up serving."""
    # ensure_local_runtime stops an orphaned state-file server with stale presets before checking
    # installed_engine; keep the incumbent serving when the selected profile has no replacement.
    if bootstrap.get_supervisor() is None and _state_endpoint() is not None and not _has_installed_engine(config):
        return None
    sup = bootstrap.ensure_local_runtime(config, force=True)
    if sup is None and _state_endpoint() is None:
        if hint := binaries.missing_engine_hint(config):
            raise binaries.BinaryResolutionError(hint)
        raise RuntimeError(fail_detail)
    return sup


def _ensure_server(job: dict[str, Any], config: dict, model_id: str, *, fail_detail: str, skip_msg: str) -> None:
    """Start the local server if needed and self-heal a stale router: the model list is spawn-only, so a
    server started before ``model_id`` finished downloading can't serve it — bounce it when it doesn't know it."""
    _step(job, "starting-server", "Starting the local server")
    sup = _start_local_server(config, fail_detail)

    def rescan_if_unknown(read_known: Callable[[], dict[str, Any]]) -> None:
        known = _quiet(read_known, None, debug=skip_msg)
        if known is None or model_id in known:
            return
        if not _has_installed_engine(config):
            raise binaries.BinaryResolutionError(_RESCAN_ENGINE_MISSING)
        job["detail"] = "Refreshing the local server"
        _quiet(bootstrap.refresh_local_runtime, None, debug=skip_msg)

    if sup is not None:
        rescan_if_unknown(sup.models)
        return
    # A server owned by another process: ensure_local_runtime returned None, so the supervisor
    # path above never ran — but the same spawn-only listing gap applies. Probe the live
    # listing through the persisted endpoint and bounce when it lacks the model.
    endpoint = _state_endpoint()
    if endpoint is not None:

        def _known_models() -> dict[str, Any]:
            data = (_router_request(endpoint, "/models", timeout=10) or {}).get("data", [])
            return {m.get("id"): m for m in data}

        rescan_if_unknown(_known_models)


def _assign_default(job: dict[str, Any], model_id: str) -> None:
    """Make ``model_id`` the main model via the same machinery as /api/model/set."""
    _step(job, "setting-default", "Making it your default")
    web_deps.late("_apply_model_assignment_sync", "hermes_cli.web_server_config")("main", "llamacpp", model_id, "", "", "")


# ── downloads: ranged parallel streams ───────────────────────
def _hf_url(repo: str, path: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


def _model_id_for(gguf: Path) -> str:
    """Variant model id for a staged file (strips split-part suffixes)."""
    return re.sub(_SPLIT_PART_RE + "$", "", gguf.stem)


def _variant_files_on_disk(model_id: str) -> list[Path]:
    """Every local file of a staged model: all split parts plus catalog-declared assets (mmproj/draft/MTP head) when present."""
    files = [p for p in bootstrap.models_dir().glob("*.gguf") if _model_id_for(p) == model_id]
    hit = catalog.find_entry_for_model(model_id)
    assets = (hit[0].mmproj, hit[0].draft, hit[0].mtp_head) if hit is not None else ()
    files += [bootstrap.assets_dir() / a.local_name for a in assets
              if a is not None and (bootstrap.assets_dir() / a.local_name).exists()]
    return files


def _download_plan(entry, variant) -> list:
    """Everything a variant needs: split parts + mmproj/draft/MTP head assets, as (url, dest, bytes) tuples."""
    plan = [(_hf_url(entry.repo, a.path, a.revision), bootstrap.models_dir() / a.local_name, a.size_bytes)
            for a in variant.files]
    plan += [(_hf_url(a.repo or entry.repo, a.path, a.revision), bootstrap.assets_dir() / a.local_name, a.size_bytes)
             for a in (entry.mmproj, entry.draft, entry.mtp_head) if a is not None]
    return plan


def _missing_drafts(engine_tag: str) -> list:
    """Download-plan rows for the DFlash drafts of downloaded models that ``engine_tag`` can load
    but that aren't on disk: models downloaded before their draft joined the catalog."""
    staged = set(bootstrap.staged_model_ids())
    build = int(engine_tag.removeprefix("b"))
    plan = []
    for entry in catalog.CATALOG:
        asset = entry.draft
        if asset is None or entry.draft_spec_type != "draft-dflash":
            continue
        if not any(v.model_id in staged for v in entry.variants):
            continue
        if entry.draft_min_engine and build < int(entry.draft_min_engine.removeprefix("b")):
            continue
        dest = bootstrap.assets_dir() / asset.local_name
        if not dest.is_file():
            plan.append((_hf_url(asset.repo or entry.repo, asset.path, asset.revision), dest, asset.size_bytes))
    return plan


def _run_download_plan(job: dict[str, Any], plan: list, label: str, entry=None) -> None:
    """The downloader counts completed files and every part of this plan. A catalog entry's draft
    downloads last and only speeds generation up, so a draft that fails costs the model nothing."""
    draft = bootstrap.assets_dir() / entry.draft.local_name if entry is not None and entry.draft else None
    required = [row for row in plan if row[1] != draft]
    _step(job, "downloading", f"Downloading {label}")
    _download_job(job, required)
    optional = [row for row in plan if row[1] == draft]
    if optional:
        with _JOBS_LOCK:
            job.update(done_bytes=0, total_bytes=None, ranges={})
        _step(job, "downloading", "Downloading the draft model that speeds up generation")
        _download_optional(job, optional)


def _download_progress_hook(job: dict[str, Any]):
    def tick(done: int, total: int, ranges: dict) -> None:
        with _JOBS_LOCK:
            job.update(done_bytes=done, total_bytes=total or None, ranges=ranges)
            _record_rate(job, done)
    return tick


def _download_job(job: dict[str, Any], plan) -> None:
    """Model bytes use the same resumable transfer as pinned PM archives."""
    mod = sys.modules[__name__]
    download_cls = getattr(mod, "Download")
    source_cls = getattr(mod, "Source")
    running = _RUNNING.get(job["job_id"], {})
    dl = download_cls([source_cls(url, dest) for url, dest, _ in plan], pause_event=running.get("pause"))
    dl.run(progress=_download_progress_hook(job))


def _download_optional(job: dict[str, Any], plan) -> bool:
    """Download files that only speed generation up, such as a DFlash draft. A failure leaves the
    model running without them, so it is logged instead of failing the job; a pause still pauses."""
    from pm.downloader import DownloadPaused
    try:
        _download_job(job, plan)
    except DownloadPaused:
        raise
    except (RuntimeError, OSError) as exc:  # the downloader's transfer, hash and rename failures, and disk errors
        logger.warning("optional download failed; continuing without it: %s", exc)
        return False
    return True


def _loaded_models(running: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Resident models right now, plus how each is placed (granted window from the child, spill facts from
    the preset decision) — the difference between 'fast' and 'why is my CPU busy', so it must be inspectable.
    'loading' is its own state (a 20-GB load in flight is the most important thing the pane can show)."""
    data = _router_request(running, "/models", timeout=3)
    loaded = {m["id"]: m.get("status", {}).get("value", "unknown") for m in data.get("data", [])
              if m.get("status", {}).get("value") in ("loaded", "ready", "loading")}
    placement: dict[str, Any] = {}
    decisions = presets.read_preset_decisions()
    for model_id, state in loaded.items():
        facts: dict[str, Any] = {}
        plan = decisions.get(model_id)
        if plan is not None:
            facts.update(window=plan.window, window_label=_k_label(plan.window), spilled=plan.spilled)
        n_ctx = state in ("loaded", "ready") and _quiet(
            lambda: _router_request(running, f"/props?{child_query(model_id)}", timeout=3)
            .get("default_generation_settings", {}).get("n_ctx"), None)
        if n_ctx:
            facts.update(granted_window=int(n_ctx), granted_window_label=_k_label(int(n_ctx)))
        if facts:
            placement[model_id] = facts
    return loaded, placement


def _staged_row(gguf: Path) -> dict[str, Any] | None:
    model_id = _model_id_for(gguf)
    # A split model is every part on disk; its first file can be a metadata stub of a few MB.
    # Discovery is only a snapshot: volumes and individual shards can disappear before sizing.
    try:
        from hermes_cli.local_runtime.gguf import SPLIT_PART_RE
        parts = split_parts(gguf) or [gguf]
        split = SPLIT_PART_RE.search(gguf.name)
        if split is not None and len(parts) != int(split.group(2)):
            logger.warning("local model unavailable: %s has missing split parts", gguf)
            return None
        size = sum(p.stat().st_size for p in parts)
    except OSError as exc:
        logger.warning("local model unavailable: %s: %s", gguf, exc)
        return None
    return {"id": model_id, "size_bytes": size, "size_label": _human_gb(size)}


def _active_llamacpp_model_id() -> str | None:
    """The active main model when it is one of ours (config authority: the model.provider + model.default
    that /api/model/set writes)."""
    def read() -> str | None:
        model_section = (_load_config() or {}).get("model") or {}
        if str(model_section.get("provider", "")).strip().lower() in _LLAMACPP_PROVIDERS:
            return str(model_section.get("default") or model_section.get("name") or "").strip() or None
        return None

    return _quiet(read, None)


@router.get("/api/local-models/status")
def local_models_status(profile: Optional[str] = None, request: Request = None):
    with _config_profile_scope(profile):
        return _local_models_status(request)


def _local_models_status(request: Request = None):
    """Cheap, immediate: config state + installed runtime + staged models + supervisor state (GPU facts live
    in /hardware). Sync def on purpose: blocking urlopen/scans run in the threadpool."""
    section = _runtime_section()
    engine = binaries.installed_engine(section.get("backend", "auto"))
    runtime_backend = engine.backend if engine is not None else None
    configured_tag = binaries.pinned_tag(runtime_backend) if runtime_backend else _runtime_target()[0]
    tag = engine.tag if engine is not None else configured_tag
    current = pm.installed_package(binaries.BACKEND_PACKAGES[runtime_backend]) if runtime_backend else None
    # The pane must list models from the old per-profile layout even while the runtime is off.
    _quiet(bootstrap.adopt_legacy_models, [], warn="legacy model adoption failed: %r")
    mdir = bootstrap.models_dir()
    running = _state_endpoint()
    # Resident models from the live router ({} when down): Loaded pills + eject. A failed read is never
    # silent: an empty dict here renders as 'Not in memory' on a machine whose VRAM is visibly full.
    loaded, placement = ({}, {}) if running is None else _quiet(
        lambda: _loaded_models(running), ({}, {}), warn="loaded-models read failed: %r")
    loading = _quiet(load_progress.get_loading_progress, {})
    payload = {
        "enabled": bool(section.get("enabled")), "tag": tag, "configured_tag": configured_tag,
        "update_available": bool(section.get("enabled") and engine is not None and current is None),
        "runtime_installed": runtime_backend is not None, "runtime_backend": runtime_backend,
        "server_running": running is not None, "server_base_url": (running or {}).get("base_url"),
        "active_model_id": _active_llamacpp_model_id(), "loaded_models": loaded,
        # Live load progress per model (SSE-fed): {model_id: {stage, value, percent}}.
        # The chat's loading bar and the picker rows poll this; garnish, never a 500.
        "loading": loading,
        "placement": placement,
        "models": [row for gguf in bootstrap.staged_models() if (row := _staged_row(gguf)) is not None]
        if mdir.exists() else [],
        "models_dir": str(mdir),
    }
    if request is None:
        return payload
    from hermes_cli.web_routers.sessions import _conditional_list_response
    return _conditional_list_response(request, payload)


# ── hardware: what this machine can do ───────────────────────
def _nvidia_smi_facts() -> dict:
    """GPU identity + live utilization (NVIDIA only; other vendors degrade to {} and the UI hides those readouts).

    The flat fields are the first card's, which is also the one models are fitted to; ``gpus`` is every card,
    only on a host with several. Both come from ONE shared read, hidden on Windows (#101895, #120262): one
    slower than the cache's TTL is not reused, so a second call here would start nvidia-smi again."""
    cards = hardware.nvidia_cards()
    query = hardware._cached_nvidia_gpu_query(cards=cards)
    facts = {} if query is None else dict(
        gpu_name=query["gpu_name"],
        gpu_util_percent=query["gpu_util_percent"],
        vram_used_bytes=query["used_bytes"],
    )
    listed = [card for card in cards if card is not None]
    if len(listed) > 1:
        facts["gpus"] = [{
            "index": card["index"], "name": card["gpu_name"], "util_percent": card["gpu_util_percent"],
            "vram_used_bytes": card["used_bytes"], "vram_total_bytes": card["total_bytes"],
        } for card in listed]
    return facts


_HARDWARE_CACHE_LOCK = threading.Lock()
_HARDWARE_CACHE: Optional[tuple[float, dict[str, Any]]] = None
_HARDWARE_CACHE_TTL_SECONDS = 3.0
_CATALOG_CACHE_LOCK = threading.Lock()
_CATALOG_CACHE: Optional[tuple[float, dict[str, Any]]] = None
_CATALOG_CACHE_TTL_SECONDS = 5.0
_DEFAULT_NVIDIA_SMI = _nvidia_smi_facts
_DEFAULT_PROBE_BUDGET: Any = None
_DEFAULT_STAGED_MODEL_IDS: Any = None
_DEFAULT_INSTALLED_ENGINE: Any = None


def _ensure_local_model_defaults() -> None:
    global _DEFAULT_PROBE_BUDGET, _DEFAULT_STAGED_MODEL_IDS, _DEFAULT_INSTALLED_ENGINE
    if _DEFAULT_PROBE_BUDGET is None:
        from hermes_cli.local_runtime import binaries as _bin, bootstrap as _boot, hardware as _hw
        _DEFAULT_PROBE_BUDGET = _hw.probe_budget
        _DEFAULT_STAGED_MODEL_IDS = _boot.staged_model_ids
        _DEFAULT_INSTALLED_ENGINE = _bin.installed_engine


def _invalidate_local_models_catalog_cache() -> None:
    global _CATALOG_CACHE
    with _CATALOG_CACHE_LOCK:
        _CATALOG_CACHE = None


@router.get("/api/local-models/hardware")
def local_models_hardware(profile: Optional[str] = None):
    """The budget as plain facts, polled by the pane and statusbar. Sync def: shells out to nvidia-smi — threadpool."""
    global _HARDWARE_CACHE
    _ensure_local_model_defaults()
    use_cache = (not profile and hardware.probe_budget is _DEFAULT_PROBE_BUDGET
                 and _nvidia_smi_facts is _DEFAULT_NVIDIA_SMI)
    if use_cache:
        now = time.monotonic()
        with _HARDWARE_CACHE_LOCK:
            if _HARDWARE_CACHE is not None and (now - _HARDWARE_CACHE[0]) < _HARDWARE_CACHE_TTL_SECONDS:
                return dict(_HARDWARE_CACHE[1])
    # The device is shared, but a profile pinned to CPU budgets against RAM.
    with _config_profile_scope(profile):
        budget = hardware.probe_budget()
    ram_total, ram_avail = hardware._ram_bytes()
    out = {
        "uma": budget.uma, "vram_total_bytes": budget.total_device_bytes, "vram_usable_bytes": budget.usable_vram_bytes,
        "ram_total_bytes": ram_total, "ram_available_bytes": ram_avail, "vram_label": _human_gb(budget.total_device_bytes),
        "gpu_name": None, "gpu_util_percent": None, "vram_used_bytes": None,
    }
    # The CPU engine's budget is system RAM: the card's memory reading would be set against it.
    if not budget.cpu_engine:
        out.update(_quiet(_nvidia_smi_facts, {}))
    if use_cache:
        with _HARDWARE_CACHE_LOCK:
            _HARDWARE_CACHE = (time.monotonic(), dict(out))
    return out


# ── catalog: priced for THIS machine before download ─────────
_QUANT_REASONS = {
    "best-large-window": ("Recommended build ({quant}) — the quant class this engine is optimized for; "
                          "runs fully on your GPU with a large context window"),
    "best-fits": ("Recommended build ({quant}) — the quant class this engine is optimized for; "
                  "runs fully on your GPU"),
}
_QUANT_REASON_COMPACT = "Compact build sized for this machine ({quant}) — larger than GPU memory, runs slower"


def _installed(entry, variant) -> bool:
    """Every file the variant needs is on disk. The draft is optional: a model downloaded before
    its draft joined the catalog stays downloaded."""
    return all(((bootstrap.models_dir() if f in variant.files else bootstrap.assets_dir())
                / f.local_name).is_file() for f in entry.install_files(variant))


def _catalog_row(entry, budget, recommended, recommended_reason, staged_ids) -> dict[str, Any]:
    choice = catalog.select_variant(entry, budget)
    # Any variant of this family on disk counts as downloaded.
    dl = next((v for v in entry.variants if v.model_id in staged_ids and _installed(entry, v)), None)
    row: dict[str, Any] = {
        "id": entry.id, "display_name": entry.display_name, "description": entry.description,
        "native_context": entry.n_ctx_train, "native_context_label": _k_label(entry.n_ctx_train),
        "recommended": entry.id == recommended,
        "recommended_reason": recommended_reason if entry.id == recommended else None,
        "downloaded": dl is not None, "downloaded_model_id": dl.model_id if dl else None,
        "downloaded_quant": dl.quant if dl else None, "mtp": entry.mtp_capable, "vision": entry.mmproj is not None,
        # Day-0 architectures need the llama.cpp release where their support landed: True gates
        # download/activate until the engine updates, but the row still renders (visible + explained beats hidden).
        "needs_engine": _engine_too_old(entry.min_engine),
        "min_engine": entry.min_engine or None,
    }
    if choice is None:
        smallest = min(entry.variants, key=lambda v: v.size_bytes)
        smallest_total = entry.download_bytes(smallest)
        row.update({
            "fits": False, "size_bytes": smallest_total, "size_label": _human_gb(smallest_total),
            "fit_summary": "Needs more memory than this machine has",
            "fit_detail": (f"even the most compact build ({smallest.quant}, {_human_gb(smallest_total)}) "
                           "exceeds GPU + system memory"),
        })
        return row

    variant = choice.variant
    decision = entry.launch_plan(variant, budget).decision
    download_total = entry.download_bytes(variant)
    row.update({
        "fits": True, "model_id": variant.model_id, "quant": variant.quant,
        "quant_validated": variant.validated, "size_bytes": download_total,
        "size_label": _human_gb(download_total), "variant_count": len(entry.variants),
        "quant_reason": _QUANT_REASONS.get(choice.reason_key, _QUANT_REASON_COMPACT).format(quant=variant.quant),
    })
    if isinstance(decision, estimator.PhysicsRefusal):
        row["fit_summary"] = row["quant_reason"]
        return row
    row.update(start_window=decision.window, start_window_label=_k_label(decision.window), spilled=decision.spilled)
    if decision.window >= entry.n_ctx_train:
        shape = f"runs at its full {row['native_context_label']} context"
    else:
        shape = f"starts at {row['start_window_label']} and grows toward {row['native_context_label']} as you use it"
    row["fit_summary"] = shape + (" (larger than your GPU memory — runs slower)" if decision.spilled else "")
    return row


@router.get("/api/local-models/catalog")
def local_models_catalog(profile: Optional[str] = None):
    with _config_profile_scope(profile):
        return _local_models_catalog()


def _local_models_catalog():
    """Every entry answers up front: how big is the download, will it fit, what context/speed shape will I
    get. The row advertises the BEST build for this machine (highest quality fully on GPU at the 64K floor;
    else the smallest that works, spilled and priced). No entry is hidden; unaffordable models show WHY.
    Sync def: blocking I/O -> threadpool."""
    global _CATALOG_CACHE
    # Serve the in-memory catalog; a TTL-gated background fetch lands new entries for the next call
    # (day-0 models without an app release).
    catalog.refresh_catalog_soon()
    _ensure_local_model_defaults()
    use_cache = (
        hardware.probe_budget is _DEFAULT_PROBE_BUDGET
        and bootstrap.staged_model_ids is _DEFAULT_STAGED_MODEL_IDS
        and binaries.installed_engine is _DEFAULT_INSTALLED_ENGINE
    )
    if use_cache:
        now = time.monotonic()
        with _CATALOG_CACHE_LOCK:
            if _CATALOG_CACHE is not None and (now - _CATALOG_CACHE[0]) < _CATALOG_CACHE_TTL_SECONDS:
                return _CATALOG_CACHE[1]
    # Planning budget: machine capacity, not live-free VRAM — a loaded model must not make every row unaffordable.
    budget = hardware.probe_budget(planning=True)
    # The reason key ships with the row so the Recommended badge's tooltip is the branch that actually
    # fired, not a re-derivation that can drift.
    recommended, recommended_reason = catalog.recommended_entry(
        budget, _eligible_entries(), backend=_runtime_section().get("backend", "auto")) or (None, None)
    recommended_id = recommended.id if recommended is not None else None
    # Completeness-checked staging (split parts all present) — same answer the picker and router see, so a
    # mid-download model never reads as downloaded.
    staged_ids = set(bootstrap.staged_model_ids())
    res = {"models": [_catalog_row(e, budget, recommended_id, recommended_reason, staged_ids) for e in catalog.CATALOG]}
    if use_cache:
        with _CATALOG_CACHE_LOCK:
            _CATALOG_CACHE = (time.monotonic(), res)
    return res


# ── runtime install (job) ────────────────────────────────────
def _runtime_progress_hook(job: dict[str, Any]):
    """PM owns byte accounting; stages describe work without resetting it."""
    phases = {
        "download": ("downloading-runtime", "Downloading the local engine"),
        "unpack": ("unpacking-runtime", "Unpacking the local engine"),
        "verify": ("verifying-runtime", "Verifying the local engine"),
    }

    def hook(stage: str, done: int, total: int, label: str) -> None:
        phase, detail = phases[stage]
        _step(job, phase, detail + (f" ({label})" if label else ""))
    return hook


def _install_engine_job(job: dict[str, Any], backend: str):
    if binaries.installed_engine(backend, allow_outdated=False) is None:
        _server_in_target(backend)  # refuse before the download, not after it
    _step(job, "installing-runtime", "Preparing the pinned local engine")
    progress = _runtime_progress_hook(job)
    with _server_off_its_folder(job, backend) as release:
        def hook(stage: str, *args: Any) -> None:
            progress(stage, *args)
            if stage == "verify":  # PM waits for this call; the next thing it does is swap the folder
                release()

        return binaries.ensure_engine(
            backend, progress=hook,
            download_progress=_download_progress_hook(job),
            pause_event=_RUNNING[job["job_id"]]["pause"],
        )


def _server_in_target(backend: str) -> dict[str, Any] | None:
    """How to start the server again when it runs from the folder PM is about to replace, else None.

    Raises when another live Hermes runs it: only that process may stop its server.
    """
    package = pm.get_package(binaries.BACKEND_PACKAGES[backend])
    entry = package.store_entry(binaries.pinned_tag(backend).removeprefix("b"), pm.current_target())
    folder = (pm.paths.writable_store_root() / entry).resolve()
    own = bootstrap.get_supervisor()
    state = recovery.read_state()
    proc = recovery.recorded_process(state)
    recorded = proc is not None and Path(state["executable"]).resolve().is_relative_to(folder)
    ours = own is not None and own.proc is not None and proc is not None and proc.pid == own.proc.pid
    if recorded and not ours and not recovery._owner_is_dead(state):
        # Owned by this process but no longer supervised: an earlier stop of it failed.
        raise RuntimeError(t("local_models.stop_failed" if state["owner_pid"] == os.getpid()
                             else "local_models.engine_in_use"))
    if own is not None and own.binary.resolve().is_relative_to(folder):
        return {"backend": backend, "port": own.port, "models_max": own.models_max}
    if not recorded:
        return None
    argv = proc.cmdline()
    return {"backend": backend, "port": urllib.parse.urlsplit(state["base_url"]).port,
            "models_max": int(argv[argv.index("--models-max") + 1])}


def _answers(port: int) -> bool:
    endpoint = _state_endpoint()
    return (endpoint is not None and urllib.parse.urlsplit(endpoint["base_url"]).port == port
            and _quiet(lambda: _router_request(endpoint, "/health", timeout=5), None) is not None)


def _start_as_before(served: dict[str, Any]) -> None:
    """Start the server with the settings it ran with, not this profile's; raises unless it answers."""
    config = {"local_runtime": {"backend": served["backend"], "port": served["port"]}}
    if (not _answers(served["port"])  # it never stopped
            and bootstrap.ensure_local_runtime(config, force=True, models_max=served["models_max"]) is None):
        raise RuntimeError(t("local_models.restart_failed"))


_STOP_WAIT_S = 10


def _stop_and_confirm() -> None:
    """Stop our own server or an orphan; raises while any of its processes is still there."""
    own = bootstrap.get_supervisor()
    if own is None:
        root = recovery.recorded_process(recovery.read_state())
    else:
        # The number of a crashed server is free for reuse: never wait for a stranger.
        alive = own.proc is not None and own.proc.poll() is None
        root = _quiet(lambda: psutil.Process(own.proc.pid), None) if alive else None
    tree = [] if root is None else [root, *_quiet(lambda: root.children(recursive=True), [])]
    if own is None:
        bootstrap._stop_state_server()
    else:
        bootstrap.shutdown_local_runtime()
    _, alive = psutil.wait_procs(tree, timeout=_STOP_WAIT_S)
    if any(_quiet(proc.status, None) != psutil.STATUS_ZOMBIE for proc in alive):
        raise RuntimeError(t("local_models.stop_failed"))


@contextlib.contextmanager
def _no_server_starts():
    """No Hermes process starts a server inside this block, except this thread. Turn off waits for its end."""
    with _server_control(), bootstrap._cross_process_boot_lock() as held:
        if not held:
            raise RuntimeError(_STILL_CHANGING)
        yield


@contextlib.contextmanager
def _server_off_its_folder(job: dict[str, Any], backend: str):
    """Yield ``release()``, which stops a server running from the very folder the install replaces.

    The same llama.cpp version gets a new pin when its archives do (signed copies, an added
    library), and PM swaps it in under the same folder name. Windows refuses to move a folder a
    process runs from (WinError 32, #178198). The download still happens with the server up. From
    ``release()`` on nothing can start from the folder, until the server is back on the new build,
    or on the old one when the install failed.
    """
    served: list[dict[str, Any] | None] = []
    with contextlib.ExitStack() as locks:
        def release() -> None:
            if served:
                return
            locks.enter_context(_no_server_starts())
            served.append(_server_in_target(backend))
            if served[0] is not None:
                _stop_and_confirm()

        try:
            yield release
        except Exception as exc:
            try:
                if served and served[0] is not None:
                    _start_as_before(served[0])
            except (RuntimeError, OSError) as failed:
                raise RuntimeError(f"{exc}\n{failed}") from exc
            raise
        if served and served[0] is not None:
            _start_as_before(served[0])
            job["_restarted"] = True


_STILL_CHANGING = "The local server is still changing state. Try again in a moment."


@contextlib.contextmanager
def _server_control():
    # CLI and Desktop can race in separate processes. Serialize the decision through
    # supervisor publication, never the download or a wait under the config lock.
    fd = lock_path(supervisor.state_path().with_suffix(".control.lock"), timeout=130, create_dir=True)
    if fd is None:
        raise RuntimeError(_STILL_CHANGING)
    try:
        yield
    finally:
        os.close(fd)


@_server_control()
def _resume_after_install(job: dict[str, Any], engine: binaries.Engine) -> None:
    # An upgrade can remove the bundled engine but leave the user's setup intact.
    # Re-read their intent after the download; never turn a stopped runtime back on.
    config = config_mod.load_config_readonly()
    section = config.get("local_runtime") or {}
    if job["_stop_generation"] != _stop_generation() or not section.get("enabled") or not bootstrap.staged_models():
        return
    if bootstrap.get_supervisor() is not None or _state_endpoint() is not None:
        return
    if binaries.installed_engine(section.get("backend") or "auto") != engine:
        return
    _step(job, "starting-server", "Starting the local server")
    if bootstrap.ensure_local_runtime(config) is None and _state_endpoint() is None:
        raise RuntimeError("The runtime is installed, but the local server could not start. Try Turn on in Local models.")


@router.post("/api/local-models/runtime/install")
def local_models_runtime_install(body: RuntimeInstallBody, profile: Optional[str] = None):
    # One snapshot covers preflight, pause/resume and the CLI's subsequent activation.
    with _http_error(502):
        stop_generation = _stop_generation()
    with _config_profile_scope(profile):
        # Match status: auto may already serve a fallback, not the preferred build we're installing.
        requested = body.backend or _runtime_section().get("backend") or "auto"
        tag, backend = _runtime_target(requested)
        previous = binaries.installed_engine(requested)
        was_current = previous is None or binaries.installed_engine(backend, allow_outdated=False) is not None

    job = _job("runtime-install", f"llama.cpp {tag} ({backend})")
    job["_stop_generation"] = stop_generation
    # Survives a pause: resume runs this job's ``run`` again.
    owed = {"restart": False, "switched": False}

    def update(engine: binaries.Engine):
        if job.pop("_restarted", False):
            owed["switched"] = True  # the install itself brought the server back on the new build
        replaced = not owed["switched"] and (previous != engine or not was_current)
        if replaced:
            owed["restart"] = True
        drafts = _missing_drafts(engine.tag)
        if drafts:
            before, owed["restart"] = owed["restart"], True  # the restart is what loads them
            _step(job, "downloading", "Downloading draft models that speed up generation")
            if not _download_optional(job, drafts) and len(_missing_drafts(engine.tag)) == len(drafts):
                owed["restart"] = before  # nothing new landed for a restart to load
        with _no_server_starts():
            running = bootstrap.get_supervisor()
            serving = bootstrap.serving_engine()
            stale = replaced or (serving is not None and serving.tag != engine.tag)
            if running is not None and (stale or owed["restart"]):
                _step(job, "restarting", "Switching the running server to the pinned build"
                      if stale else "Restarting the local server")
                if serving is None or serving.backend != engine.backend:
                    bootstrap.refresh_local_runtime()  # onto the backend this profile asks for
                else:
                    _stop_and_confirm()
                    _start_as_before({"backend": serving.backend, "port": running.port,
                                      "models_max": running.models_max})
                owed["restart"] = False

    def run():
        with _config_profile_scope(profile):
            engine = _install_engine_job(job, backend)
            # A first install restores only the engine. Keep that decision across pause/resume.
            if previous is None:
                _resume_after_install(job, engine)
            else:
                update(engine)
        _finish(job, f"llama.cpp {tag} ready ({backend})")

    _spawn_job(job, "lr-runtime-install", run, fail_msg="runtime install failed: %s", resumable=True)
    return {"job_id": job["job_id"], "backend": backend, "tag": tag}


# ── model download (job with byte progress) ──────────────────
def _download_target(model_id: str):
    """(entry, variant) for a family id (this machine's selected variant — the same planning budget as the
    catalog, so the user downloads exactly the build the row advertised) or an exact variant model_id."""
    entry = catalog.catalog_by_id().get(model_id)
    if entry is None:  # exact variant id, or nothing we know (404)
        return catalog.find_entry_for_model(model_id) or _entry_or_404(model_id)
    if _engine_too_old(entry.min_engine):
        raise HTTPException(status_code=409, detail=(
            f"{entry.display_name} needs llama.cpp {entry.min_engine} or newer — update the engine first"))
    choice = catalog.select_variant(entry, hardware.probe_budget(planning=True))
    if choice is None:
        raise HTTPException(status_code=409, detail=f"no variant of {entry.id} fits this machine")
    return entry, choice.variant


@router.post("/api/local-models/download")
def local_models_download(body: ModelDownloadBody, profile: Optional[str] = None):
    """Accepts either a family id (downloads this machine's selected variant) or an exact variant model_id."""
    with _config_profile_scope(profile):
        entry, variant = _download_target(body.model_id)
    plan = _download_plan(entry, variant)
    if plan and all(dest.is_file() for _, dest, _ in plan):
        return {"job_id": None, "already_downloaded": True, "model_id": variant.model_id}
    job = _job("model-download", f"{entry.display_name} ({variant.quant})", model_id=entry.id)
    def _run():
        _run_download_plan(job, plan, entry.display_name, entry)
        _finish(job, f"{entry.display_name} ready")
        _refresh_runtime("post-download runtime refresh skipped", profile)

    _spawn_job(job, "lr-model-download", _run, fail_msg="model download failed: %s", resumable=True)
    return {"job_id": job["job_id"], "model_id": variant.model_id}


@router.post("/api/local-models/download/pause")
async def local_models_download_pause(body: JobIdBody):
    """Pause the download phase of a model, component or quickstart job."""
    job = _JOBS.get(body.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown download job")
    with _JOBS_LOCK:
        if not _job_view(job)["can_pause"]:
            return {"ok": True, "paused": False}
        _RUNNING[body.job_id]["pause"].set()
    return {"ok": True, "paused": True}


@router.post("/api/local-models/download/resume")
async def local_models_download_resume(body: JobIdBody):
    """Restart the same job; PM reuses verified files and durable ranges."""
    if body.job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="unknown download job")
    resume = _RUNNING.get(body.job_id, {}).get("resume")
    return {"ok": True, "resumed": bool(resume and resume())}


@router.delete("/api/local-models/models/{model_id}")
async def local_models_delete(model_id: str):
    """Remove every split part plus private assets, then bounce the router off the request thread (deleting
    the active file mid-serve is exactly the stale state the refresh exists for)."""
    files = _variant_files_on_disk(model_id)
    if not files:
        raise HTTPException(status_code=404, detail="model not found")
    # A sideloaded model's companions stay on disk: only its declaration entry goes (sideload.py).
    # A catalog model's delete is main's: its files, nothing else.
    if catalog.find_entry_for_model(model_id) is None:
        sideload.forget(model_id)
    for path in files:
        path.unlink(missing_ok=True)
    # Growth state dies with the model: a re-download starts back at its zero-spill window, not a stale grown one.
    _quiet(lambda: growth.clear_window_override(model_id), None, debug="window-override clear skipped")
    spawn_context_thread(_refresh_runtime, args=("post-delete runtime refresh skipped",),
                         kwargs={"require_engine": False}, name="lr-post-delete").start()
    return {"ok": True}


# ── quickstart: one click from nothing to a working default ──


def _quickstart_target(body: QuickstartBody, budget):
    """Resolve an explicit model, or start with the machine's automatic recommendation.

    With no recommendation, require an explicit choice before starting setup.
    """
    if body.model_id:
        candidates = [_entry_or_404(body.model_id)]
    else:
        picked = catalog.recommended_entry(
            budget, _eligible_entries(), backend=_runtime_section().get("backend", "auto"))
        if picked is None:
            raise HTTPException(
                status_code=409,
                detail="No automatic recommendation for this machine — open Local Models to browse or choose a model explicitly",
            )
        candidates = [picked[0]] + [e for e in catalog.CATALOG if e.id != picked[0].id and e.recommend]
    for candidate in candidates:
        choice = catalog.select_variant(candidate, budget)
        if choice is not None and not _engine_too_old(candidate.min_engine):
            return candidate, choice.variant
    raise HTTPException(status_code=409, detail=(
        "no catalog model fits this machine — open Local Models to browse for a smaller build"))


def _repriced_quickstart(job: dict[str, Any], body: QuickstartBody, variant):
    """Re-pick once the engine is installed, before any bytes are committed: a Vulkan/HIP GPU's
    type and size come from that engine's own device probe, so the preflight price was a guess."""
    entry, picked = _quickstart_target(body, hardware.probe_budget(planning=True))
    if picked.model_id != variant.model_id:
        with _JOBS_LOCK:
            job.update(target=entry.display_name, model_id=entry.id)
    plan = _download_plan(entry, picked)
    return entry, picked, plan if any(not dest.is_file() for _, dest, _ in plan) else []


@router.post("/api/local-models/quickstart")
def local_models_quickstart(body: QuickstartBody, profile: Optional[str] = None):
    """One job: install the runtime (if missing), download this machine's build of the recommended model (if
    missing), make it the default. Each leg uses the same code as the individual setup routes.
    Preflight rejects (no automatic recommendation or no servable choice) fail the POST
    synchronously so the button can explain itself; everything slow runs in the job with phase/byte progress."""
    with _config_profile_scope(profile):
        # Refuse before the job can install an engine, download a model or bounce the
        # server; queuing first left all that work done behind a failed config write.
        config_write_allowed_or_409("set up the local model")
        entry, variant = _quickstart_target(body, hardware.probe_budget(planning=True))
        _tag, backend = _runtime_target()
        need_runtime = binaries.installed_engine(backend) is None
    download_plan = _download_plan(entry, variant)
    need_download = any(not dest.is_file() for _, dest, _ in download_plan)
    if not need_download:
        download_plan = []
    download_bytes = sum(p[2] for p in download_plan)
    if not _QUICKSTART_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Setup is already running")
    job = _job("quickstart", entry.display_name, model_id=entry.id)
    def _run():
        nonlocal entry, variant, download_plan
        if need_runtime and binaries.installed_engine(backend) is None:
            _install_engine_job(job, backend)
            with _config_profile_scope(profile):
                entry, variant, download_plan = _repriced_quickstart(job, body, variant)
        if download_plan:
            # Each phase has its own complete download plan. Resume within a
            # phase retains counters until PM reports the durable bytes.
            if job["phase"] != "downloading":
                with _JOBS_LOCK:
                    job.update(done_bytes=0, total_bytes=None, ranges={})
            _run_download_plan(job, download_plan, entry.display_name, entry)
        _step(job, "starting-server", "Starting the local server")
        with _config_profile_scope(profile):
            _ensure_server(job, _set_runtime_enabled(True), variant.model_id,
                           fail_detail="The local server could not start — open Local Models for details",
                           skip_msg="quickstart rescan check skipped")
            _assign_default(job, variant.model_id)
        _finish(job, f"{entry.display_name} is ready — new chats use it")

    _spawn_job(job, "lr-quickstart", _run, fail_msg="quickstart failed: %s",
               on_exit=_QUICKSTART_LOCK.release, resumable=True)
    return {"job_id": job["job_id"], "model_id": entry.id, "display_name": entry.display_name,
            "needs_runtime": need_runtime, "needs_download": need_download, "download_bytes": download_bytes}


# ── server lifecycle: turn the engine on/off ─────────────────
def _terminate_state_pid() -> None:
    """Explicit recovery, never raw-PID termination of another live owner."""
    from hermes_cli.local_runtime.recovery import stop_recorded_orphan

    if not stop_recorded_orphan():
        raise HTTPException(status_code=409, detail=(
            "Another Hermes process owns this server, or its ownership could not be verified"))


@_server_control()
def _stop_server() -> None:
    if bootstrap.get_supervisor() is not None:
        bootstrap.shutdown_local_runtime()
    else:
        _terminate_state_pid()
    atomic_write_text(supervisor.state_path().with_suffix(".stop"), uuid.uuid4().hex)
    _set_runtime_enabled(False)


@_server_control()
def _start_server() -> None:
    _start_local_server(config_mod.load_config(), _SERVER_START_FAILED)
    _set_runtime_enabled(True)


_SERVER_ACTIONS = {"stop": _stop_server, "start": _start_server}


@router.post("/api/local-models/server")
async def local_models_server(body: ServerActionBody, profile: Optional[str] = None):
    """Turn the local engine off (stop the server, free ALL GPU memory, disable auto-start) or back on. Unlike
    per-model eject the off switch IS durable: the user said off, so boots stay off until they say on."""
    action = (body.action or "").strip().lower()
    if action not in _SERVER_ACTIONS:
        raise HTTPException(status_code=400, detail="action must be 'stop' or 'start'")

    def apply_action() -> None:
        # Refuse before touching the runtime: stopping/starting first left a managed
        # install's server down (or up) and only then answered 409 for the config write.
        config_write_allowed_or_409("change the local server state")
        _SERVER_ACTIONS[action]()

    try:
        await config_scoped_to_thread(profile, apply_action)
    except binaries.BinaryResolutionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"ok": True, "action": action}


# ── eject / activate ─────────────────────────────────────────
@router.post("/api/local-models/eject")
def local_models_eject(body: ModelEjectBody):
    """Free a loaded model's GPU memory now; only demand (the next message) reloads it — residency v2 has no
    automatic loading anywhere. Sync def: the fallback path blocks on a 120s urlopen — threadpool, never the loop."""
    sup = bootstrap.get_supervisor()
    if sup is not None:
        with _http_error(502):
            sup.unload_model(body.model_id)
        return {"ok": True}
    # Server owned by another process (or state-file only): drive the router directly with the persisted endpoint.
    endpoint = _state_endpoint()
    if endpoint is None:
        raise HTTPException(status_code=409, detail="local server is not running")
    with _http_error(502):
        _router_request(endpoint, "/models/unload", timeout=120, payload={"model": body.model_id})
    return {"ok": True}


@router.post("/api/local-models/activate")
async def local_models_activate(body: ModelActivateBody, profile: Optional[str] = None):
    """Make a downloaded model the default for new chats: a config write via the same machinery as
    /api/model/set plus making sure the server is up. NO model loading (residency v2: models load on first
    inference; an empty router costs nothing). Kept as a job for UI continuity."""
    # Refuse before queuing the job: it starts the server and writes the default.
    await config_scoped_to_thread(profile, lambda: config_write_allowed_or_409("activate a local model"))
    return _activate_model(body.model_id, profile)


def _activate_model(model_id: str, profile: str | None = None, *, require_enabled: bool = False,
                    stop_generation: str | None = None):
    # Split variants stage under their first part — resolve like the other routes.
    if model_id not in bootstrap.staged_model_ids():
        raise HTTPException(status_code=404, detail=f"{model_id} is not downloaded")
    job = _job("model-activate", model_id, model_id=model_id)

    def _run():
        # The llama runtime is one host-wide process, but "my default model" is a
        # config.yaml write — scope it to the profile the request names, inside the job
        # thread (the contextvar override must be set where the write happens).
        with _config_profile_scope(profile), _server_control():
            config = config_mod.load_config()
            if ((stop_generation is not None and stop_generation != _stop_generation())
                    or (require_enabled and not (config.get("local_runtime") or {}).get("enabled"))):
                raise RuntimeError("The local server was turned off during installation. The default model is unchanged.")
            _ensure_server(job, config, model_id,
                           fail_detail=_SERVER_START_FAILED, skip_msg="activate rescan check skipped")
            _step(job, "setting-default", "Making it your default")
            _set_runtime_enabled(True)
            _assign_default(job, model_id)
            _finish(job, f"{model_id} is the default for new chats")

    _spawn_job(job, "lr-model-activate", _run, fail_msg="model activate failed: %s")
    return {"job_id": job["job_id"]}


# ── job polling ──────────────────────────────────────────────
@router.get("/api/local-models/jobs")
async def local_models_jobs():
    """All recent jobs, running first — the pane and app-level poller rediscover in-flight work here after a remount."""
    with _JOBS_LOCK:
        jobs = sorted(_JOBS.values(), key=lambda job: -job["started_at"])
        active = [job for job in jobs if job["status"] in ("running", "paused")]
        recent = [job for job in jobs if job["status"] in ("done", "error")][:20]
        return {"jobs": [_job_view(job) for job in [*active, *recent]]}


@router.get("/api/local-models/jobs/{job_id}")
async def local_models_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_view(job)


# ── Hugging Face browser: search, repo files, arbitrary download ─
@router.get("/api/local-models/search")
async def local_models_search(q: str, limit: int = 20):
    """Full-text HF search over GGUF models — the firehose behind the curated catalog; fit pills come from /search/files."""
    if not q.strip():
        return {"hits": []}
    with _http_error(502, "Hugging Face search unavailable: "):
        return {"hits": [h.__dict__ for h in await run_in_threadpool(hf_browse.search_models, q, limit)]}


@router.get("/api/local-models/search/files")
async def local_models_search_files(repo: str):
    """Servable GGUFs in one HF repo with a rough pre-download fit verdict per quant (file size + conservative
    fill-ins; the GGUF header refines it)."""
    with _http_error(502, f"Could not list {repo}: "):
        groups = await run_in_threadpool(hf_browse.priced_repo_files, repo, hardware.probe_budget(planning=True))
    return {"files": [dict(g.__dict__, paths=list(g.paths)) for g in groups]}


@router.post("/api/local-models/download-browsed")
async def local_models_download_browsed(body: BrowsedDownloadBody, profile: Optional[str] = None):
    """Download an arbitrary HF GGUF into the managed models dir. Once landed it is a normal staged model (the
    post-download bounce regenerates presets from its real header); with no catalog entry it serves
    'unverified', capabilities answered from the live server only."""
    paths = [p for p in (body.paths or []) if p.lower().endswith(".gguf")]
    if not paths:
        raise HTTPException(status_code=422, detail="no .gguf files given")
    model_id = re.sub(rf"(?:{_SPLIT_PART_RE})?\.gguf$", "", paths[0].rsplit("/", 1)[-1], flags=re.IGNORECASE)
    if model_id in bootstrap.staged_model_ids():
        return {"job_id": None, "already_downloaded": True, "model_id": model_id}
    job = _job("model-download", f"{model_id} (from {body.repo})", model_id=model_id)

    plan = [(_hf_url(body.repo, urllib.parse.quote(path)),
             bootstrap.models_dir() / path.rsplit("/", 1)[-1], 0) for path in paths]

    def _fetch():
        _run_download_plan(job, plan, model_id)
        _fetch_browsed_companions(job, body.repo, paths[0], model_id)

    _spawn_job(job, "lm-download-browsed", _fetch, download_label=model_id, resumable=True, profile=profile)
    return {"job_id": job["job_id"], "model_id": model_id}


def _fetch_browsed_companions(job: dict[str, Any], repo: str, model_path: str, model_id: str) -> None:
    """The repo's vision projector and MTP head for a browsed model, fetched into assets/ and
    declared for it (sideload.py). Optional: the model is already usable text-only, so a listing or
    download failure is logged, never fails the job."""
    try:
        listing = [str(f.get("path", "")) for f in hf_browse.list_repo_tree(repo)]
    except (OSError, ValueError) as exc:  # network and JSON failures
        logger.warning("companion listing for %s skipped: %s", repo, exc)
        return
    picked = sideload.pick_repo_companions(listing, model_path)
    if not picked:
        return
    rows = {kind: (_hf_url(repo, urllib.parse.quote(path)),
                   bootstrap.assets_dir() / f"{model_id}.{path.rsplit('/', 1)[-1]}", 0)
            for kind, path in picked.items()}
    with _JOBS_LOCK:
        job.update(done_bytes=0, total_bytes=None, ranges={})
    _step(job, "downloading", "Downloading the vision projector and MTP head")
    _download_optional(job, list(rows.values()))
    if not (bootstrap.models_dir() / model_path.rsplit("/", 1)[-1]).is_file():
        return  # deleted while its companions downloaded: declare nothing for a model that is gone
    for kind, (_, dest, _) in rows.items():
        if dest.is_file():
            sideload.declare(model_id, kind, dest.name)


def _refused_by_file_routes(src: Path) -> Optional[Path]:
    """``src`` resolved, when the file routes refuse it there: it is outside a locked files root, or in or a
    link to a credential store. None for a file they serve."""
    real, root = src.resolve(), _managed_files_policy(None, create_root=False).locked_root
    refused = (root is not None and not _path_is_under(root, real)) or _is_local_sensitive_path(real)
    return real if refused else None


@router.post("/api/local-models/sideload")
async def local_models_sideload(body: SideloadBody, profile: Optional[str] = None):
    """Register a GGUF already on this machine: link it into the managed models dir (copy only when linking is
    impossible) and bounce the router. The original stays put; delete-from-Hermes removes only our link."""
    src = Path(body.path)
    if not src.is_file() or src.suffix.lower() != ".gguf":
        raise HTTPException(status_code=422, detail="Pick a .gguf model file")
    refused = await run_in_threadpool(_refused_by_file_routes, src)
    # No await from the check to the link: a second add of the same file must find the first one's entry.
    dest = bootstrap.models_dir() / src.name
    if dest.exists():
        return {"ok": True, "model_id": dest.stem, "already_present": True}
    if dest.is_symlink():
        dest.unlink()  # its original is gone: a copy would be written to where the link points
    dest.parent.mkdir(parents=True, exist_ok=True)
    if refused is not None:
        # The file routes judge a path by where it resolves: they keep refusing a symlink to this file,
        # but would serve a hardlink or a copy of it from the library.
        try:
            os.symlink(refused, dest)
        except OSError as exc:
            raise HTTPException(status_code=422, detail=(
                f"Could not add {src.name}: the dashboard's file limits allow only a symbolic link to it, "
                f"and creating one failed ({exc.strerror or exc})")) from exc
    else:
        try:
            os.link(src, dest)          # hardlink: instant, no extra disk
        except (OSError, AttributeError):
            try:
                os.symlink(src, dest)   # cross-volume fallback
            except OSError:
                await run_in_threadpool(shutil.copyfile, src, dest)
    # A projector or MTP head beside the original is declared by absolute path, so it stays
    # attached however the model was linked in.
    companions = sideload.adopt_beside(src, model_id_from_stem(dest.stem))
    await run_in_threadpool(_refresh_runtime, "post-sideload runtime refresh skipped", profile)
    return {"ok": True, "model_id": dest.stem, "companions": sorted(companions)}
