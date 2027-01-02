"""Contract tests for the local-models dashboard routes (Rollout 4).

Real FastAPI TestClient against the real router; the runtime pieces
underneath are exercised against temp HERMES_HOME (autouse fixture). Network
downloads are stubbed at the urllib boundary — never live."""

from __future__ import annotations

import io
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

# The real loopback range server (shared with tests/pm): importing the
# fixture name at module scope registers it for these tests too.
from tests.pm._range_server import dl_server, url as _srv_url


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from hermes_cli import web_server
    from hermes_cli.local_runtime import catalog

    # The first catalog request after start is due a GitHub fetch; tests serve the packaged copy.
    monkeypatch.setattr(catalog, "refresh_catalog_soon", lambda: None)
    test_client = TestClient(web_server.app)
    # Same auth pattern as the git-route tests: present the session token.
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return test_client


def test_local_models_routes_require_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from hermes_cli import web_server

    unauth = TestClient(web_server.app)
    assert unauth.get("/api/local-models/status").status_code == 401


def _write_fake_gguf(path: Path, size: int = 1024) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\x00" * size)


# ── status ───────────────────────────────────────────────────


def test_status_shape_and_defaults(client):
    r = client.get("/api/local-models/status")
    assert r.status_code == 200
    data = r.json()
    # Contract: every key the pane's first paint needs, present and typed.
    assert isinstance(data["enabled"], bool)
    assert isinstance(data["tag"], str) and data["tag"].startswith("b")
    assert isinstance(data["runtime_installed"], bool)
    assert isinstance(data["server_running"], bool)
    assert isinstance(data["models"], list)


@pytest.fixture
def recovery_profile(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    for folder, backend in ((home, "cpu"), (work, "cuda")):
        (folder / "config.yaml").write_text(
            f"local_runtime:\n  backend: {backend}\n  enabled: true\n", encoding="utf-8")
    return work


def test_recovery_status_matches_the_selected_engine(client, recovery_profile, monkeypatch):
    from hermes_cli.web_routers import local_models as lm

    cpu = lm.binaries.Engine("cpu", "b12969", Path("unused"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: cpu if backend == "cpu" else None)
    monkeypatch.setattr(lm.binaries, "resolve_backend", lambda backend: backend)
    monkeypatch.setattr(lm.binaries, "pinned_tag", lambda backend: "b12969")
    monkeypatch.setattr(lm, "_install_engine_job", lambda job, backend: lm.binaries.Engine(backend, "b12969", cpu.binary))
    monkeypatch.setattr(lm.bootstrap, "staged_models", list)
    status = client.get("/api/local-models/status?profile=work").json()
    install = client.post("/api/local-models/runtime/install?profile=work", json={}).json()
    assert _poll_job(client, install["job_id"])["status"] == "done"
    assert (status["runtime_installed"], install["backend"]) == (False, "cuda")
    assert client.get("/api/local-models/status").json()["runtime_backend"] == "cpu"


def test_named_catalog_and_setup_use_the_same_engine_budget(client, recovery_profile, monkeypatch):
    from hermes_cli.local_runtime.estimator import HardwareBudget
    from hermes_cli.web_routers import local_models as lm

    def budget(**kwargs):
        size = (64 if lm._runtime_section()["backend"] == "cuda" else 1) << 30
        return HardwareBudget(size, size, 0)

    monkeypatch.setattr(lm.hardware, "probe_budget", budget)
    monkeypatch.setattr(lm, "_nvidia_smi_facts", dict)
    monkeypatch.setattr(lm, "_engine_too_old", lambda minimum: False)
    monkeypatch.setattr(lm, "_run_download_plan", lambda *args: None)
    monkeypatch.setattr(lm.bootstrap, "refresh_local_runtime", lambda: False)
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: None)
    monkeypatch.setattr(lm.binaries, "resolve_backend", lambda backend: backend)
    monkeypatch.setattr(lm.binaries, "pinned_tag", lambda backend: "b12969")
    installs = []
    monkeypatch.setattr(lm, "_install_engine_job", lambda job, backend: installs.append(backend))
    monkeypatch.setattr(lm, "_ensure_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(lm, "_assign_default", lambda job, model_id: None)
    assert client.get("/api/local-models/hardware?profile=work").json()["vram_total_bytes"] == 64 << 30
    rows = client.get("/api/local-models/catalog?profile=work").json()["models"]
    model = next(row["id"] for row in rows if row["fits"])
    for path in ("download", "quickstart"):
        response = client.post(f"/api/local-models/{path}?profile=work", json={"model_id": model})
        assert response.status_code == 200, response.text
        assert _poll_job(client, response.json()["job_id"])["status"] == "done"
    assert installs == ["cuda"]


def test_status_renders_degraded_when_config_cannot_be_read(client, monkeypatch):
    """The status pane is garnish: an unreadable/uninitialized config renders defaults, never a 500."""
    from hermes_cli import config as config_mod

    def _boom():
        raise FileNotFoundError("profile home is gone")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    r = client.get("/api/local-models/status")
    assert r.status_code == 200 and r.json()["enabled"] is False


def test_status_sizes_a_split_model_by_all_its_parts(client):
    """A split's first file can be a metadata stub of a few MB. The row reports the model the user
    has on disk, so a side-loaded split outside the catalog is every part, not part 1."""
    from hermes_cli.local_runtime.bootstrap import models_dir

    _write_fake_gguf(models_dir() / "Side-Split-00001-of-00002.gguf", size=1024)
    _write_fake_gguf(models_dir() / "Side-Split-00002-of-00002.gguf", size=8192)
    rows = {m["id"]: m for m in client.get("/api/local-models/status").json()["models"]}

    assert rows["Side-Split"]["size_bytes"] == (4 + 1024) + (4 + 8192)


def test_status_tracks_preset_spill_and_restored_window(client, tmp_path, monkeypatch):
    from dataclasses import replace

    from hermes_cli.local_runtime import bootstrap, presets
    from hermes_cli.local_runtime.binaries import runtimes_root
    from hermes_cli.local_runtime.context_policy import FLOOR, RUNTIME_OVERHEAD_BYTES, ub_logits_bytes
    from hermes_cli.local_runtime.estimator import HardwareBudget, LayerKind, ModelProfile, ctx_bytes
    from hermes_cli.local_runtime.growth import save_window_override
    from hermes_cli.web_routers import local_models

    # Dense spill has no override-tensor flag: status must use the recorded decision.
    profile = ModelProfile("status-mtp", 16 << 30, 0, 262144,
                           [(LayerKind.FULL, 4096)] * 32, n_vocab=151936)
    model_id = profile.name
    _write_fake_gguf(bootstrap.models_dir() / f"{model_id}.gguf")
    monkeypatch.setattr(presets, "read_gguf_header", lambda p: SimpleNamespace(sampling_defaults={}))
    monkeypatch.setattr(presets, "profile_from_gguf", lambda h: profile)
    monkeypatch.setattr(local_models, "_state_endpoint", lambda: {"base_url": "http://127.0.0.1:1/v1"})

    server_window = FLOOR

    def router_response(running, route, **kwargs):
        if route == "/models":
            return {"data": [{"id": model_id, "status": {"value": "loaded"}}]}
        assert route == f"/props?model={model_id}&autoload=false"
        return {"default_generation_settings": {"n_ctx": server_window}}

    monkeypatch.setattr(local_models, "_router_request", router_response)
    floor_need = profile.weights_bytes + ctx_bytes(replace(profile, kv_scale=1.2), FLOOR)
    lean = RUNTIME_OVERHEAD_BYTES + ub_logits_bytes(profile.n_vocab, mtp_capable=True)
    stacked = RUNTIME_OVERHEAD_BYTES + ub_logits_bytes(profile.n_vocab, mtp_capable=True, prefill=True)
    ini = runtimes_root() / "presets.ini"
    grown = 73728
    for device, override, spilled in ((floor_need + lean - 1, FLOOR, True),
                                      (floor_need + stacked, grown, False)):
        save_window_override(model_id, override)
        preset = presets.generate_presets(bootstrap.models_dir(),
                                         HardwareBudget(device, device, 8 << 30), ini, {model_id})[0]
        assert preset.window == override and preset.spilled is spilled
        assert preset.keys["spec-type"] == "draft-mtp"
        assert "ubatch-size" not in preset.keys and "override-tensor" not in preset.keys
        # Deliberately differ from the plan to prove the server remains the grant authority.
        server_window = preset.window - 1024
        response = client.get("/api/local-models/status")
        assert response.status_code == 200
        data = response.json()
        assert data["loaded_models"][model_id] == "loaded"
        placement = data["placement"][model_id]
        assert placement["spilled"] is spilled
        assert placement["window"] == preset.window
        assert placement["granted_window"] == server_window
        assert placement["granted_window_label"] == local_models._k_label(server_window)


# ── hardware ─────────────────────────────────────────────────


def test_hardware_plain_facts(client):
    data = client.get("/api/local-models/hardware").json()
    assert isinstance(data["uma"], bool)
    assert data["ram_total_bytes"] > 0
    assert data["vram_total_bytes"] >= 0
    # GPU fields are None-able (non-NVIDIA machines) but must exist.
    assert "gpu_name" in data and "gpu_util_percent" in data and "vram_used_bytes" in data


def test_hardware_on_the_cpu_engine_reads_like_a_machine_without_a_gpu(client, monkeypatch):
    """The CPU engine's budget is system RAM, so the card's memory reading must not be set against it."""
    from hermes_cli.local_runtime import hardware
    from hermes_cli.local_runtime.estimator import HardwareBudget

    gib = 1 << 30
    budget = HardwareBudget(usable_vram_bytes=51 * gib, total_device_bytes=64 * gib, ram_available_bytes=0,
                            uma=True, cpu_engine=True)
    monkeypatch.setattr(hardware, "probe_budget", lambda **_: budget)
    monkeypatch.setattr(hardware, "_ram_bytes", lambda: (64 * gib, 50 * gib))
    monkeypatch.setattr(hardware, "_cached_nvidia_gpu_query", lambda *_, **__: {
        "gpu_name": "NVIDIA RTX PRO 6000", "gpu_util_percent": 7, "used_bytes": 80 * gib,
        "total_bytes": 96 * gib, "free_bytes": 16 * gib})

    data = client.get("/api/local-models/hardware").json()
    assert data["vram_total_bytes"] == 64 * gib
    assert data["gpu_name"] is None and data["vram_used_bytes"] is None and data["gpu_util_percent"] is None


# ── catalog ──────────────────────────────────────────────────


def test_catalog_prices_every_entry_for_this_machine(client):
    data = client.get("/api/local-models/catalog").json()
    assert len(data["models"]) >= 3
    for row in data["models"]:
        # The three user questions, answered on every row:
        assert row["size_label"].endswith("GB")            # how big
        assert isinstance(row["fits"], bool)               # will it fit
        assert row["fit_summary"]                          # what shape
        if row["fits"]:
            assert row["start_window"] >= 1
            assert row["start_window_label"].endswith("K")
        else:
            assert "memory" in row["fit_summary"].lower()
        assert isinstance(row["downloaded"], bool)


@pytest.mark.parametrize("backend, expected", [
    ("auto", "qwen3.8-27b"), ("cuda", "qwen3.8-27b"),
    ("vulkan", "qwen3.6-35b-a3b"), ("cpu", "qwen3.6-35b-a3b"),
])
def test_calibrated_catalog_and_quickstart_respect_backend(client, monkeypatch, backend, expected):
    from hermes_cli.local_runtime import binaries, bootstrap, catalog, hardware
    from hermes_cli.local_runtime.estimator import HardwareBudget
    from hermes_cli.web_routers import local_models

    budget = HardwareBudget(int(48 * (1 << 30) * .8), 48 << 30, 0, uma=True,
                            gpu_name="NVIDIA RTX Spark N1X (5120-core Blackwell RTX GPU)", platform="win32")
    monkeypatch.setattr(hardware, "probe_budget", lambda **kw: budget)
    monkeypatch.setattr(catalog, "refresh_catalog_soon", lambda: None)
    monkeypatch.setattr(bootstrap, "staged_model_ids", lambda: set())
    monkeypatch.setattr(binaries, "installed_engine",
                        lambda *args, **kwargs: binaries.Engine("cuda", "b10964", Path("unused")))
    monkeypatch.setattr(local_models, "_load_config", lambda: {"local_runtime": {"backend": backend}})

    def no_probe(*args, **kwargs):
        raise AssertionError("recommendation must not launch a model or run another hardware probe")

    monkeypatch.setattr(bootstrap, "_detect_gpu_vendor", no_probe)
    monkeypatch.setattr(bootstrap, "ensure_local_runtime", no_probe)
    response = client.get("/api/local-models/catalog")
    assert response.status_code == 200
    chosen = [row["id"] for row in response.json()["models"] if row["recommended"]]
    assert chosen == [expected]
    assert local_models._quickstart_target(local_models.QuickstartBody(), budget)[0].id == expected
    explicit = local_models.QuickstartBody(model_id="qwen3.8-27b")
    assert local_models._quickstart_target(explicit, budget)[0].id == "qwen3.8-27b"


def test_quickstart_falls_back_past_entries_that_are_never_recommended(monkeypatch):
    """When the recommended entry can't start, quickstart tries the other recommendable entries.
    Nemotron 3.5 Bolt is an option only, so the fallback refuses rather than download it."""
    from fastapi import HTTPException

    from hermes_cli.local_runtime import catalog
    from hermes_cli.local_runtime.estimator import HardwareBudget
    from hermes_cli.web_routers import local_models

    budget = HardwareBudget(44 << 30, 48 << 30, 64 << 30, uma=False)
    bolt = catalog.catalog_by_id()["nemotron-3.5-bolt-74b-a9b"]
    the_27b = catalog.catalog_by_id()["qwen3.8-27b"]
    real_select = catalog.select_variant
    monkeypatch.setattr(local_models, "_engine_too_old", lambda min_engine: False)
    monkeypatch.setattr(catalog, "recommended_entry", lambda *a, **kw: (the_27b, "best-quality-resident"))
    monkeypatch.setattr(catalog, "select_variant",
                        lambda entry, b: real_select(entry, b) if entry.id == bolt.id else None)

    assert real_select(bolt, budget) is not None
    with pytest.raises(HTTPException) as refused:
        local_models._quickstart_target(local_models.QuickstartBody(), budget)
    assert refused.value.status_code == 409
    explicit = local_models.QuickstartBody(model_id=bolt.id)
    assert local_models._quickstart_target(explicit, budget)[0].id == bolt.id


def test_catalog_never_hides_unaffordable_models(client, monkeypatch):
    """Unaffordable entries stay visible with a plain reason — hiding them
    is how users conclude the feature is broken."""
    from hermes_cli.local_runtime.estimator import HardwareBudget

    tiny = HardwareBudget(usable_vram_bytes=1 << 30, total_device_bytes=1 << 30,
                          ram_available_bytes=1 << 30)
    monkeypatch.setattr("hermes_cli.local_runtime.hardware.probe_budget",
                        lambda **kw: tiny)
    data = client.get("/api/local-models/catalog").json()
    from hermes_cli.local_runtime.catalog import CATALOG

    assert len(data["models"]) == len(CATALOG)
    refused = [m for m in data["models"] if not m["fits"]]
    assert refused, "a 1 GiB machine must refuse the 20 GB models"
    for row in refused:
        assert row["fit_detail"] or row["fit_summary"]


# ── downloads ────────────────────────────────────────────────


class _FakeRangeOpener:
    """Stands in for pm.downloader._OPENER: serves `body` with honest Range
    support (the downloader probes bytes=0-0 and then fetches 8-way ranges)."""

    def __init__(self, body: bytes, content_length: int | None = None):
        self._body = body
        self._length = content_length if content_length is not None else len(body)

    def open(self, req, timeout=None):
        parent = self

        class _Resp(io.BytesIO):
            status = 200
            headers = {"Content-Length": str(parent._length),
                       "ETag": '"' + hashlib.sha256(parent._body).hexdigest() + '"'}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        rng = req.headers.get("Range") if req.headers else None
        if rng and rng.startswith("bytes="):
            lo_hi = rng[len("bytes="):]
            if lo_hi == "0-0":
                # probe: 206 with full Content-Range so range support is detected
                probe = _Resp(parent._body[:1])
                probe.status = 206
                probe.headers = {
                    "Content-Range": f"bytes 0-0/{parent._length}",
                    "Content-Length": "1",
                    "ETag": _Resp.headers["ETag"],
                }
                return probe
            lo, hi = (int(x) for x in lo_hi.split("-"))
            part = parent._body[lo:hi + 1]
            resp = _Resp(part)
            resp.status = 206
            resp.headers = {
                "Content-Range": f"bytes {lo}-{hi}/{parent._length}",
                "Content-Length": str(hi - lo + 1),
                "ETag": _Resp.headers["ETag"],
            }
            return resp
        return _Resp(parent._body)


@pytest.mark.parametrize("pause", [False, True])
def test_catalog_download_restarts_the_selected_engine(client, recovery_profile, monkeypatch, pause):
    from hermes_cli.web_routers import local_models as lm

    _pin_budget(monkeypatch)
    events = []
    attempts = iter((pause, False))

    def download(*args):
        if next(attempts):
            raise lm.DownloadPaused()

    def restart(config, force):
        events.append(config["local_runtime"]["backend"])
        return object() if events[-1] == "cuda" else None

    cuda = lm.binaries.Engine("cuda", "b12969", Path("unused"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: cuda if backend == "cuda" else None)
    monkeypatch.setattr(lm, "_run_download_plan", download)
    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", SimpleNamespace(proc=None))
    monkeypatch.setattr(lm.bootstrap, "shutdown_local_runtime", lambda: events.append("stop"))
    monkeypatch.setattr(lm.bootstrap, "ensure_local_runtime", restart)
    response = client.post("/api/local-models/download?profile=work", json={"model_id": lm.catalog.CATALOG[0].id})
    job_id = response.json()["job_id"]
    status = _poll_job(client, job_id)
    if pause:
        assert status["status"] == "paused"
        assert not events
        assert client.post("/api/local-models/download/resume", json={"job_id": job_id}).json()["resumed"]
        status = _poll_job(client, job_id)
    assert status["status"] == "done"
    assert events == ["stop", "cuda"]


@pytest.mark.parametrize(("query", "installed"), [("?profile=work", "cpu"), ("", "cuda")])
def test_catalog_download_preserves_running_server_when_engine_is_missing(
    client, recovery_profile, monkeypatch, query, installed
):
    from hermes_cli.web_routers import local_models as lm

    _pin_budget(monkeypatch)
    engine = lm.binaries.Engine(installed, "b12969", Path("unused"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: engine if backend == installed else None)
    monkeypatch.setattr(lm, "_run_download_plan", lambda *args: None)
    supervisor = SimpleNamespace(proc=None)
    events = []

    def stop():
        events.append("stop")
        lm.bootstrap._SUPERVISOR = None

    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", supervisor)
    monkeypatch.setattr(lm.bootstrap, "shutdown_local_runtime", stop)
    monkeypatch.setattr(lm.bootstrap, "ensure_local_runtime", lambda config, force: events.append("start"))
    response = client.post(f"/api/local-models/download{query}", json={"model_id": lm.catalog.CATALOG[0].id})
    assert _poll_job(client, response.json()["job_id"])["status"] == "done"
    assert not events
    assert lm.bootstrap.get_supervisor() is supervisor


@pytest.mark.parametrize("pause", [False, True])
def test_browsed_download_and_sideload_preserve_running_server_for_missing_profile_engine(
    client, recovery_profile, tmp_path, monkeypatch, pause
):
    from hermes_cli.web_routers import local_models as lm

    cpu = lm.binaries.Engine("cpu", "b12969", Path("unused"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend="auto": cpu if backend == "cpu" else None)
    supervisor = SimpleNamespace(proc=None)
    events = []

    def stop():
        events.append("stop")
        lm.bootstrap._SUPERVISOR = None

    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", supervisor)
    monkeypatch.setattr(lm.bootstrap, "shutdown_local_runtime", stop)
    monkeypatch.setattr(lm.bootstrap, "ensure_local_runtime", lambda config, force: events.append("start"))
    monkeypatch.setattr(lm, "_fetch_browsed_companions", lambda *args: None)
    attempts = iter((pause, False))

    def download(*args):
        if next(attempts):
            raise lm.DownloadPaused()

    monkeypatch.setattr(lm, "_run_download_plan", download)
    browsed = client.post(
        "/api/local-models/download-browsed?profile=work",
        json={"repo": "someone/Some-GGUF", "paths": ["Some-Model.gguf"]},
    )
    job_id = browsed.json()["job_id"]
    status = _poll_job(client, job_id)
    if pause:
        assert status["status"] == "paused"
        assert client.post("/api/local-models/download/resume", json={"job_id": job_id}).json()["resumed"]
        status = _poll_job(client, job_id)
    assert status["status"] == "done"
    assert not events and lm.bootstrap.get_supervisor() is supervisor

    if not pause:
        src = tmp_path / "Side-Model.gguf"
        src.write_bytes(b"GGUF" + b"\x00" * 32)
        assert client.post("/api/local-models/sideload?profile=work", json={"path": str(src)}).status_code == 200
        assert not events and lm.bootstrap.get_supervisor() is supervisor


def _seed_state_server(lm, monkeypatch, events: list[str], *preset_models: str) -> dict[str, dict[str, str] | None]:
    presets_path = lm.binaries.runtimes_root() / "presets.ini"
    presets_path.parent.mkdir(parents=True, exist_ok=True)
    presets_path.write_text(
        "\n".join(f"[{mid}]\nmodel = {lm.bootstrap.models_dir() / f'{mid}.gguf'}\nctx-size = 65536\n" for mid in preset_models),
        encoding="utf-8",
    )
    state: dict[str, dict[str, str] | None] = {"endpoint": {"base_url": "http://127.0.0.1:18434/v1", "api_key": "k"}}

    def stop_state() -> None:
        events.append("stop_state")
        state["endpoint"] = None

    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(lm, "_state_endpoint", lambda: state["endpoint"])
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint._state_endpoint", lambda: state["endpoint"])
    monkeypatch.setattr(lm.bootstrap, "_stop_state_server", stop_state)
    monkeypatch.setattr(lm.bootstrap, "refresh_local_runtime", lambda: events.append("refresh"))
    return state


@pytest.mark.parametrize(
    ("via_state", "stale", "profile", "installed"),
    [
        (False, False, "work", "cpu"),
        (True, True, "work", "cpu"),
        (True, False, "work", "cpu"),
        (True, True, None, None),
    ],
)
def test_activate_unknown_model_does_not_stop_server_when_profile_engine_is_missing(
    client, recovery_profile, monkeypatch, via_state, stale, profile, installed
):
    from hermes_cli.web_routers import local_models as lm

    target_dir = recovery_profile if profile == "work" else recovery_profile.parent.parent
    backend = "cuda" if profile == "work" else "cpu"
    query = "?profile=work" if profile == "work" else ""
    (target_dir / "config.yaml").write_text(
        f"local_runtime:\n  backend: {backend}\n  enabled: false\n", encoding="utf-8")
    for name in ("known-model", "unknown-model"):
        _write_fake_gguf(lm.bootstrap.models_dir() / f"{name}.gguf")

    engine = lm.binaries.Engine(installed, "b12969", Path("unused")) if installed else None
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda b="auto": engine if engine and b == installed else None)
    assigned = []
    monkeypatch.setattr(
        "hermes_cli.web_server_config._apply_model_assignment_sync",
        lambda *args: assigned.append(args[2]) or {"ok": True},
    )
    events: list[str] = []
    state = None
    if via_state:
        preset_models = ("known-model",) if stale else ("known-model", "unknown-model")
        state = _seed_state_server(lm, monkeypatch, events, *preset_models)
        assert lm.bootstrap._presets_stale() is stale
        monkeypatch.setattr(lm, "_router_request", lambda *a, **k: {"data": [{"id": "known-model"}]})
    else:
        class _FakeSup:
            proc = None

            def models(self):
                return {"known-model": "loaded"}

        supervisor = _FakeSup()
        monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", supervisor)
        monkeypatch.setattr(lm.bootstrap, "shutdown_local_runtime", lambda: events.append("stop"))
        monkeypatch.setattr(lm.bootstrap, "ensure_local_runtime", lambda config, force: supervisor)

    bad = _poll_job(client, client.post(f"/api/local-models/activate{query}",
                                        json={"model_id": "unknown-model"}).json()["job_id"])
    assert not events
    assert state is None or state["endpoint"] is not None
    assert bad["status"] == "error"
    assert "Install runtime" in bad["error"]
    assert "does not list" in bad["error"]
    assert not assigned
    with lm._config_profile_scope(profile):
        assert lm._runtime_section()["enabled"] is False

    good = _poll_job(client, client.post(f"/api/local-models/activate{query}",
                                         json={"model_id": "known-model"}).json()["job_id"])
    assert not events
    assert state is None or state["endpoint"] is not None
    assert good["status"] == "done"
    assert assigned == ["known-model"]
    with lm._config_profile_scope(profile):
        assert lm._runtime_section()["enabled"] is True


@pytest.mark.parametrize(("profile", "installed"), [("work", "cpu"), (None, None)])
def test_start_server_preserves_stale_state_server_when_engine_is_missing(
    client, recovery_profile, monkeypatch, profile, installed
):
    from hermes_cli.web_routers import local_models as lm

    target_dir = recovery_profile if profile == "work" else recovery_profile.parent.parent
    backend = "cuda" if profile == "work" else "cpu"
    query = "?profile=work" if profile == "work" else ""
    (target_dir / "config.yaml").write_text(
        f"local_runtime:\n  backend: {backend}\n  enabled: false\n", encoding="utf-8")
    for name in ("known-model", "unknown-model"):
        _write_fake_gguf(lm.bootstrap.models_dir() / f"{name}.gguf")

    engine = lm.binaries.Engine(installed, "b12969", Path("unused")) if installed else None
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda b="auto": engine if engine and b == installed else None)
    events: list[str] = []
    state = _seed_state_server(lm, monkeypatch, events, "known-model")
    assert lm.bootstrap._presets_stale() is True

    response = client.post(f"/api/local-models/server{query}", json={"action": "start"})
    assert not events
    assert state["endpoint"] is not None
    assert response.status_code == 200
    with lm._config_profile_scope(profile):
        assert lm._runtime_section()["enabled"] is True


def test_start_server_replaces_stale_state_server_when_engine_is_installed(
    client, recovery_profile, monkeypatch
):
    from hermes_cli.web_routers import local_models as lm

    for name in ("known-model", "unknown-model"):
        _write_fake_gguf(lm.bootstrap.models_dir() / f"{name}.gguf")

    cuda = lm.binaries.Engine("cuda", "b12969", Path("unused"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda b="auto": cuda if b == "cuda" else None)
    monkeypatch.setattr(lm.bootstrap, "_admitted_models_max", lambda *a, **k: 1)
    monkeypatch.setattr(lm.bootstrap, "_generate_presets", lambda *a, **k: None)
    events: list[str] = []
    _seed_state_server(lm, monkeypatch, events, "known-model")
    assert lm.bootstrap._presets_stale() is True

    class _AbortStart:
        def __init__(self, *a, **k):
            events.append("boot")

        def start(self):
            raise RuntimeError("abort after stop")

        def stop(self):
            pass

    monkeypatch.setattr("hermes_cli.local_runtime.supervisor.LlamaServerSupervisor", _AbortStart)
    response = client.post("/api/local-models/server?profile=work", json={"action": "start"})
    assert response.status_code == 502
    assert events == ["stop_state", "boot"]


def test_stop_during_catalog_refresh_leaves_the_shared_server_off(client, recovery_profile, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from hermes_cli.web_routers import local_models as lm
    from pm.filesystem import lock_path

    # Pause the restart until Stop has either finished or queued behind the refresh.
    attempted = Event()
    stops = []
    restarts = []

    def observe_contention(path, *, timeout, create_dir):
        fd = lock_path(path, timeout=0, create_dir=create_dir)
        if fd is not None:
            return fd
        attempted.set()
        return lock_path(path, timeout=timeout, create_dir=create_dir)

    def stop():
        response = client.post("/api/local-models/server?profile=work", json={"action": "stop"})
        attempted.set()
        return response.status_code

    def restart(config, force):
        stops.append(pool.submit(stop))
        if attempted.wait(5):
            restarts.append(config["local_runtime"]["backend"])
            monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", SimpleNamespace(proc=None))
        return lm.bootstrap.get_supervisor()

    cuda = lm.binaries.Engine("cuda", "b12969", Path("unused"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: cuda if backend == "cuda" else None)
    monkeypatch.setattr(lm, "lock_path", observe_contention)
    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", SimpleNamespace(proc=None))
    monkeypatch.setattr(lm.bootstrap, "shutdown_local_runtime", lambda: setattr(lm.bootstrap, "_SUPERVISOR", None))
    monkeypatch.setattr(lm.bootstrap, "ensure_local_runtime", restart)
    monkeypatch.setattr(lm, "_terminate_state_pid", lambda: None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        lm._refresh_runtime("catalog refresh failed", "work")
        assert stops[0].result(timeout=5) == 200
    assert restarts == ["cuda"]
    assert lm.bootstrap.get_supervisor() is None


def test_download_unknown_model_404s(client):
    r = client.post("/api/local-models/download", json={"model_id": "nope"})
    assert r.status_code == 404


def test_download_short_of_server_length_errors_and_cleans_up(client, monkeypatch, tmp_path):
    """Catalog sizes are advisory (upstream re-uploads may make them
    stale — a mismatch against the CATALOG must not fail a download).
    The server's own declared length is the only completeness check:
    fewer bytes than the server promised means a dropped connection, so
    the job errors and nothing is staged."""

    from hermes_cli.web_routers import local_models as lm
    from hermes_cli.local_runtime.bootstrap import models_dir
    requests = []
    class Truncated(_FakeRangeOpener):
        def open(self, req, timeout=None):
            requests.append(req.headers.get('Range'))
            return super().open(req, timeout)
    monkeypatch.setattr("pm.downloader._OPENER", Truncated(b"not the real body", content_length=32))
    monkeypatch.setattr("pm.downloader.Download._wait_retry", lambda self, seconds: None)
    destination = models_dir() / 'truncated.gguf'
    monkeypatch.setattr(lm, '_download_plan', lambda *_: [('https://fixture.invalid/model', destination, 32)])
    monkeypatch.setattr('pm.paths.partials_root', lambda: tmp_path / 'partials')

    # Pin a generous budget: variant selection prices against the machine
    # running the test, and a GPU-less CI runner honestly refuses every
    # build (409) — this test is about the download path, not selection.
    from hermes_cli.local_runtime.estimator import HardwareBudget

    budget = HardwareBudget(usable_vram_bytes=64 << 30,
                            total_device_bytes=64 << 30,
                            ram_available_bytes=64 << 30)
    monkeypatch.setattr("hermes_cli.local_runtime.hardware.probe_budget",
                        lambda **kw: budget)

    from hermes_cli.local_runtime.catalog import CATALOG

    entry_id = CATALOG[0].id
    r = client.post("/api/local-models/download", json={"model_id": entry_id})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    assert job_id

    deadline = time.time() + 10
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/local-models/jobs/{job_id}").json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert status is not None and status["status"] == "error"
    assert 'bytes=0-0' in requests and any(value != 'bytes=0-0' for value in requests)
    assert 'IncompleteRead' in status['error']
    assert not destination.exists()
    assert job_id not in lm._RUNNING
    assert not list(models_dir().glob('*.part'))


def test_download_already_downloaded_short_circuits(client, monkeypatch):
    from hermes_cli.local_runtime.bootstrap import models_dir
    from hermes_cli.local_runtime.catalog import CATALOG, select_variant
    from hermes_cli.local_runtime.estimator import HardwareBudget

    # Pin the budget so the selected variant is deterministic in the test.
    budget = HardwareBudget(usable_vram_bytes=64 << 30, total_device_bytes=64 << 30,
                            ram_available_bytes=64 << 30)
    monkeypatch.setattr("hermes_cli.local_runtime.hardware.probe_budget",
                        lambda **kw: budget)
    choice = select_variant(CATALOG[0], budget)
    assert choice is not None
    from hermes_cli.web_routers.local_models import _download_plan

    for _, dest, _ in _download_plan(CATALOG[0], choice.variant):
        _write_fake_gguf(dest)
    r = client.post("/api/local-models/download", json={"model_id": CATALOG[0].id})
    assert r.status_code == 200
    assert r.json()["already_downloaded"] is True


def test_delete_model(client):
    from hermes_cli.local_runtime.bootstrap import models_dir

    _write_fake_gguf(models_dir() / "Doomed.gguf")
    assert client.delete("/api/local-models/models/Doomed").status_code == 200
    assert not (models_dir() / "Doomed.gguf").exists()
    assert client.delete("/api/local-models/models/Doomed").status_code == 404


@pytest.fixture
def local_default(client, monkeypatch):
    """``status`` for a profile whose main model is ``Mine`` on the managed runtime, with no real
    server or port probe behind it."""
    from hermes_cli.local_runtime import bootstrap, detect
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setattr(lm, "_refresh_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(detect, "detect_server", lambda extra_ports=(): None)
    config_path = lm.config_mod.get_config_path()

    def status(*, on_disk: str | None = None, extra: str = "", enabled: bool = True, provider: str = "llamacpp"):
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            f"model:\n  default: Mine\n  provider: {provider}\n"
            f"local_runtime:\n  enabled: {str(enabled).lower()}\n{extra}", encoding="utf-8")
        if on_disk:
            _write_fake_gguf(bootstrap.models_dir() / f"{on_disk}.gguf")
        return client.get("/api/local-models/status").json()

    return status


@pytest.mark.parametrize("through_hermes", [True, False], ids=["deleted-in-hermes", "deleted-outside"])
def test_status_reports_a_default_whose_file_is_gone_and_leaves_the_config_alone(
    client, local_default, through_hermes,
):
    """#176658: the default stays the user's to change. Clearing it could move chats that were
    meant to stay on this machine to another provider."""
    from hermes_cli.local_runtime.bootstrap import models_dir
    from hermes_cli.web_routers import local_models as lm

    assert local_default(on_disk="Mine")["active_model_missing"] is False
    before = lm.config_mod.get_config_path().read_bytes()

    if through_hermes:
        assert client.delete("/api/local-models/models/Mine").status_code == 200
    else:
        (models_dir() / "Mine.gguf").unlink()

    status = client.get("/api/local-models/status").json()
    assert (status["active_model_id"], status["active_model_missing"]) == ("Mine", True)
    assert lm.config_mod.get_config_path().read_bytes() == before


def test_status_reports_a_missing_default_while_another_profile_keeps_the_server_up(local_default, monkeypatch):
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setattr(lm, "_state_endpoint", lambda: {"base_url": "http://127.0.0.1:1/v1"})
    assert local_default(on_disk="Other", enabled=False)["active_model_missing"] is True


@pytest.mark.parametrize("case", [
    pytest.param({"on_disk": "mine"}, id="same-file-other-case"),
    pytest.param({"provider": "openrouter"}, id="cloud-default"),
    pytest.param({"enabled": False}, id="managed-runtime-off"),
    pytest.param({"extra": "providers:\n  llamacpp:\n    base_url: http://10.0.0.5:8080/v1\n"}, id="own-endpoint"),
])
def test_status_never_reports_a_default_that_is_here_or_served_elsewhere_on_purpose(
    local_default, own_llama_server, case,
):
    """The detected server is up in every case, so each one also proves it is not named needlessly."""
    status = local_default(**case)
    assert (status["active_model_missing"], status["active_model_detected_url"]) == (False, None)


@pytest.fixture
def own_llama_server(local_default, monkeypatch):
    """The user's own llama-server, as detection reports it. Set to ``auth_required`` for a keyed one."""
    from hermes_cli.local_runtime import detect

    own = detect.DetectedServer("http://127.0.0.1:8080/v1", "b1", "/their/Different-Model.gguf", None,
                                router_mode=False, auth_required=False)
    monkeypatch.setattr(detect, "detect_server", lambda extra_ports=(): own)
    return own


def test_status_names_the_detected_server_that_answers_for_a_default_without_a_file(local_default, own_llama_server):
    """It may be the user's own setup or a deleted default answered by another model; the default's name
    cannot settle which, so the server is named and the default is not called missing."""
    status = local_default()
    assert (status["active_model_missing"], status["active_model_detected_url"]) == (False, own_llama_server.base_url)


def test_a_detected_server_new_chats_cannot_use_leaves_the_default_missing(local_default, own_llama_server):
    own_llama_server.auth_required = True
    status = local_default()
    assert (status["active_model_missing"], status["active_model_detected_url"]) == (True, None)


def test_delete_model_still_stops_server_when_engine_is_missing(client, monkeypatch):
    from threading import Event

    from hermes_cli.web_routers import local_models as lm

    _write_fake_gguf(lm.bootstrap.models_dir() / "Doomed.gguf")
    stopped = Event()
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend="auto": None)
    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", SimpleNamespace(proc=None))
    monkeypatch.setattr(lm.bootstrap, "shutdown_local_runtime", stopped.set)
    monkeypatch.setattr(lm.bootstrap, "ensure_local_runtime", lambda config, force: None)
    assert client.delete("/api/local-models/models/Doomed").status_code == 200
    assert stopped.wait(5)


# ── runtime install ──────────────────────────────────────────


def test_runtime_install_rejects_impossible_combo(client, monkeypatch):
    """Impossible platform/backend combos fail the POST itself with the
    resolver's honest message — not a background job that dies silently.
    (win-arm64-vulkan; the old cuda case became real upstream at ~b1036x.)"""
    from pm import paths
    from pm.lock import Lockfile

    lock_path = Path(paths.partials_root()).parent / "unavailable-lock.json"
    Lockfile(lock_path).save()
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock_path)
    r = client.post("/api/local-models/runtime/install", json={"backend": "cpu"})
    assert r.status_code == 400
    assert "not pinned" in r.json()["detail"]


def test_missing_engine_guides_activation_and_start_without_installing(client, monkeypatch):
    import pm
    from hermes_cli.local_runtime import binaries, bootstrap

    _write_fake_gguf(bootstrap.models_dir() / "mine.gguf")
    installs = []
    monkeypatch.setattr(binaries, "installed_engine", lambda *a, **kw: None)
    monkeypatch.setattr(pm, "ensure", lambda name, **kw: installs.append(name))
    job = client.post("/api/local-models/activate", json={"model_id": "mine"}).json()
    result = _poll_job(client, job["job_id"])
    assert result["status"] == "error"
    assert "Install runtime" in result["error"]
    response = client.post("/api/local-models/server", json={"action": "start"})
    assert response.status_code == 409
    assert "Install runtime" in response.json()["detail"]
    status = client.get("/api/local-models/status").json()
    assert not status["enabled"] and not status["active_model_id"]
    assert not installs


def test_server_controls_only_toggle_recovered_profile(client, recovery_profile, monkeypatch):
    from hermes_cli.web_routers import local_models as lm

    starts = []
    monkeypatch.setattr(lm.bootstrap, "get_supervisor", lambda: None)
    monkeypatch.setattr(lm, "_terminate_state_pid", lambda: None)
    monkeypatch.setattr(lm, "_start_local_server", lambda config, detail: starts.append(config["local_runtime"]["backend"]))
    url = "/api/local-models/server?profile=work"
    assert client.post(url, json={"action": "stop"}).status_code == 200
    assert lm._runtime_section()["enabled"] is True
    with lm._config_profile_scope("work"):
        assert lm._runtime_section()["enabled"] is False
    assert client.post(url, json={"action": "start"}).status_code == 200
    assert starts == ["cuda"]
    with lm._config_profile_scope("work"):
        assert lm._runtime_section()["enabled"] is True


@pytest.mark.parametrize("action", ["stop", "start"])
def test_managed_recovery_profile_refuses_server_actions(client, recovery_profile, monkeypatch, action):
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    (recovery_profile / ".managed").write_text("nixos", encoding="utf-8")
    calls = []
    monkeypatch.setitem(lm._SERVER_ACTIONS, action, lambda: calls.append(action))
    response = client.post("/api/local-models/server?profile=work", json={"action": action})
    assert response.status_code == 409
    assert not calls


def test_job_poll_unknown_404s(client):
    assert client.get("/api/local-models/jobs/deadbeef").status_code == 404


def test_eject_without_supervisor_is_not_a_500(client, monkeypatch):
    """Eject on an ADOPTED server (no in-process supervisor — the shape
    every backend restart produces, since boot adopts the running server
    via the state file) must route through the persisted endpoint, not
    crash. Regression: _state_endpoint was only imported inside the
    status route, so eject raised NameError -> 500 for every adopted-
    server session."""
    monkeypatch.setattr(
        "hermes_cli.local_runtime.bootstrap.get_supervisor", lambda: None)
    # No running server either: the route must answer 409 (no server),
    # never a NameError 500.
    monkeypatch.setattr(
        "hermes_cli.web_routers.local_models._state_endpoint", lambda: None)
    r = client.post("/api/local-models/eject", json={"model_id": "anything"})
    assert r.status_code == 409, (r.status_code, r.text)


def test_download_tolerates_stale_catalog_size(client, monkeypatch):
    """Upstream re-uploads make catalog sizes stale; a download whose
    delivered bytes are self-consistent with the SERVER's declared length
    must succeed even when the catalog said something else. (This is the
    tolerance the sha removal was for — being out of date must not break
    downloads.)"""

    body = b"x" * 48  # server-consistent: Content-Length == body length

    monkeypatch.setattr(
        "pm.downloader._OPENER", _FakeRangeOpener(body))

    from hermes_cli.local_runtime.estimator import HardwareBudget

    budget = HardwareBudget(usable_vram_bytes=64 << 30,
                            total_device_bytes=64 << 30,
                            ram_available_bytes=64 << 30)
    monkeypatch.setattr("hermes_cli.local_runtime.hardware.probe_budget",
                        lambda **kw: budget)
    # Keep the post-download server bounce out of this unit.
    monkeypatch.setattr(
        "hermes_cli.local_runtime.bootstrap.refresh_local_runtime",
        lambda: False)

    from hermes_cli.local_runtime.catalog import CATALOG

    # Catalog size for this entry is in the tens of GB — wildly stale
    # versus our 48-byte body. The download must still land.
    entry_id = CATALOG[0].id
    r = client.post("/api/local-models/download", json={"model_id": entry_id})
    assert r.status_code == 200
    job_id = r.json()["job_id"]

    deadline = time.time() + 10
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/local-models/jobs/{job_id}").json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert status is not None and status["status"] == "done", status.get("error")


def test_download_survives_a_held_finished_file(client, monkeypatch):
    """The finished file is often still open to an antivirus or indexing scan when it is
    published (Windows), which refuses the rename with a permission error. The job must wait the
    hold out and land the file — not copy it, and not report a complete download as failed."""

    body = b"x" * 48

    monkeypatch.setattr("pm.downloader._OPENER", _FakeRangeOpener(body))

    real_replace = os.replace
    refusals = []

    def held_at_first(src, dst):
        if str(src).endswith(".download") and len(refusals) < 2:
            refusals.append(src)
            raise PermissionError(13, "Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", held_at_first)

    from hermes_cli.local_runtime.estimator import HardwareBudget

    budget = HardwareBudget(usable_vram_bytes=64 << 30,
                            total_device_bytes=64 << 30,
                            ram_available_bytes=64 << 30)
    monkeypatch.setattr("hermes_cli.local_runtime.hardware.probe_budget",
                        lambda **kw: budget)
    monkeypatch.setattr(
        "hermes_cli.local_runtime.bootstrap.refresh_local_runtime",
        lambda: False)

    from hermes_cli.local_runtime.bootstrap import models_dir
    from hermes_cli.local_runtime.catalog import CATALOG

    r = client.post("/api/local-models/download", json={"model_id": CATALOG[0].id})
    assert r.status_code == 200
    job_id = r.json()["job_id"]

    deadline = time.time() + 15
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/local-models/jobs/{job_id}").json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert status is not None and status["status"] == "done", status.get("error")
    assert len(refusals) == 2
    assert not list(models_dir().glob("*.part"))
    assert any(p.read_bytes() == body for p in models_dir().glob("*.gguf"))


def test_download_pause_and_resume_unknown_404(client):
    assert client.post("/api/local-models/download/pause",
                       json={"job_id": "deadbeef"}).status_code == 404
    assert client.post("/api/local-models/download/resume",
                       json={"job_id": "deadbeef"}).status_code == 404


# ── pause / resume against a real loopback range server ──────


def _pin_budget(monkeypatch):
    """Deterministic variant selection: a generous GPU budget so the
    download path (not selection) is what the test exercises."""
    from hermes_cli.local_runtime.estimator import HardwareBudget

    budget = HardwareBudget(usable_vram_bytes=64 << 30,
                            total_device_bytes=64 << 30,
                            ram_available_bytes=64 << 30)
    monkeypatch.setattr("hermes_cli.local_runtime.hardware.probe_budget",
                        lambda **kw: budget)


def _serve_plan(monkeypatch, dl_server, tmp_partials, bodies):
    """Point the download plan at the real loopback range server: one
    served body per plan file, dests under the temp models dir, partials
    under a temp dir (never the machine's cache)."""
    from pm import paths as pm_paths
    from tests.pm._range_server import RangeHandler
    from hermes_cli.local_runtime.bootstrap import models_dir
    from hermes_cli.web_routers import local_models as lm

    RangeHandler.chunk = 128 * 1024
    RangeHandler.slow_per_chunk = 0.2
    RangeHandler.payloads = {}
    plan = []
    for name, body in bodies.items():
        RangeHandler.payloads[f"/{name}"] = body
        dest = models_dir() / f"{name}.gguf"
        plan.append((_srv_url(dl_server, f"/{name}"), dest, len(body)))
    monkeypatch.setattr(pm_paths, "partials_root", lambda: Path(tmp_partials))
    monkeypatch.setattr(lm, "_download_plan", lambda entry, variant: plan)
    monkeypatch.setattr(
        "hermes_cli.local_runtime.bootstrap.refresh_local_runtime",
        lambda: False)
    return plan


def _poll_job(client, job_id, deadline_s=15, until=("paused", "done", "error")):
    deadline = time.time() + deadline_s
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/local-models/jobs/{job_id}").json()
        if status["status"] in until:
            return status
        time.sleep(0.03)
    return status


def _pause_when_flowing(client, job_id):
    """Pause once bytes are actually moving, so the pause lands mid-flight
    (the downloader stops between chunks) rather than before the probe."""
    deadline = time.time() + 15
    while time.time() < deadline:
        status = client.get(f"/api/local-models/jobs/{job_id}").json()
        if (status.get("done_bytes") or 0) > 0:
            break
        time.sleep(0.03)
    deadline = time.time() + 15
    while time.time() < deadline:
        pr = client.post("/api/local-models/download/pause",
                         json={"job_id": job_id})
        if pr.status_code == 200 and pr.json().get("paused") is True:
            return
        time.sleep(0.03)
    raise AssertionError("pause never reached the live download handle")


_BIG_BODY = bytes(range(256)) * (8 * 1024 * 1024 // 256)  # 8 MiB, deterministic


def test_download_resume_completes_bytes(client, monkeypatch, dl_server,
                                         tmp_path):
    """Resume after a mid-flight pause finishes the remaining ranges and
    stages the exact file the server serves."""
    _pin_budget(monkeypatch)
    from tests.pm._range_server import RangeHandler
    from hermes_cli.local_runtime.bootstrap import models_dir
    from hermes_cli.local_runtime.catalog import CATALOG
    from hermes_cli.web_routers import local_models as lm

    _serve_plan(monkeypatch, dl_server, tmp_path / "partials",
                {"PartA": _BIG_BODY})

    job_id = client.post("/api/local-models/download",
                         json={"model_id": CATALOG[0].id}).json()["job_id"]
    _pause_when_flowing(client, job_id)
    status = _poll_job(client, job_id)
    assert status["status"] == "paused", status

    RangeHandler.slow_per_chunk = 0.0   # let the resume run at full speed
    assert status["error"] is None
    assert lm._RUNNING[job_id].get("resume") is not None
    partials = list((tmp_path / "partials").glob("*.part"))
    assert partials and any(p.stat().st_size > 0 for p in partials)
    assert client.post("/api/local-models/download/resume",
                       json={"job_id": job_id}).json()["resumed"] is True

    status = _poll_job(client, job_id, until=("done", "error"))
    assert status["status"] == "done", status
    assert (models_dir() / "PartA.gguf").read_bytes() == _BIG_BODY
    # Finished jobs release their handles again.
    assert job_id not in lm._RUNNING


def test_repeated_resume_never_spawns_concurrent_writers(
        client, monkeypatch, dl_server, tmp_path):
    """Spamming resume while a worker is already running must not build a
    second Download — one writer per job, ever."""
    import threading as _threading

    _pin_budget(monkeypatch)
    from tests.pm._range_server import RangeHandler
    from hermes_cli.local_runtime.catalog import CATALOG
    from hermes_cli.web_routers import local_models as lm

    _serve_plan(monkeypatch, dl_server, tmp_path / "partials",
                {"PartA": _BIG_BODY})

    job_id = client.post("/api/local-models/download",
                         json={"model_id": CATALOG[0].id}).json()["job_id"]
    _pause_when_flowing(client, job_id)
    assert _poll_job(client, job_id)["status"] == "paused"

    built = []
    started = _threading.Event()
    release = _threading.Event()
    real_download = lm.Download

    class _Counting(real_download):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            built.append(self)

        def run(self, *a, **kw):
            started.set()
            assert release.wait(timeout=15)
            return super().run(*a, **kw)

    monkeypatch.setattr(lm, "Download", _Counting)

    try:
        client.post("/api/local-models/download/resume", json={"job_id": job_id})
        assert started.wait(timeout=15), "resume never built a Download"
        # Keep the real downloader parked while repeated requests contend.
        for _ in range(2):
            response = client.post("/api/local-models/download/resume", json={"job_id": job_id})
            assert response.json()["resumed"] is False
        assert len(built) == 1
    finally:
        RangeHandler.slow_per_chunk = 0.0
        release.set()
    status = _poll_job(client, job_id, until=("done", "error"))
    assert status["status"] == "done", status


def test_quickstart_pause_stops_the_sequence(client, monkeypatch, dl_server,
                                             tmp_path):
    """A quickstart paused mid-download must stop dead: no second file, no
    server start, no default assignment — the job parks for a resume, and
    its resume handle stays registered."""
    _pin_budget(monkeypatch)
    from tests.pm._range_server import RangeHandler
    from hermes_cli.web_routers import local_models as lm

    _serve_plan(monkeypatch, dl_server, tmp_path / "partials",
                {"QsPartA": _BIG_BODY, "QsPartB": _BIG_BODY})
    from hermes_cli.local_runtime.binaries import Engine

    monkeypatch.setattr("hermes_cli.local_runtime.binaries.installed_engine",
                        lambda *args, **kwargs: Engine("cpu", "b99999", Path("unused")))
    monkeypatch.setattr(lm, "_runtime_target",
                        lambda requested=None: ("b1", "cpu"))

    calls = {"server": 0, "assign": 0}

    def _fail_server(*a, **kw):
        calls["server"] += 1
        raise RuntimeError("server must not start after a pause")

    monkeypatch.setattr(
        "hermes_cli.local_runtime.bootstrap.ensure_local_runtime", _fail_server)

    class _RecordLate:
        def __call__(self, *a, **kw):
            calls["assign"] += 1

    monkeypatch.setattr(lm.web_deps, "late", _RecordLate())

    from hermes_cli.local_runtime.catalog import CATALOG

    job_id = client.post("/api/local-models/quickstart",
                         json={"model_id": CATALOG[0].id}).json()["job_id"]
    _pause_when_flowing(client, job_id)

    status = _poll_job(client, job_id)
    assert status["status"] == "paused", status
    assert calls == {"server": 0, "assign": 0}
    # The second plan file must never have been touched after the pause.
    from hermes_cli.local_runtime.bootstrap import models_dir

    assert not (models_dir() / "QsPartB.gguf").exists()
    assert lm._RUNNING[job_id].get("resume") is not None
    assert lm._QUICKSTART_LOCK.locked(), "paused quickstart must retain setup ownership"

    def activate(*args, **kwargs):
        calls["server"] += 1

    def assign(*args, **kwargs):
        calls["assign"] += 1

    monkeypatch.setattr(lm, "_ensure_server", activate)
    monkeypatch.setattr(lm, "_assign_default", assign)
    RangeHandler.slow_per_chunk = 0
    assert client.post("/api/local-models/quickstart", json={"model_id": CATALOG[0].id}).status_code == 409
    assert client.post("/api/local-models/download/resume", json={"job_id": job_id}).json()["resumed"]
    status = _poll_job(client, job_id, until=("done", "error"))
    assert status["status"] == "done", status
    assert calls == {"server": 1, "assign": 1}
    assert (models_dir() / "QsPartA.gguf").read_bytes() == _BIG_BODY
    assert (models_dir() / "QsPartB.gguf").read_bytes() == _BIG_BODY
    assert job_id not in lm._RUNNING
    assert not lm._QUICKSTART_LOCK.locked()


def test_download_failure_releases_resume_handle(client, monkeypatch):
    from hermes_cli.local_runtime.catalog import CATALOG
    from hermes_cli.web_routers import local_models as lm

    _pin_budget(monkeypatch)
    monkeypatch.setattr(lm, "_download_plan", lambda *args: [])

    def fail(*args):
        raise OSError("download failed")

    monkeypatch.setattr(lm, "_download_job", fail)
    job_id = client.post("/api/local-models/download", json={"model_id": CATALOG[0].id}).json()["job_id"]
    status = _poll_job(client, job_id)
    assert status["status"] == "error", status
    assert job_id not in lm._RUNNING
