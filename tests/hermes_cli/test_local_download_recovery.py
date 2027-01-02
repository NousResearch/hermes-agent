"""Recovering an interrupted local-model download.

Real router, real PM downloader, real loopback range server: a transfer an
earlier process left behind is reported as verified bytes on the catalog row,
"start over" discards only that model's unfinished files, and a body that is
not a GGUF model never lands as a ready model.
"""

from __future__ import annotations

import time
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from tests.pm._range_server import RangeHandler, url
from tests.pm._range_server import dl_server as dl_server  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from hermes_cli import web_server
    from hermes_cli.local_runtime import catalog, hardware
    from hermes_cli.local_runtime.estimator import HardwareBudget
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setattr(catalog, "refresh_catalog_soon", lambda: None)
    budget = HardwareBudget(usable_vram_bytes=64 << 30, total_device_bytes=64 << 30, ram_available_bytes=64 << 30)
    monkeypatch.setattr(hardware, "probe_budget", lambda **kw: budget)
    monkeypatch.setattr(lm, "_JOBS", {})
    monkeypatch.setattr(lm, "_RUNNING", {})
    monkeypatch.setattr(lm.bootstrap, "refresh_local_runtime", lambda: False)
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return test_client


def _poll(client, job_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get(f"/api/local-models/jobs/{job_id}").json()
        if job["status"] in ("done", "error", "paused"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"job did not settle: {job}")


def _serve_plan(monkeypatch, server, entry, variant):
    """Point every file of the variant's plan at the loopback server; return (plan, payloads)."""
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setattr(lm, "_hf_url", lambda repo, path, revision="main": url(server, "/" + path.rsplit("/", 1)[-1]))
    plan = lm._download_plan(entry, variant)
    payloads = {}
    for index, (source_url, dest, _) in enumerate(plan):
        payloads[dest] = b"GGUF" + bytes([index % 251]) * ((4 << 20) + index)
        RangeHandler.payloads[urlsplit(source_url).path] = payloads[dest]
    return plan, payloads


def _row(client, entry_id):
    return next(m for m in client.get("/api/local-models/catalog").json()["models"] if m["id"] == entry_id)


def test_an_earlier_transfer_shows_its_saved_bytes_and_start_over_spares_other_models(client, monkeypatch, dl_server):
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.local_runtime.catalog import CATALOG, select_variant
    from hermes_cli.local_runtime.hardware import probe_budget
    from pm.downloader import Download, DownloadPaused, Source

    entry = CATALOG[0]
    variant = select_variant(entry, probe_budget()).variant
    plan, payloads = _serve_plan(monkeypatch, dl_server, entry, variant)
    first_url, first_dest, _ = plan[0]

    # An earlier process got part-way through the first file, then went away.
    RangeHandler.chunk = 64 << 10
    RangeHandler.slow_per_chunk = 0.002
    dl = Download([Source(first_url, first_dest)])

    def stop_mid_file(done, total, ranges):
        if done >= 1 << 20:
            dl.pause()

    with pytest.raises(DownloadPaused):
        dl.run(progress=stop_mid_file)
    assert not first_dest.exists()

    other = bootstrap.models_dir() / "Unrelated-Q4_K_M.gguf"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_bytes(b"GGUF" + b"\x00" * 1024)

    row = _row(client, entry.id)
    assert row["downloaded"] is False
    assert 0 < row["saved_bytes"] < len(payloads[first_dest])

    response = client.post("/api/local-models/download/discard", json={"model_id": entry.id})
    assert response.status_code == 200, response.text
    assert response.json()["discarded"] is True
    assert "saved_bytes" not in _row(client, entry.id) or _row(client, entry.id)["saved_bytes"] == 0
    assert other.read_bytes().startswith(b"GGUF"), "start over touched another model's file"

    # The next download starts that file from byte zero and completes it.
    RangeHandler.slow_per_chunk = 0.0
    RangeHandler.ranges_seen = []
    job_id = client.post("/api/local-models/download", json={"model_id": entry.id}).json()["job_id"]
    assert _poll(client, job_id)["status"] == "done"
    assert first_dest.read_bytes() == payloads[first_dest]
    assert any(path == urlsplit(first_url).path and start == 0 for path, start, _ in RangeHandler.ranges_seen)


def test_a_body_that_is_not_a_model_never_lands_as_ready(client, monkeypatch, dl_server):
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.web_routers import local_models as lm

    # A server that ignores ranges and answers with a sign-in page instead of the file.
    RangeHandler.no_range = True
    RangeHandler.payloads["/broken.gguf"] = b"<!doctype html><title>Sign in</title>" + b" " * (2 << 20)
    monkeypatch.setattr(lm, "_hf_url", lambda repo, path, revision="main": url(dl_server, "/" + path))
    job_id = client.post("/api/local-models/download-browsed", json={"repo": "a/b", "paths": ["broken.gguf"]}).json()["job_id"]
    job = _poll(client, job_id)
    assert job["status"] == "error", job
    assert "GGUF" in job["error"]
    assert not (bootstrap.models_dir() / "broken.gguf").exists()
    assert "broken" not in bootstrap.staged_model_ids()
