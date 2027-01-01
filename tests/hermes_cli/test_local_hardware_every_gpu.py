"""The hardware read-out lists every NVIDIA card (#171521), from a real stand-in ``nvidia-smi`` process.

One card answers exactly what it always did. Models are still fitted to the first card.
"""

import itertools
import json
import sys
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from hermes_cli.local_runtime import hardware
from hermes_cli.local_runtime.estimator import HardwareBudget

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a shell script")

TI = "16380, 16000, NVIDIA GeForce RTX 4060 Ti, 0x280310DE, 380, 34"
TI_IDLE = "16380, 16377, NVIDIA GeForce RTX 4060 Ti, 0x280310DE, 3, 0"
BIG = "24564, 4000, NVIDIA GeForce RTX 4090, 0x268410DE, 20564, 91"
SILENT = "2048, 1900, NVIDIA GeForce GT 710, 0x128B10DE, 148, [N/A]"
MIB = 1 << 20


def _gpu(index, name, util, used, total):
    return {"index": index, "name": name, "util_percent": util, "vram_used_bytes": used * MIB, "vram_total_bytes": total * MIB}


@pytest.fixture
def host(monkeypatch, tmp_path):
    def read(*rows, code=0, cpu_engine=False):
        smi, out = tmp_path / "nvidia-smi", tmp_path / "rows"
        out.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
        smi.write_text(f"#!/bin/sh\necho start >> '{tmp_path}/starts'\ncat '{out}'\nexit {code}\n", encoding="utf-8")
        smi.chmod(0o755)
        monkeypatch.setattr(hardware, "_nvidia_smi_path", lambda: str(smi))
        monkeypatch.setattr(hardware, "_gpu_query_cache", None)
        monkeypatch.setattr(hardware, "_device_pool_view", lambda: None)  # not this host's own driver
        monkeypatch.setattr(hardware, "_accelerator_device", lambda **_: None)
        monkeypatch.setattr(hardware, "_model_engine_backend", lambda: "cpu" if cpu_engine else "cuda")
        monkeypatch.setattr(hardware, "_ram_bytes", lambda: (64 << 30, 32 << 30))
        from hermes_cli.web_routers import local_models
        app = FastAPI()
        app.include_router(local_models.router)
        return TestClient(app).get("/api/local-models/hardware")
    return read


def test_one_card_answers_byte_for_byte_what_it_always_did(host):
    assert host(TI).text == json.dumps({
        "uma": False, "vram_total_bytes": 17175674880, "vram_usable_bytes": 14629732352,
        "ram_total_bytes": 64 << 30, "ram_available_bytes": 32 << 30, "vram_label": "16.0 GB",
        "gpu_name": "NVIDIA GeForce RTX 4060 Ti", "gpu_util_percent": 34, "vram_used_bytes": 380 * MIB,
    }, separators=(",", ":"))


@pytest.mark.parametrize("rows, gpus", [
    ((TI, TI_IDLE), [_gpu(0, "NVIDIA GeForce RTX 4060 Ti", 34, 380, 16380), _gpu(1, "NVIDIA GeForce RTX 4060 Ti", 0, 3, 16380)]),
    ((TI, BIG), [_gpu(0, "NVIDIA GeForce RTX 4060 Ti", 34, 380, 16380), _gpu(1, "NVIDIA GeForce RTX 4090", 91, 20564, 24564)]),
    ((TI, SILENT), [_gpu(0, "NVIDIA GeForce RTX 4060 Ti", 34, 380, 16380), _gpu(1, "NVIDIA GeForce GT 710", None, 148, 2048)]),
    ((SILENT, BIG), [_gpu(0, "NVIDIA GeForce GT 710", None, 148, 2048), _gpu(1, "NVIDIA GeForce RTX 4090", 91, 20564, 24564)]),
], ids=["two-alike", "mixed", "second-reports-no-load", "first-reports-no-load"])
def test_every_card_is_listed_and_the_rest_of_the_answer_is_the_first_cards(host, rows, gpus):
    alone = host(rows[0]).json()
    several = host(*rows).json()
    assert several.pop("gpus") == gpus
    assert several == alone


def test_model_fitting_still_reads_the_first_card(host):
    host(TI, BIG)
    budget = hardware.probe_budget(planning=True)
    assert isinstance(budget, HardwareBudget)
    assert (budget.total_device_bytes, budget.gpu_name) == (16380 * MIB, "NVIDIA GeForce RTX 4060 Ti")


@pytest.mark.parametrize("rows, options", [((), {}), ((TI, BIG), {"code": 9}), ((TI, BIG), {"cpu_engine": True})],
                         ids=["no-card", "query-failed", "cpu-engine"])
def test_no_card_list_where_no_card_is_shown(host, rows, options):
    answer = host(*rows, **options).json()
    assert "gpus" not in answer and answer["gpu_name"] is None


@pytest.mark.parametrize("rows", [(TI,), (TI, BIG), (SILENT, BIG)], ids=["one-card", "two-cards", "first-reports-no-load"])
def test_a_slow_driver_is_asked_once_beyond_the_budget_probe(host, monkeypatch, tmp_path, rows):
    """A read slower than the cache's TTL is never reused, so every extra read is another wait of seconds."""
    ticks = itertools.count(step=6)  # each look at the clock is later than the TTL
    monkeypatch.setattr(hardware, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    starts = tmp_path / "starts"
    host(*rows)
    endpoint = len(starts.read_text(encoding="utf-8").splitlines())
    starts.write_text("", encoding="utf-8")
    hardware.probe_budget()
    budget = len(starts.read_text(encoding="utf-8").splitlines())
    assert budget >= 1
    assert endpoint == budget + 1
