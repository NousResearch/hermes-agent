"""Which processes drive a System Resources meter: "my VRAM is full, who has it?".

Each meter in the Desktop's System Resources panel (GPU utilization, GPU memory, RAM) expands to
the processes behind it. Rows are grouped by executable name, so a browser's dozen child processes
read as one entry with a count, the way an OS task manager groups an app.

Sources per metric and host:

- RAM: psutil resident set size, every OS.
- GPU memory on Windows: the WDDM per-process counters (``\\GPU Process Memory(*)\\Dedicated
  Usage``) read in-process through PDH. nvidia-smi reports ``[N/A]`` for per-process memory under
  WDDM, so it cannot answer there; the counters also cover every GPU vendor.
- GPU utilization on Windows: ``\\GPU Engine(*)\\Utilization Percentage``, two samples apart.
  A process's figure is its busiest engine type, the number Task Manager shows.
- GPU metrics elsewhere: nvidia-smi (``--query-compute-apps`` for memory, ``pmon`` for
  utilization). NVIDIA only; other hosts return no rows and the UI says so.

Read only while a meter is expanded, never on the status bar's 5 s poll.
"""

from __future__ import annotations

import csv
import ctypes
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum

import psutil

from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli.local_runtime.hardware import _nvidia_smi_path

logger = logging.getLogger(__name__)

TOP_N = 5


class Metric(str, Enum):
    GPU_UTIL = "gpu_util"
    VRAM = "vram"
    RAM = "ram"


class Unit(str, Enum):
    BYTES = "bytes"
    PERCENT = "percent"


@dataclass(frozen=True)
class Sample:
    """One process's share of a metric: bytes, or percent of the device."""

    pid: int
    name: str
    value: float


@dataclass(frozen=True)
class ProcessGroup:
    name: str
    count: int
    value: float


_UNITS = {Metric.GPU_UTIL: Unit.PERCENT, Metric.VRAM: Unit.BYTES, Metric.RAM: Unit.BYTES}
# Noise floors: every window owns a few MiB of GPU surfaces, and an idle compositor ticks at 0-1%.
_FLOORS = {Metric.GPU_UTIL: 1.0, Metric.VRAM: float(16 << 20), Metric.RAM: float(1 << 20)}


def _process_name(pid: int, fallback: str = "") -> str:
    with suppress(psutil.Error):
        return psutil.Process(pid).name()
    return fallback or f"PID {pid}"


def _basename(path: str) -> str:
    return path.strip().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


# ── Windows: PDH performance counters, in-process (no spawn, ~150 ms) ──
_PDH_MORE_DATA = 0x800007D2
_PDH_FMT_DOUBLE = 0x00000200
_PDH_CSTATUS_OK = (0x0, 0x1)  # VALID_DATA, NEW_DATA
# Rate counters need two collections; this gap is long enough to be meaningful, short enough to feel instant.
_RATE_SAMPLE_GAP_S = 0.5


def _pdh_instances(counter_path: str, *, rate: bool) -> list[tuple[str, float]] | None:
    """Every instance of one PDH counter as ``(instance name, value)``; None when unreadable."""
    from ctypes import wintypes

    class _Value(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                        ("largeValue", ctypes.c_longlong), ("wideValue", ctypes.c_wchar_p)]

        _anonymous_ = ("u",)
        _fields_ = [("CStatus", wintypes.DWORD), ("u", _U)]

    class _Item(ctypes.Structure):
        _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _Value)]

    pdh = ctypes.WinDLL("pdh")
    query, counter = ctypes.c_void_p(), ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
        return None
    try:
        if pdh.PdhAddEnglishCounterW(query, counter_path, None, ctypes.byref(counter)) != 0:
            return None
        if pdh.PdhCollectQueryData(query) != 0:
            return None
        if rate:
            time.sleep(_RATE_SAMPLE_GAP_S)
            if pdh.PdhCollectQueryData(query) != 0:
                return None
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        status = pdh.PdhGetFormattedCounterArrayW(counter, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                  ctypes.byref(count), None) & 0xFFFFFFFF
        if status != _PDH_MORE_DATA:
            return [] if status == 0 else None
        buf = (ctypes.c_byte * size.value)()
        if pdh.PdhGetFormattedCounterArrayW(counter, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                            ctypes.byref(count), buf) != 0:
            return None
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return [(items[i].szName or "", float(items[i].FmtValue.doubleValue))
                for i in range(count.value) if items[i].FmtValue.CStatus in _PDH_CSTATUS_OK]
    finally:
        pdh.PdhCloseQuery(query)


def _wddm_pid(instance: str) -> int | None:
    """``pid_1234_luid_..._phys_0[_eng_3_engtype_3D]`` -> 1234."""
    parts = instance.split("_")
    if len(parts) < 2 or parts[0] != "pid":
        return None
    with suppress(ValueError):
        return int(parts[1])
    return None


def _wddm_vram(instances: Iterable[tuple[str, float]]) -> list[Sample]:
    """Dedicated GPU memory per PID, summed across adapters."""
    by_pid: dict[int, float] = {}
    for instance, value in instances:
        pid = _wddm_pid(instance)
        if pid is not None:
            by_pid[pid] = by_pid.get(pid, 0.0) + max(0.0, value)
    return [Sample(pid, _process_name(pid), used) for pid, used in by_pid.items()]


def _wddm_util(instances: Iterable[tuple[str, float]]) -> list[Sample]:
    """Per PID: engines of one type summed, then the busiest type (Task Manager's GPU column)."""
    by_pid_type: dict[tuple[int, str], float] = {}
    for instance, value in instances:
        pid = _wddm_pid(instance)
        if pid is None:
            continue
        engtype = instance.rsplit("_engtype_", 1)[-1] if "_engtype_" in instance else ""
        key = (pid, engtype)
        by_pid_type[key] = by_pid_type.get(key, 0.0) + max(0.0, value)
    busiest: dict[int, float] = {}
    for (pid, _engtype), value in by_pid_type.items():
        busiest[pid] = max(busiest.get(pid, 0.0), min(100.0, value))
    return [Sample(pid, _process_name(pid), util) for pid, util in busiest.items()]


def _windows_vram() -> list[Sample]:
    return _wddm_vram(_pdh_instances(r"\GPU Process Memory(*)\Dedicated Usage", rate=False) or [])


def _windows_gpu_util() -> list[Sample]:
    return _wddm_util(_pdh_instances(r"\GPU Engine(*)\Utilization Percentage", rate=True) or [])


# ── NVIDIA (Linux, WSL, macOS eGPU-less hosts return nothing) ──
def _nvidia_smi(*args: str) -> str:
    exe = _nvidia_smi_path()
    if exe is None:
        return ""
    with suppress(OSError, subprocess.TimeoutExpired):
        out = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=10, creationflags=windows_hide_flags(), check=False)
        if out.returncode == 0:
            return out.stdout
    return ""


def _parse_compute_apps(stdout: str) -> list[Sample]:
    """``pid, name, MiB`` rows (one per GPU per process); ``[N/A]`` rows are dropped."""
    samples = []
    for row in csv.reader(stdout.strip().splitlines(), skipinitialspace=True):
        if len(row) < 3:
            continue
        with suppress(ValueError):
            pid, used = int(row[0]), float(int(row[2]) << 20)
            samples.append(Sample(pid, _process_name(pid, _basename(row[1])), used))
    return samples


def _parse_pmon(stdout: str) -> list[Sample]:
    """``nvidia-smi pmon -s u`` rows: ``gpu pid type sm mem enc dec [jpg ofa] command``; ``-`` is idle."""
    samples = []
    header: list[str] = []
    for line in stdout.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "#":
            header = header or fields[1:]
            continue
        if not header or "pid" not in header or "sm" not in header or len(fields) < len(header):
            continue
        with suppress(ValueError):
            pid = int(fields[header.index("pid")])
            sm = fields[header.index("sm")]
            command = fields[header.index("command")] if "command" in header else ""
            samples.append(Sample(pid, _process_name(pid, command), 0.0 if sm == "-" else float(sm)))
    return samples


def _nvidia_vram() -> list[Sample]:
    return _parse_compute_apps(_nvidia_smi("--query-compute-apps=pid,process_name,used_memory",
                                           "--format=csv,noheader,nounits"))


def _nvidia_gpu_util() -> list[Sample]:
    return _parse_pmon(_nvidia_smi("pmon", "-c", "1", "-s", "u"))


# ── RAM: every OS ──
def _ram() -> list[Sample]:
    samples = []
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        mem = proc.info.get("memory_info")
        if mem is not None:
            samples.append(Sample(proc.info["pid"], proc.info.get("name") or f"PID {proc.info['pid']}",
                                  float(mem.rss)))
    return samples


_READERS: dict[tuple[str, Metric], Callable[[], list[Sample]]] = {
    ("win32", Metric.VRAM): _windows_vram,
    ("win32", Metric.GPU_UTIL): _windows_gpu_util,
    ("*", Metric.VRAM): _nvidia_vram,
    ("*", Metric.GPU_UTIL): _nvidia_gpu_util,
    ("*", Metric.RAM): _ram,
}


def group_by_name(samples: Iterable[Sample], metric: Metric, limit: int = TOP_N) -> list[ProcessGroup]:
    """Fold samples into one row per executable name, biggest first, noise floor dropped.

    Bytes add up across a name's processes; utilization adds too, capped at the device's 100%.
    """
    totals: dict[str, tuple[int, float]] = {}
    for sample in samples:
        count, value = totals.get(sample.name, (0, 0.0))
        totals[sample.name] = (count + 1, value + sample.value)
    cap = 100.0 if _UNITS[metric] is Unit.PERCENT else float("inf")
    groups = [ProcessGroup(name, count, min(cap, value)) for name, (count, value) in totals.items()
              if value >= _FLOORS[metric]]
    groups.sort(key=lambda g: g.value, reverse=True)
    return groups[:limit]


def top_processes(metric: Metric, limit: int = TOP_N) -> dict:
    """The wire shape for ``/api/local-models/processes``: the metric's unit and its top groups."""
    reader = _READERS.get((sys.platform, metric)) or _READERS[("*", metric)]
    try:
        samples = reader()
    except OSError as exc:  # PDH or a driver DLL missing, or the counter set absent on this build
        logger.debug("top-processes read failed for %s: %r", metric.value, exc)
        samples = []
    rows = group_by_name(samples, metric, limit)
    return {
        "metric": metric.value,
        "unit": _UNITS[metric].value,
        "processes": [{"name": g.name, "count": g.count, "value": round(g.value, 1)} for g in rows],
    }
