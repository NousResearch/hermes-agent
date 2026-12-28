from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from hermes_platform.host import facts

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("AMD64", "amd64"),
        ("x86_64", "amd64"),
        ("aarch64", "arm64"),
        ("ARM64", "arm64"),
        ("i386", "x86"),
        ("weird", "unknown"),
    ],
)
def test_normalize_arch(raw: str, expected: str) -> None:
    assert facts.normalize_arch(raw) == expected

@pytest.mark.parametrize(
    ("wow64_native", "machine", "expected"),
    [
        (0xAA64, "AMD64", "arm64"),
        (0xAA64, "ARM64", "arm64"),  # x64 Python on an N1X, measured: platform.machine() is native
        (None, "x86_64", "amd64"),
        (None, "unknown", "unknown"),
    ],
)
def test_windows_native_arch_precedence(wow64_native: int | None, machine: str, expected: str) -> None:
    assert facts.windows_native_arch(wow64_native=wow64_native, machine=machine) == expected


# Display-class registry rows measured on an NVIDIA N1X laptop.
_N1X_DISPLAY_ROWS = [
    ("0000", r"pci\ven_10de&dev_2e03&subsys_33091043", "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"),
    ("0001", r"acpi\ven_nvda&dev_200a&rev_0034", "NVIDIA NPU"),
    ("0002", r"pci\ven_10de&dev_2e06&subsys_33091043", "NVIDIA RTX Spark N1X (5120-core Blackwell RTX GPU)"),
    ("0003", "RdpIdd_IndirectDisplay", "Microsoft Remote Display Adapter"),
    ("Configuration", "", ""),
]


@pytest.mark.parametrize(
    ("rows", "gpu_class"),
    [
        (_N1X_DISPLAY_ROWS, "nvidia"),
        ([("0000", "RdpIdd_IndirectDisplay", "Microsoft Remote Display Adapter")], "none"),
        ([("0000", "", "")], "unknown"),
    ],
)
def test_windows_display_adapters_classify_the_gpu(rows, gpu_class) -> None:
    adapters = facts.parse_windows_display_adapters(rows)
    assert facts.classify_gpu_vendors([vendor for vendor, _, _ in adapters]) == gpu_class


@pytest.mark.parametrize(
    ("cpuinfo", "vendor"),
    [
        ("processor : 0\nvendor_id : GenuineIntel\nmodel name : Intel Xeon\n", "GenuineIntel"),
        ("processor : 0\nCPU implementer : 0x41\nCPU part : 0xd87\n", "ARM"),
        ("processor : 0\nCPU implementer : 0x61\n", "Apple"),
        ("processor : 0\nCPU implementer : 0xee\n", ""),
        ("processor : 0\n", ""),
    ],
)
def test_cpu_vendor_from_cpuinfo(cpuinfo: str, vendor: str) -> None:
    assert facts.parse_cpuinfo_vendor(cpuinfo) == vendor

@pytest.mark.parametrize(
    ("text", "device_tree_model", "expected"),
    [
        (
            "Hardware : Fallback board\nmodel name : Primary CPU\n",
            "Ignored_Model\0",
            "Primary CPU",
        ),
        ("processor : 0\nHardware : ARM Board\n", "Ignored_Model\0", "ARM Board"),
        ("processor : 0\n", "Vendor_Board_Name\0", "Vendor Board Name"),
    ],
)
def test_parse_cpuinfo_fallbacks(
    text: str,
    device_tree_model: str,
    expected: str,
) -> None:
    assert facts.parse_cpuinfo(text, device_tree_model=device_tree_model) == expected

@pytest.fixture
def cleared_fact_caches():
    facts.clear_caches()
    yield
    facts.clear_caches()

@pytest.mark.platforms("windows")
@pytest.mark.parametrize("native, expected, calls", [(0xAA64, "arm64", 0), (0x8664, "amd64", 0),
                                                     (0x014C, "x86", 0), (None, "amd64", 1), (0xFFFF, "amd64", 1)])
def test_windows_machine_probe_is_a_fallback(cleared_fact_caches, monkeypatch, native, expected, calls):
    # CPython's platform.machine() can query both the OS and CPU through WMI.
    from unittest.mock import Mock

    machine = Mock(return_value="AMD64")
    monkeypatch.setattr(facts, "_wow64_native_machine", lambda: native)
    monkeypatch.setattr(facts.platform, "machine", machine)
    assert facts.native_arch() == expected
    assert machine.call_count == calls

@pytest.mark.platforms("windows")
def test_windows_native_arch_matches_registry_identifier(cleared_fact_caches) -> None:
    winreg = importlib.import_module("winreg")
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, facts._CPU_KEY) as key:
        identifier = str(winreg.QueryValueEx(key, "Identifier")[0]).strip()

    expected = "arm64" if identifier.upper().startswith("ARMV8") else "amd64"
    assert facts.native_arch() == expected

@pytest.mark.platforms("macos")
def test_macos_live_cpu_facts(cleared_fact_caches) -> None:
    assert facts.cpu_model()
    assert facts.cpu_vendor()
    assert facts.native_arch() in {"arm64", "amd64"}
    assert facts.gpu_class() != "unknown"

@pytest.mark.platforms("linux")
def test_linux_live_cpu_facts_match_cpuinfo(cleared_fact_caches) -> None:
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")

    assert facts.cpu_vendor() == facts.parse_cpuinfo_vendor(cpuinfo)
    assert facts.cpu_model() in cpuinfo


def test_machine_name_normalizes_case_and_clears_cache(cleared_fact_caches, monkeypatch) -> None:
    monkeypatch.setattr(facts.platform, "machine", lambda: "  AArch64 ")
    assert facts.machine_name() == "aarch64"

    monkeypatch.setattr(facts.platform, "machine", lambda: "riscv64")
    assert facts.machine_name() == "aarch64"
    facts.clear_caches()
    assert facts.machine_name() == "riscv64"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4294967296\n", 4 * 1024**3),
        ("max\n", None),
        ("", None),
        ("-1\n", None),
        ("9223372036854771712\n", None),  # cgroup-v1 "unlimited" sentinel
    ],
)
def test_finite_cgroup_bytes(text: str, expected: int | None) -> None:
    assert facts._finite_cgroup_bytes(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("800000 100000\n", 8),
        ("150000 100000\n", 2),  # rounded up like GOMAXPROCS
        ("max 100000\n", None),
        ("0 100000\n", None),
        ("", None),
    ],
)
def test_cgroup_cpu_quota(text: str, expected: int | None) -> None:
    assert facts._cgroup_cpu_quota(text) == expected


@pytest.mark.platforms("linux")
def test_cgroup_limits_clamp_memory_and_cpus(cleared_fact_caches, monkeypatch) -> None:
    """Inside a container /proc/meminfo and sysconf report the host; the smallest limit on the
    process's cgroup and its ancestors is what the machine grants (#177902)."""
    gib = 1024**3
    files = {
        "/proc/meminfo": "MemTotal:       16202632 kB\n",
        "/proc/self/cgroup": "0::/a.slice/gateway.service\n",
        "/sys/fs/cgroup/a.slice/gateway.service/memory.max": "max\n",
        "/sys/fs/cgroup/a.slice/gateway.service/memory.current": f"{6 * gib}\n",
        "/sys/fs/cgroup/a.slice/gateway.service/memory.stat": f"anon 1\ninactive_file {3 * gib}\n",
        "/sys/fs/cgroup/a.slice/gateway.service/cpu.max": "300000 100000\n",
        "/sys/fs/cgroup/a.slice/memory.max": f"{8 * gib}\n",
        "/sys/fs/cgroup/a.slice/cpu.max": "800000 100000\n",
    }
    monkeypatch.setattr(facts, "_read_text", lambda path, limit=65536: files.get(path, ""))
    monkeypatch.setattr(facts.os, "sched_getaffinity", lambda _pid: set(range(12)))

    assert facts.cgroup_memory_limit_bytes() == 8 * gib
    assert facts.cgroup_memory_available_bytes() == 5 * gib
    assert facts.cgroup_cpu_limit() == 3
    assert facts.ram_total_bytes() == 8 * gib
    assert facts.cpu_count() == 3


@pytest.mark.platforms("linux")
def test_cgroup_limit_on_the_container_root_and_v1(cleared_fact_caches, monkeypatch) -> None:
    gib = 1024**3
    files = {
        "/proc/meminfo": "MemTotal:       16202632 kB\n",
        "/proc/self/cgroup": "0::/\n",
        "/sys/fs/cgroup/memory.max": f"{4 * gib}\n",
        "/sys/fs/cgroup/cpu.max": "800000 100000\n",
    }
    monkeypatch.setattr(facts, "_read_text", lambda path, limit=65536: files.get(path, ""))
    assert facts.cgroup_memory_limit_bytes() == 4 * gib
    assert facts.cgroup_cpu_limit() == 8
    assert facts.ram_total_bytes() == 4 * gib

    files.clear()
    files.update({
        "/proc/meminfo": "MemTotal:       16202632 kB\n",
        "/proc/self/cgroup": "12:memory:/docker/abc\n",  # v1: no "0::" line
        "/sys/fs/cgroup/memory/memory.limit_in_bytes": f"{2 * gib}\n",
        "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us": "150000\n",
        "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us": "100000\n",
    })
    facts.clear_caches()
    assert facts.cgroup_memory_limit_bytes() == 2 * gib
    assert facts.cgroup_cpu_limit() == 2
