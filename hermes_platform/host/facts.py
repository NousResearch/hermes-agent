"""Cached OS, architecture, CPU, memory and GPU facts for the current machine.

Native architecture remains accurate when the Python process is emulated. Facts read the registry,
sysctl, IOKit, procfs or sysfs: never the environment, a subprocess or a GPU driver library.
"""

from __future__ import annotations

import functools
import os
import platform
import sys
import sysconfig
from pathlib import Path
from typing import NamedTuple

from hermes_platform.host import darwin_pci

_ARCH_NAMES = {
    "amd64": "amd64", "x86_64": "amd64", "x64": "amd64",
    "arm64": "arm64", "aarch64": "arm64",
    "x86": "x86", "i386": "x86", "i686": "x86",
}
IMAGE_FILE_MACHINE = {0x8664: "amd64", 0xAA64: "arm64", 0x014C: "x86"}
# The interpreter's own build: on Windows, platform.machine() names the native machine even
# inside an x64 process emulated on arm64.
_WINDOWS_BUILD_ARCH = {"win-amd64": "amd64", "win-arm64": "arm64", "win32": "x86"}


def normalize_arch(raw: str | None) -> str:
    """Return a canonical architecture name."""
    return _ARCH_NAMES.get((raw or "").strip().lower(), "unknown")


def has_interface_address(host: str) -> bool:
    """Does an interface currently own this numeric IP (not just its network or broadcast)?"""
    import ipaddress
    import socket
    import psutil

    wanted = ipaddress.ip_address(host)
    return any(ipaddress.ip_address(row.address.partition("%")[0]) == wanted
               for rows in psutil.net_if_addrs().values() for row in rows
               if row.family in (socket.AF_INET, socket.AF_INET6))


@functools.cache
def os_family() -> str:
    """Return the current platform identifier."""
    return sys.platform


@functools.cache
def machine_name() -> str:
    """Return the lowercased machine architecture reported by the OS (e.g. ``aarch64``, ``x86_64``, ``riscv64``)."""
    return platform.machine().strip().lower()


@functools.cache
def process_arch() -> str:
    """Return the architecture of this Python process."""
    if sys.platform == "win32":
        return _WINDOWS_BUILD_ARCH.get(sysconfig.get_platform(), "unknown")
    return normalize_arch(machine_name())


def windows_native_arch(*, wow64_native: int | None, machine: str | None = None) -> str:
    """Prefer the native machine, including when Windows is emulating another architecture."""
    if native := IMAGE_FILE_MACHINE.get(wow64_native or 0):
        return native
    # platform.machine() can query both the OS and CPU via WMI on every fresh PM launch.
    return normalize_arch(machine_name() if machine is None else machine)


def _wow64_native_machine() -> int | None:
    """Return the IsWow64Process2 native machine, or ``None`` when unavailable."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    probe = getattr(kernel32, "IsWow64Process2", None)
    if probe is None:
        return None
    # ctypes otherwise truncates the HANDLE pseudo-handle to c_int.
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    probe.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.USHORT), ctypes.POINTER(wintypes.USHORT)]
    probe.restype = wintypes.BOOL
    process_machine = wintypes.USHORT(0)
    native_machine = wintypes.USHORT(0)
    if not probe(kernel32.GetCurrentProcess(), ctypes.byref(process_machine), ctypes.byref(native_machine)):
        return None
    return native_machine.value or None


def _darwin_translated() -> bool:
    """Return whether this process runs under Rosetta."""
    return _sysctl_int(b"sysctl.proc_translated") == 1


@functools.cache
def native_arch() -> str:
    """Return the machine architecture even when this process is emulated."""
    if sys.platform == "win32":
        try:
            wow64 = _wow64_native_machine()
        except (OSError, AttributeError, TypeError, ValueError):
            wow64 = None
        return windows_native_arch(wow64_native=wow64)
    if sys.platform == "darwin" and process_arch() == "amd64" and _darwin_translated():
        return "arm64"
    return process_arch()


_CPU_KEY = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"


def parse_cpuinfo(text: str, *, device_tree_model: str = "") -> str:
    """Return the first available CPU or device-tree model."""
    for key in ("model name", "Hardware"):
        for line in text.splitlines():
            if line.lower().startswith(key.lower()) and ":" in line:
                return line.split(":", 1)[1].strip()
    return device_tree_model.replace("\0", "").replace("_", " ").strip()


def _read_text(path: str, limit: int = 65536) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            return handle.read(limit)
    except OSError:
        return ""


def _winreg_str(subkey: str, name: str) -> str:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey) as key:
            value = winreg.QueryValueEx(key, name)[0]
    except OSError:
        return ""
    return str(value).strip()


def _sysctl_int(name: bytes) -> int | None:
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    value = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    if libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        return None
    return value.value


def _sysctl_u64(name: bytes) -> int | None:
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    value = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(ctypes.c_uint64))
    if libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        return None
    return value.value


def _sysctl_str(name: bytes) -> str:
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    size = ctypes.c_size_t(0)
    if libc.sysctlbyname(name, None, ctypes.byref(size), None, 0) != 0:
        return ""
    buffer = ctypes.create_string_buffer(size.value)
    if libc.sysctlbyname(name, buffer, ctypes.byref(size), None, 0) != 0:
        return ""
    return buffer.value.decode(errors="replace").strip()


@functools.cache
def cpu_model() -> str:
    """Return the CPU model, or an empty string when unavailable."""
    if sys.platform == "win32":
        return _winreg_str(_CPU_KEY, "ProcessorNameString")
    if sys.platform == "darwin":
        return _sysctl_str(b"machdep.cpu.brand_string")
    return parse_cpuinfo(_read_text("/proc/cpuinfo"), device_tree_model=_read_text("/proc/device-tree/model", 512))


# ARM's MIDR implementer codes, as arm64 Linux prints them in ``CPU implementer``.
_ARM_IMPLEMENTERS = {
    0x41: "ARM", 0x42: "Broadcom", 0x43: "Cavium", 0x46: "Fujitsu", 0x48: "HiSilicon", 0x4E: "NVIDIA",
    0x50: "Ampere", 0x51: "Qualcomm", 0x61: "Apple", 0x69: "Intel", 0x6D: "Microsoft", 0xC0: "Ampere",
}


def parse_cpuinfo_vendor(text: str) -> str:
    """Return ``vendor_id`` (x86) or the named ``CPU implementer`` (arm64) from ``/proc/cpuinfo``."""
    pairs = (line.split(":", 1) for line in text.splitlines() if ":" in line)
    fields = {key.strip(): value.strip() for key, value in pairs}
    if fields.get("vendor_id"):
        return fields["vendor_id"]
    try:
        return _ARM_IMPLEMENTERS.get(int(fields.get("CPU implementer", ""), 16), "")
    except ValueError:
        return ""


@functools.cache
def cpu_vendor() -> str:
    """Return the CPU vendor, or an empty string when unavailable.

    Windows reports the SoC vendor (``NVIDIA`` on an N1X); arm64 Linux reports the core designer.
    """
    if sys.platform == "win32":
        return _winreg_str(_CPU_KEY, "VendorIdentifier")
    if sys.platform == "darwin":
        return "Apple" if native_arch() == "arm64" else _sysctl_str(b"machdep.cpu.vendor")
    return parse_cpuinfo_vendor(_read_text("/proc/cpuinfo"))


def parse_meminfo_total(text: str) -> int | None:
    """Return ``MemTotal`` from ``/proc/meminfo`` text, in bytes."""
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                return int(fields[1]) * 1024
    return None


def _windows_ram_total() -> int | None:
    import ctypes
    from ctypes import wintypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys) or None


def _finite_cgroup_bytes(text: str) -> int | None:
    """A cgroup memory limit file's value in bytes when it is a real cap; None for ``max``,
    empty or unreadable content and the near-2^63 cgroup-v1 "unlimited" sentinel."""
    raw = text.strip()
    if not raw.isdigit():
        return None
    limit = int(raw)
    return limit if 0 < limit < (1 << 62) else None


def _cgroup_v2_dirs(root: str = "/sys/fs/cgroup") -> list[str]:
    """This process's cgroup-v2 directory and every ancestor up to *root*: a systemd unit's
    limit sits on a parent slice, a container's limit on the cgroup namespace root."""
    relative = next((line[3:].lstrip("/") for line in _read_text("/proc/self/cgroup", 4096).splitlines()
                     if line.startswith("0::")), None)
    if relative is None:
        return []
    base = Path(root)
    directory = base / relative
    directories: list[str] = []
    while directory == base or directory.is_relative_to(base):
        directories.append(str(directory))
        if directory == base:
            break
        directory = directory.parent
    return directories


@functools.cache
def cgroup_memory_limit_bytes() -> int | None:
    """Smallest finite memory limit enclosing this process: cgroup-v2 ``memory.max`` on its
    cgroup and ancestors, else the v1 root limit. None when uncapped.

    ``/proc/meminfo`` and sysconf are not namespaced and report the host's RAM inside a
    container; this is the memory the kernel actually grants.
    """
    limits = [limit for directory in _cgroup_v2_dirs()
              if (limit := _finite_cgroup_bytes(_read_text(f"{directory}/memory.max", 64))) is not None]
    if limits:
        return min(limits)
    return _finite_cgroup_bytes(_read_text("/sys/fs/cgroup/memory/memory.limit_in_bytes", 64))


def _cgroup_stat_bytes(text: str, key: str) -> int:
    """One ``<key> <bytes>`` figure from a cgroup ``memory.stat``, 0 when absent."""
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name == key and value.strip().isdigit():
            return int(value)
    return 0


@functools.cache
def cgroup_memory_available_bytes() -> int | None:
    """Memory the enclosing cgroup can still grant, None when uncapped or unreadable.

    ``memory.current`` counts reclaimable page cache as used, so ``inactive_file`` is added
    back — the kubelet working-set convention.
    """
    limit = cgroup_memory_limit_bytes()
    if limit is None:
        return None
    directories = _cgroup_v2_dirs()
    if directories:
        current = _read_text(f"{directories[0]}/memory.current", 64).strip()
        if current.isdigit():
            inactive = _cgroup_stat_bytes(_read_text(f"{directories[0]}/memory.stat", 1 << 16), "inactive_file")
            return max(limit - int(current) + inactive, 0)
    usage = _read_text("/sys/fs/cgroup/memory/memory.usage_in_bytes", 64).strip()
    if usage.isdigit():
        inactive = _cgroup_stat_bytes(_read_text("/sys/fs/cgroup/memory/memory.stat", 1 << 16),
                                      "total_inactive_file")
        return max(limit - int(usage) + inactive, 0)
    return None


def _cgroup_cpu_quota(text: str) -> int | None:
    """CPUs a ``cpu.max``-style quota ("``<quota> <period>``", quota may be ``max``) grants,
    rounded up like GOMAXPROCS; None when unlimited or unreadable."""
    fields = text.split()
    if len(fields) != 2 or not fields[0].isdigit() or not fields[1].isdigit():
        return None
    quota, period = int(fields[0]), int(fields[1])
    if quota <= 0 or period <= 0:
        return None
    return -(-quota // period)


@functools.cache
def cgroup_cpu_limit() -> int | None:
    """CPUs the cgroup grants this process (v2 ``cpu.max`` on its cgroup and ancestors, else
    v1 ``cpu.cfs_quota_us``/``cpu.cfs_period_us``), or None when uncapped."""
    limits = [limit for directory in _cgroup_v2_dirs()
              if (limit := _cgroup_cpu_quota(_read_text(f"{directory}/cpu.max", 64))) is not None]
    if limits:
        return min(limits)
    for directory in ("/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup/cpu"):
        quota = _read_text(f"{directory}/cpu.cfs_quota_us", 32).strip()
        period = _read_text(f"{directory}/cpu.cfs_period_us", 32).strip()
        if quota.isdigit() and period.isdigit():
            return _cgroup_cpu_quota(f"{quota} {period}")
    return None


@functools.cache
def cpu_count() -> int:
    """CPUs this process can run on: its affinity, clamped to the cgroup CPU quota."""
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # Windows, macOS
        available = os.cpu_count() or 1
    limit = cgroup_cpu_limit()
    return max(1, min(available, limit) if limit is not None else available)


@functools.cache
def ram_total_bytes() -> int | None:
    """Return the memory available to this OS, or ``None`` when unavailable.

    Physical RAM, clamped to the enclosing cgroup's limit when this process runs in a
    container: procfs and sysconf report the host's RAM there.
    """
    try:
        if sys.platform == "win32":
            total = _windows_ram_total()
        elif sys.platform == "darwin":
            total = _sysctl_u64(b"hw.memsize") or None
        else:
            total = parse_meminfo_total(_read_text("/proc/meminfo", 4096))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    limit = cgroup_memory_limit_bytes()
    return min(total, limit) if total and limit is not None else total


# PCI vendor ids; a discrete vendor wins over an integrated one on hybrid machines.
_GPU_PCI_VENDORS = {"10de": "nvidia", "1002": "amd", "8086": "intel"}
_GPU_PRIORITY = ("nvidia", "amd", "intel")
_DISPLAY_CLASS_KEY = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_GPU_SCAN_LIMIT = 16


def classify_gpu_vendors(vendor_ids: list[str]) -> str:
    """Return the highest-priority GPU class for PCI vendor ids, or ``none``.

    ``unknown`` when devices were seen but none of their vendor ids could be read.
    """
    if vendor_ids and not any(v.strip() for v in vendor_ids):
        return "unknown"
    found = {_GPU_PCI_VENDORS.get(v.strip().lower().removeprefix("0x")) for v in vendor_ids}
    return next((name for name in _GPU_PRIORITY if name in found), "none")


def _linux_gpu_vendor_ids() -> list[str] | None:
    """PCI vendor ids of DRM cards; ``None`` when sysfs exposes no DRM tree at all."""
    root = "/sys/class/drm"
    try:
        entries = sorted(os.listdir(root))[:_GPU_SCAN_LIMIT * 4]
    except OSError:
        return None
    cards = [e for e in entries if e.startswith("card") and "-" not in e][:_GPU_SCAN_LIMIT]
    return [_read_text(f"{root}/{card}/device/vendor", 16).strip() for card in cards]


def _hex_after(text: str, tag: str) -> str:
    return text.split(tag, 1)[1][:4] if tag in text else ""


def parse_windows_display_adapters(rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """``(vendor id, device id, description)`` per adapter from ``(subkey, MatchingDeviceId, DriverDesc)`` rows.

    Virtual adapters (no ``VEN_`` id, such as the remote-display driver) are skipped; an
    adapter subkey without a readable id keeps empty ids so it counts as unreadable.
    """
    adapters = []
    for subkey, matching_id, description in rows:
        upper = matching_id.upper()
        if "VEN_" in upper:
            adapters.append((_hex_after(upper, "VEN_"), _hex_after(upper, "DEV_"), description))
        elif subkey.isdigit() and not matching_id:
            adapters.append(("", "", description))
    return adapters


@functools.cache
def _windows_display_adapters() -> tuple[tuple[str, str, str], ...] | None:
    import winreg

    rows = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_KEY) as root:
            for index in range(_GPU_SCAN_LIMIT):
                try:
                    subkey = winreg.EnumKey(root, index)
                except OSError:
                    break
                path = f"{_DISPLAY_CLASS_KEY}\\{subkey}"
                rows.append((subkey, _winreg_str(path, "MatchingDeviceId"), _winreg_str(path, "DriverDesc")))
    except OSError:
        return None
    return tuple(parse_windows_display_adapters(rows))


# The WSL GPU bridge mounts the Windows NVIDIA driver's CUDA library here only when that driver is installed.
_WSL_NVIDIA_CUDA = "/usr/lib/wsl/lib/libcuda.so.1"


@functools.cache
def gpu_class() -> str:
    """Return ``nvidia``/``amd``/``intel``/``apple_silicon``/``none``, or ``unknown``.

    Apple silicon by architecture; Intel Macs by IOKit PCI display controllers; Windows by the
    display-class registry; Linux by the NVIDIA driver's procfs, the WSL GPU bridge, then sysfs DRM cards.
    """
    try:
        if sys.platform == "darwin":
            if native_arch() == "arm64":
                return "apple_silicon"
            vendors = darwin_pci.display_vendor_ids()
        elif sys.platform == "win32":
            adapters = _windows_display_adapters()
            vendors = None if adapters is None else [vendor for vendor, _, _ in adapters]
        elif os.path.exists("/proc/driver/nvidia/version") or os.path.exists(_WSL_NVIDIA_CUDA):
            return "nvidia"
        else:
            vendors = _linux_gpu_vendor_ids()
    except (AttributeError, OSError, TypeError, ValueError):
        return "unknown"
    return "unknown" if vendors is None else classify_gpu_vendors(vendors)


_NVIDIA_PROC_GPUS = "/proc/driver/nvidia/gpus"
_NVIDIA_PCI_VENDOR = 0x10DE
_SYS_PCI_DEVICES = "/sys/bus/pci/devices"


def parse_nvidia_gpu_model(information: str) -> str:
    """Return the ``Model:`` value of a ``/proc/driver/nvidia/gpus/<bus>/information`` file."""
    for line in information.splitlines():
        if line.startswith("Model:"):
            return line.split(":", 1)[1].strip()
    return ""


class NvidiaGpu(NamedTuple):
    name: str
    pci_id: int | None  # NVML packing: device id above the 16-bit vendor id


def _pci_id(device_hex: str) -> int | None:
    try:
        return int(device_hex, 16) << 16 | _NVIDIA_PCI_VENDOR
    except ValueError:
        return None


def nvidia_gpus_from_adapters(adapters: list[tuple[str, str, str]]) -> tuple[NvidiaGpu, ...]:
    """The NVIDIA entries of parsed Windows display adapters."""
    return tuple(NvidiaGpu(description, _pci_id(device)) for vendor, device, description in adapters
                 if vendor.lower() == "10de")


def _linux_nvidia_gpus() -> tuple[NvidiaGpu, ...]:
    try:
        buses = sorted(os.listdir(_NVIDIA_PROC_GPUS))[:_GPU_SCAN_LIMIT]
    except OSError:
        return ()
    gpus = (NvidiaGpu(parse_nvidia_gpu_model(_read_text(f"{_NVIDIA_PROC_GPUS}/{bus}/information", 4096)),
                      _pci_id(_read_text(f"{_SYS_PCI_DEVICES}/{bus}/device", 16).strip().removeprefix("0x")))
            for bus in buses)
    return tuple(gpu for gpu in gpus if gpu.name)


@functools.cache
def nvidia_gpus() -> tuple[NvidiaGpu, ...]:
    """Name and PCI id of each NVIDIA GPU: the Windows display-class registry, or Linux driver procfs
    with sysfs PCI ids; empty elsewhere or without the driver."""
    if sys.platform == "win32":
        try:
            return nvidia_gpus_from_adapters(list(_windows_display_adapters() or ()))
        except (AttributeError, OSError, TypeError, ValueError):
            return ()
    return _linux_nvidia_gpus() if sys.platform.startswith("linux") else ()


def _windows_session_id() -> int | None:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    session_id = wintypes.DWORD()
    if not kernel32.ProcessIdToSessionId(kernel32.GetCurrentProcessId(), ctypes.byref(session_id)):
        return None
    return session_id.value


def windows_session_id() -> int | None:
    """This process's Windows session id; None off Windows or when it cannot be read. Session 0
    holds services and Win32-OpenSSH logins, never a user's desktop."""
    if sys.platform != "win32":
        return None
    try:
        return _windows_session_id()
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _windows_interactive_session() -> bool:
    import ctypes

    session_id = _windows_session_id()
    if not session_id:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    active_session = kernel32.WTSGetActiveConsoleSessionId()
    if active_session != 0xFFFFFFFF and active_session == session_id:
        return True
    return bool(kernel32.GetProcessWindowStation())


def interactive_session() -> bool:
    """Return whether this process can reach an interactive user session."""
    if sys.platform == "win32":
        try:
            return _windows_interactive_session()
        except (AttributeError, OSError, TypeError, ValueError):
            return False
    if sys.platform.startswith("linux"):
        session_id = _read_text("/proc/self/sessionid", 64).strip()
        return bool(session_id and session_id != "4294967295" and os.path.isdir(f"/run/user/{os.getuid()}"))  # windows-footgun: ok — Linux branch
    return True


def clear_caches() -> None:
    """Clear every cached host fact."""
    for fact in (os_family, machine_name, process_arch, native_arch, cpu_model, cpu_vendor, ram_total_bytes, gpu_class,
                 nvidia_gpus, _windows_display_adapters, cgroup_memory_limit_bytes, cgroup_memory_available_bytes,
                 cgroup_cpu_limit, cpu_count):
        fact.cache_clear()
