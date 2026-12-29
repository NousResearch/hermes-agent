"""The NVIDIA driver's CUDA version, each GPU's compute capability and the first GPU's allocator
pool, read from the driver.

A CUDA program carries device code for some GPU architectures and PTX for the rest. The driver
compiles PTX when the program loads, and refuses PTX from a toolkit newer than itself, so whether
a build runs on this machine depends on the first two facts. Read through ctypes against the
driver's own library: no toolkit and no subprocess. Long-lived processes run this file as a
child instead (``hermes_cli.local_runtime.cuda_probe``).
"""

from __future__ import annotations

import ctypes
import functools
from contextlib import suppress

# cuda.h: CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR.
_COMPUTE_MAJOR, _COMPUTE_MINOR = 75, 76
# cuda.h: CU_DEVICE_ATTRIBUTE_INTEGRATED.
_INTEGRATED = 18
# cuda.h: CUDA_ERROR_NO_DEVICE.
_NO_DEVICE = 100
_MAX_DEVICES = 16


@functools.cache
def _library():
    for name in ("nvcuda.dll", "libcuda.so.1", "libcuda.so"):
        with suppress(OSError):
            return ctypes.CDLL(name)
    return None


def _has_devices(cuda) -> bool:
    """Initialise the driver: False when it finds no GPU to use. Any other error can pass (a driver
    being updated, a GPU coming back from sleep), so it raises instead of reading as no GPU."""
    status = cuda.cuInit(0)
    if status not in (0, _NO_DEVICE):
        raise RuntimeError(f"cuInit failed with error {status}")
    return status == 0


@functools.cache
def cuda_driver_version() -> tuple[int, int] | None:
    """The newest CUDA version the installed NVIDIA driver supports as (major, minor), or None
    when no driver answers. The driver reports it without being initialised."""
    cuda = _library()
    encoded = ctypes.c_int()
    with suppress(OSError, AttributeError):
        if cuda is not None and cuda.cuDriverGetVersion(ctypes.byref(encoded)) == 0 and encoded.value > 0:
            return encoded.value // 1000, encoded.value % 1000 // 10
    return None


@functools.cache
def cuda_compute_capabilities() -> tuple[tuple[int, int], ...]:
    """Each CUDA device's compute capability as (major, minor), in the driver's order; empty when
    the driver cannot list them. The driver applies its own device visibility, so these are the
    GPUs a CUDA program started from this process would use. Raises RuntimeError when the driver
    fails to initialise."""
    cuda = _library()
    with suppress(OSError, AttributeError):
        count = ctypes.c_int()
        if cuda is None or not _has_devices(cuda) or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return ()
        found = []
        for index in range(min(count.value, _MAX_DEVICES)):
            device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            if (cuda.cuDeviceGet(ctypes.byref(device), index) != 0
                    or cuda.cuDeviceGetAttribute(ctypes.byref(major), _COMPUTE_MAJOR, device) != 0
                    or cuda.cuDeviceGetAttribute(ctypes.byref(minor), _COMPUTE_MINOR, device) != 0):
                return ()
            found.append((major.value, minor.value))
        return tuple(found)
    return ()


@functools.cache
def cuda_pool() -> tuple[int, bool | None] | None:
    """The first CUDA device's allocator pool in bytes and whether it is integrated with host
    memory (None when the driver does not say), or None when no driver answers. The total is
    what the allocator will hand out: on carve-out devices several times what nvidia-smi
    reports. INTEGRATED is the vendor's own unified-memory declaration. Raises RuntimeError when
    the driver fails to initialise."""
    cuda = _library()
    device, total, integrated = ctypes.c_int(), ctypes.c_size_t(), ctypes.c_int()
    with suppress(OSError, AttributeError):
        if cuda is None or not _has_devices(cuda) or cuda.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return None
        getter = getattr(cuda, "cuDeviceTotalMem_v2", None) or cuda.cuDeviceTotalMem
        if getter(ctypes.byref(total), device) != 0 or total.value <= 0:
            return None
        known = cuda.cuDeviceGetAttribute(ctypes.byref(integrated), _INTEGRATED, device) == 0
        return total.value, (bool(integrated.value) if known else None)
    return None


if __name__ == "__main__":
    # One JSON value out; see hermes_cli.local_runtime.cuda_probe.
    import json
    import sys

    print(json.dumps({"version": cuda_driver_version, "capabilities": cuda_compute_capabilities,
                      "pool": cuda_pool}[sys.argv[1]]()))
