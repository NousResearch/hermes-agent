"""The NVIDIA driver's CUDA version and each GPU's compute capability, read from the driver.

A CUDA program carries device code for some GPU architectures and PTX for the rest. The driver
compiles PTX when the program loads, and refuses PTX from a toolkit newer than itself, so whether
a build runs on this machine depends on these two facts. Read through ctypes against the driver's
own library: no toolkit and no subprocess.
"""

from __future__ import annotations

import ctypes
import functools
from contextlib import suppress

# cuda.h: CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR.
_COMPUTE_MAJOR, _COMPUTE_MINOR = 75, 76
_MAX_DEVICES = 16


@functools.cache
def _library():
    for name in ("nvcuda.dll", "libcuda.so.1", "libcuda.so"):
        with suppress(OSError):
            return ctypes.CDLL(name)
    return None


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
    GPUs a CUDA program started from this process would use."""
    cuda = _library()
    with suppress(OSError, AttributeError):
        count = ctypes.c_int()
        if cuda is None or cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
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
