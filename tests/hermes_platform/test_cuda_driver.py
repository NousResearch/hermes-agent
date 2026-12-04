"""The NVIDIA driver's CUDA version and device capabilities: decoded from a stand-in driver, and read live."""

from __future__ import annotations

import pytest

from hermes_platform.host import cuda_driver

# cuda.h: CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR.
_MAJOR, _MINOR = 75, 76


class _Driver:
    """Answers the driver calls the way the real library does: status 0, value through the pointer."""

    def __init__(self, version: int, devices: list[tuple[int, int]]) -> None:
        self.version, self.devices = version, devices

    def cuDriverGetVersion(self, out) -> int:
        out._obj.value = self.version
        return 0

    def cuInit(self, flags: int) -> int:
        return 0

    def cuDeviceGetCount(self, out) -> int:
        out._obj.value = len(self.devices)
        return 0

    def cuDeviceGet(self, out, index: int) -> int:
        out._obj.value = index
        return 0

    def cuDeviceGetAttribute(self, out, attribute: int, device) -> int:
        major, minor = self.devices[device.value]
        out._obj.value = {_MAJOR: major, _MINOR: minor}[attribute]
        return 0


@pytest.fixture(autouse=True)
def _uncached():
    facts = (cuda_driver._library, cuda_driver.cuda_driver_version, cuda_driver.cuda_compute_capabilities)
    for fact in facts:
        fact.cache_clear()
    yield
    for fact in facts:
        fact.cache_clear()


@pytest.mark.parametrize(("packed", "version"), [(13050, (13, 5)), (13040, (13, 4)), (12080, (12, 8))])
def test_the_driver_version_is_unpacked_to_major_and_minor(monkeypatch, packed, version) -> None:
    monkeypatch.setattr(cuda_driver, "_library", lambda: _Driver(packed, []))
    assert cuda_driver.cuda_driver_version() == version


def test_every_device_reports_its_compute_capability_in_driver_order(monkeypatch) -> None:
    monkeypatch.setattr(cuda_driver, "_library", lambda: _Driver(13040, [(12, 0), (7, 5)]))
    assert cuda_driver.cuda_compute_capabilities() == ((12, 0), (7, 5))


def test_a_machine_without_the_driver_reports_no_version_and_no_devices(monkeypatch) -> None:
    monkeypatch.setattr(cuda_driver, "_library", lambda: None)
    assert cuda_driver.cuda_driver_version() is None
    assert cuda_driver.cuda_compute_capabilities() == ()


def test_this_machines_driver_answers_in_the_documented_shape() -> None:
    version = cuda_driver.cuda_driver_version()
    capabilities = cuda_driver.cuda_compute_capabilities()
    if version is None:
        assert capabilities == ()
        return
    assert version[0] >= 1 and version[1] >= 0
    assert all(major >= 1 and minor >= 0 for major, minor in capabilities)
