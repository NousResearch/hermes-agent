"""Every supported local engine backend installs only reviewed PM artifacts."""

import pytest

import pm
from pm import paths
from pm.lock import Lockfile
from pm.store import ALL_TARGETS


@pytest.mark.parametrize(("version", "toolkit"), [("11671", "13.4"), ("12167", "13.4"), ("12170", "13.5")])
def test_cuda_archives_name_the_toolkit_upstream_built_that_tag_with(version, toolkit):
    """Upstream moved its CUDA builds from 13.4 to 13.5 at b12170. An engine installed before the
    package manager is adopted by its own tag's archive names, so an older tag keeps 13.4."""
    package = pm.get_package("llamacpp-cuda")
    for target in package.assets:
        assert all(f"-cuda-{toolkit}-" in name for name in package._asset_names(version, target))


@pytest.mark.parametrize(("version", "driver", "capabilities", "loads"), [
    ("12969", (13, 4), ((12, 0),), True),           # device code for the card: any CUDA 13 driver
    ("12969", (13, 4), ((7, 5),), False),           # compiled at load, from a 13.5 build
    ("12969", (13, 5), ((7, 5),), True),
    ("12969", (13, 4), ((12, 0), (7, 5)), False),   # one such card among several is enough
    ("12969", (13, 2), ((10, 3),), True),           # device code for 10.3 from b12367
    ("12366", (13, 2), ((10, 3),), False),
    ("12144", (13, 4), ((7, 5),), True),            # a 13.4 build on a 13.4 driver
    ("12144", (13, 3), ((7, 5),), False),
    ("12969", None, ((7, 5),), True),               # a driver that does not answer is no evidence
    ("12969", (13, 4), (), True),
    ("12969", (12, 9), ((8, 9),), False),           # a driver from before CUDA 13 runs no CUDA 13 build
    ("12969", (13, 0), ((6, 1),), False),           # older than any architecture the build has code for
])
def test_cuda_build_loads_unless_the_driver_must_compile_it_and_is_older_than_its_toolkit(
        version, driver, capabilities, loads):
    """A GPU the build has device code for runs on any CUDA 13 driver. Any other GPU compiles the
    build's PTX at load, which only a driver at least as new as the toolkit accepts."""
    package = pm.get_package("llamacpp-cuda")
    assert (package.driver_reason(version, driver, capabilities) is None) == loads


def test_the_reason_asks_for_a_driver_only_when_a_newer_one_would_run_the_build():
    package = pm.get_package("llamacpp-cuda")
    toolkit = package.toolkit("12969")
    assert "CUDA {}.{}".format(*toolkit) in package.driver_reason("12969", (toolkit[0], toolkit[1] - 1), ((7, 5),))
    assert f"CUDA {toolkit[0]}," in package.driver_reason("12969", (toolkit[0] - 1, 9), ((8, 9),))
    assert "driver" not in package.driver_reason("12969", (toolkit[0], 0), ((6, 1),))


def test_llamacpp_backends_have_pins_for_their_supported_targets():
    lock = Lockfile(paths.lockfile_path())
    backends = ("cpu", "cuda", "vulkan", "metal", "hip")
    # One engine build everywhere: the catalog and presets are calibrated against a single tag.
    assert len({lock.version(f"llamacpp-{backend}") for backend in backends}) == 1
    for backend in backends:
        name = f"llamacpp-{backend}"
        package = pm.get_package(name)
        version = lock.version(name)
        assert version
        for target in ALL_TARGETS:
            artifacts = lock.artifacts(name, target)
            if package.missing_reason(target):
                assert not artifacts
                continue
            assert artifacts
            assert [a["url"] for a in artifacts] == package.fetch_urls(version, target)
            assert all(len(bytes.fromhex(a["sha256"])) == 32 for a in artifacts)
            if backend == "cuda":
                assert any("cudart-" in a["url"] for a in artifacts)
            # Upstream's Linux builds link the system OpenMP runtime, which minimal hosts lack.
            if target in ("linux-x64", "linux-arm64"):
                assert any("/libgomp1_" in a["url"] and a["url"].endswith(".deb") for a in artifacts)


def test_intel_macos_gets_no_engine_after_upstream_retired_its_archive():
    """llama.cpp stopped publishing the Intel macOS archive at b13465; a fresh install on an Intel
    Mac reports no build rather than pinning a target upstream never builds again."""
    lock = Lockfile(paths.lockfile_path())
    for name in ("llamacpp-cpu", "llamacpp-metal"):
        package = pm.get_package(name)
        assert package.missing_reason("darwin-x64")
        assert not lock.artifacts(name, "darwin-x64")
        assert lock.artifacts(name, "darwin-arm64")
