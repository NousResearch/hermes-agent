"""Backend selection uses reviewed target pins and never installs on lookup."""

import pytest

import pm
from hermes_cli.local_runtime import binaries
from pm import paths
from pm.lock import Lockfile


@pytest.mark.parametrize("target,vendor,expected", [
    ("linux-arm64", "nvidia", "cuda"),
    ("win32-arm64", "nvidia", "cuda"),
    ("win32-arm64", "AMD Radeon", "cpu"),
    ("win32-x64", "AMD Radeon", "vulkan"),
    ("win32-x64", None, "cpu"),
    ("darwin-arm64", None, "metal"),
])
def test_auto_backend_uses_only_compatible_pins(target, vendor, expected):
    assert binaries.resolve_backend("auto", gpu_vendor=vendor, target=target) == expected
    with pytest.raises(binaries.BinaryResolutionError):
        binaries.resolve_backend("cuda", target="darwin-arm64")


@pytest.fixture
def nvidia_driver(monkeypatch):
    """Set what the NVIDIA driver reports, relative to the toolkit of the pinned CUDA build."""
    from hermes_platform.host import cuda_driver

    package = pm.get_package("llamacpp-cuda")
    major, minor = package.toolkit(Lockfile(paths.lockfile_path()).version("llamacpp-cuda"))

    def report(*, releases_behind: int, capabilities: list[tuple[int, int]]) -> None:
        monkeypatch.setattr(cuda_driver, "cuda_driver_version", lambda: (major, minor - releases_behind))
        monkeypatch.setattr(cuda_driver, "cuda_compute_capabilities", lambda: tuple(capabilities))

    return report


def test_auto_leaves_cuda_only_when_the_driver_cannot_load_the_pinned_build(nvidia_driver):
    """A GPU the CUDA build has no device code for (7.5: RTX 20, GTX 16) compiles it at load, which
    a driver older than the build's toolkit refuses. Every other NVIDIA machine keeps CUDA."""
    target = pm.current_target()
    nvidia_driver(releases_behind=0, capabilities=[(7, 5)])
    with_current_driver = binaries.resolve_backend("auto", gpu_vendor="nvidia", target=target)

    nvidia_driver(releases_behind=1, capabilities=[(7, 5)])
    assert binaries.resolve_backend("auto", gpu_vendor="nvidia", target=target) != "cuda"
    # An explicit backend is used as given.
    assert binaries._candidates("cuda", "nvidia", target) == ("cuda",)

    nvidia_driver(releases_behind=1, capabilities=[(12, 0)])
    assert binaries.resolve_backend("auto", gpu_vendor="nvidia", target=target) == with_current_driver


@pytest.mark.platforms("linux", "windows")
def test_an_installed_cuda_engine_serves_until_a_build_the_driver_loads_is_installed(
        nvidia_driver, monkeypatch, tmp_path):
    """Moving the pin must not take a working engine away: the older CUDA engine keeps serving, and
    the update installs a build that runs on this driver, which then serves."""
    from pm.install import InstalledPackage

    installed = {"llamacpp-cuda": InstalledPackage(tmp_path, "1", tmp_path / "llama-server")}
    monkeypatch.setattr(pm, "installed_package", lambda name, **_: installed.get(name))
    monkeypatch.setattr("hermes_cli.local_runtime.bootstrap._detect_gpu_vendor", lambda: "nvidia")
    nvidia_driver(releases_behind=1, capabilities=[(7, 5)])

    assert binaries.installed_engine("auto").backend == "cuda"

    update = binaries.resolve_backend("auto")
    installed[binaries.BACKEND_PACKAGES[update]] = InstalledPackage(tmp_path, "2", tmp_path / "llama-server")
    assert binaries.installed_engine("auto").backend == update != "cuda"


def test_linux_cuda_runtime_libraries_land_beside_the_server(tmp_path):
    """The engine's RUNPATH is $ORIGIN and its archive carries neither the CUDA
    runtime nor OpenMP, so the cudart tarball's top-level dir and the libgomp
    .deb's usr/lib/<triplet>/ library must both end up next to llama-server."""
    package = pm.get_package("llamacpp-cuda")
    staged = tmp_path / "tree"
    (staged / "llama-b1").mkdir(parents=True)
    (staged / "llama-b1" / "llama-server").write_bytes(b"engine")
    (staged / "cudart-llama-b1-bin-ubuntu-cuda-13.4-x64").mkdir()
    (staged / "cudart-llama-b1-bin-ubuntu-cuda-13.4-x64" / "libcudart.so.13").write_bytes(b"rt")
    gomp = staged / "usr" / "lib" / "x86_64-linux-gnu"
    gomp.mkdir(parents=True)
    (gomp / "libgomp.so.1.0.0").write_bytes(b"omp")
    (gomp / "libgomp.so.1").symlink_to("libgomp.so.1.0.0")

    package.stage(None, staged, "1", "linux-x64")

    assert package.binary(staged, "linux-x64").is_file()
    assert (staged / "libcudart.so.13").is_file()
    assert not list(staged.glob("cudart-*"))
    assert not (staged / "libgomp.so.1").is_symlink()
    assert (staged / "libgomp.so.1").read_bytes() == b"omp"
    assert not (staged / "usr").exists()


def test_missing_pin_is_refused_instead_of_constructing_download_url(tmp_path, monkeypatch):
    lock_path = tmp_path / "lock.json"
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock_path)
    lock = Lockfile(lock_path)
    lock.set_pin("llamacpp-cpu", "123", {})
    lock.save()
    assert binaries.pinned_tag("cpu") == "b123"
    with pytest.raises(binaries.BinaryResolutionError, match="not pinned"):
        binaries.resolve_backend("cpu", target=pm.current_target())


def test_nested_adoption_rolls_back_to_verified_source_on_facts_failure(tmp_path, monkeypatch):
    source = tmp_path / "legacy"
    nested = source / "llama-b123"
    binary = nested / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("engine", encoding="utf-8")
    manifest_path = source / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    root = tmp_path / "store"
    root.mkdir()

    class Package:
        name = "llamacpp-cpu"

        @staticmethod
        def store_entry(version, target):
            return "entry"

        @staticmethod
        def binary(directory, target):
            candidate = directory / "llama-server"
            return candidate if candidate.exists() else None

        @staticmethod
        def verify(directory, target):
            return None

        @staticmethod
        def env(entry, target):
            return {}

    class FailingFacts:
        def __init__(self, path):
            self.path = path

        def record(self, *args, **kwargs):
            raise RuntimeError("facts write failed")

    monkeypatch.setattr(binaries, "_legacy_artifacts", lambda *args: ["a" * 64])
    monkeypatch.setattr(pm, "Facts", FailingFacts)
    monkeypatch.setattr("pm.store.tree_digest", lambda entry: "digest")

    with pytest.raises(RuntimeError, match="facts write failed"):
        binaries._adopt(Package(), "123", "linux-x64", source, {"assets": {}}, root,
                        tmp_path / "facts.json")

    assert (source / "manifest.json").is_file()
    assert binary.is_file()
    assert not (root / "entry").exists()
