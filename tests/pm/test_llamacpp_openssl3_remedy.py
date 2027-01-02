"""A llama.cpp engine that cannot load the host's OpenSSL 3 gets a remedy that installs it.

Fedora 45 made OpenSSL 4 the default; upstream's Linux Vulkan llama.cpp build still links
libssl.so.3, so the --version probe exits 127 and a retry downloads the same bytes.
"""

import pytest

from pm.package import InstallError
from pm.packages import LlamaCppVulkan


_LOADER = (
    "llama-server --version exited 127: llama-server: error while loading shared libraries: "
    "libssl.so.3: cannot open shared object file: No such file or directory"
)


@pytest.mark.parametrize(
    ("manager", "expected"),
    [("dnf", "dnf install 'libssl.so.3()(64bit)'"), (None, "provides libssl.so.3")],
)
def test_missing_openssl3_remedy_names_the_install(tmp_path, monkeypatch, manager, expected):
    monkeypatch.setattr("pm.packages.current_target", lambda: "linux-x64")
    monkeypatch.setattr(
        "pm.packages.shutil.which", lambda name: f"/usr/bin/{name}" if name == manager else None
    )

    reason, remedy = LlamaCppVulkan().repair_staged_verification(tmp_path, "linux-x64", _LOADER)
    message = str(InstallError("llamacpp-vulkan", f"staged entry failed verification: {reason}", remedy))

    assert reason == _LOADER
    assert expected in message
    assert "hermes pm doctor" not in message


def test_other_loader_failures_keep_the_inherited_remedy(tmp_path, monkeypatch):
    monkeypatch.setattr("pm.packages.current_target", lambda: "linux-x64")
    other = _LOADER.replace("libssl.so.3", "libvulkan.so.1")

    assert LlamaCppVulkan().repair_staged_verification(tmp_path, "linux-x64", other) == (other, "")
