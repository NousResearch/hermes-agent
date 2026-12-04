"""Package folder and app execution alias facts for a Microsoft Store (MSIX) install (#154335)."""

import pytest

from hermes_platform.resolver import windows_package
from hermes_platform.resolver.windows_package import (
    APPEXECLINK_TAG,
    alias_present,
    alias_starts_package,
    app_execution_alias_candidates,
    package_family_name,
    package_full_name,
)

pytestmark = pytest.mark.platforms("any")

_FULL = "NousResearchInc.HermesAgent_2026.7946.591.0_x64__sznbd6dv1j3v4"
_ENV = {"ProgramFiles": r"C:\Program Files", "LOCALAPPDATA": r"C:\Users\Sam\AppData\Local"}
_PYTHON = r"\app\resources\agent-payload\tools\python-3.14\python.exe"


@pytest.mark.parametrize("path, env", [
    (rf"C:\Program Files\WindowsApps\{_FULL}{_PYTHON}", _ENV),
    (rf"c:\PROGRAM FILES\windowsapps\{_FULL}{_PYTHON}", _ENV),  # case-insensitive, original name kept
    (rf"C:/Program Files/WindowsApps/{_FULL}{_PYTHON}", _ENV),
    # A 32-bit caller sees ProgramFiles as the x86 folder; ProgramW6432 still names the real one.
    (rf"C:\Program Files\WindowsApps\{_FULL}{_PYTHON}",
     {"ProgramFiles": r"C:\Program Files (x86)", "ProgramW6432": r"C:\Program Files"}),
    (rf"D:\WindowsApps\{_FULL}{_PYTHON}", _ENV),  # Settings moved new apps to another drive
])
def test_a_path_inside_an_installed_package_names_it(path, env):
    assert package_full_name(path, env).casefold() == _FULL.casefold()


@pytest.mark.parametrize("path", [
    r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe",
    r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\hermes.exe",  # the alias is not inside the package
    rf"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\{_FULL}\hermes.exe",
    r"C:\Program Files\WindowsApps",
    rf"C:\Program Files\WindowsApps\{_FULL}",  # the folder itself holds nothing to run
    rf"C:\Program Files\WindowsApps\Deleted{_PYTHON}",  # not a package full name
    rf"C:\Program Files\WindowsAppsX\{_FULL}{_PYTHON}",
    rf"D:\Games\WindowsApps\{_FULL}{_PYTHON}",
    "/usr/bin/python3",
])
def test_other_paths_are_not_inside_a_package(path):
    assert package_full_name(path, _ENV) is None


def test_the_family_name_is_the_first_and_last_field():
    assert package_family_name(_FULL) == "NousResearchInc.HermesAgent_sznbd6dv1j3v4"


def test_the_per_package_alias_comes_before_the_shared_one():
    assert app_execution_alias_candidates("hermes-canary", _FULL, _ENV) == [
        r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes-canary.exe",
        r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\hermes-canary.exe",
    ]
    assert app_execution_alias_candidates("hermes", _FULL, {"LOCALAPPDATA": " "}) == []


def test_only_an_app_execution_link_is_an_alias(tmp_path, monkeypatch):
    marker = tmp_path / "hermes.exe"
    marker.write_bytes(b"not a registered alias")
    (tmp_path / "folder.exe").mkdir()
    for path in (marker, tmp_path / "folder.exe", tmp_path / "missing.exe", "bad\0.exe"):
        assert not alias_present(str(path))
    monkeypatch.setattr(windows_package, "_reparse_tag", lambda path: APPEXECLINK_TAG)
    assert alias_present(str(marker))


_FAMILY = "NousResearchInc.HermesAgent_sznbd6dv1j3v4"
_SHARED = r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\hermes.exe"


def _link(*strings, version=3, tag=APPEXECLINK_TAG):
    body = version.to_bytes(4, "little") + "".join(f"{text}\0" for text in strings).encode("utf-16-le")
    return tag.to_bytes(4, "little") + len(body).to_bytes(2, "little") + b"\0\0" + body


@pytest.mark.parametrize("data, starts", [
    (_link(_FAMILY, f"{_FAMILY}!App", r"C:\Program Files\WindowsApps\x\hermes.exe", "0"), True),
    (_link(_FAMILY.upper(), "id", "target", "0"), True),
    (_link("Microsoft.Other_8wekyb3d8bbwe", "id", "target", "0"), False),
    (_link(_FAMILY, "id", "target", "0", version=2), False),
    (_link(_FAMILY, "id", tag=0xA000000C), False),
    (b"\x1b\x00\x00\x80", False),
    (None, False),  # off Windows, or a link that cannot be read
])
def test_the_shared_alias_counts_only_when_its_link_names_the_package(monkeypatch, data, starts):
    monkeypatch.setattr(windows_package, "_read_reparse_data", lambda path: data)
    assert alias_starts_package(_SHARED, _FAMILY) is starts


def test_the_per_package_folder_belongs_to_its_package(monkeypatch):
    monkeypatch.setattr(windows_package, "_read_reparse_data", lambda path: None)
    assert alias_starts_package(rf"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\{_FAMILY}\hermes.exe", _FAMILY)
