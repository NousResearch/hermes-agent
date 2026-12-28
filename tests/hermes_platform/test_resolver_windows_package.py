"""Package folder and app execution alias facts for a Microsoft Store (MSIX) install (#154335)."""

import pytest

from hermes_platform.resolver import windows_package
from hermes_platform.resolver.windows_package import (
    APPEXECLINK_TAG,
    alias_present,
    alias_replaces_command,
    app_execution_alias,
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
    (rf"\\?\C:\Program Files\WindowsApps\{_FULL}{_PYTHON}", _ENV),  # long-path prefix
    (rf"\\?\D:\WindowsApps\{_FULL}{_PYTHON}", _ENV),
    (rf"\\?\UNC\host\share\WindowsApps\{_FULL}{_PYTHON}", {"ProgramFiles": r"\\host\share"}),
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


def test_every_spelling_of_one_file_is_the_same_package_member(monkeypatch):
    # A junction to the package folder (Windows only resolves it; the seam stands in for that).
    junction = r"C:\Hermes"
    monkeypatch.setattr(windows_package, "_realpath", lambda path: path.replace(
        junction, rf"C:\Program Files\WindowsApps\{_FULL}") if path.startswith(junction) else path)
    spellings = [rf"C:\Program Files\WindowsApps\{_FULL}{_PYTHON}",
                 rf"\\?\c:\PROGRAM FILES\windowsapps\{_FULL}{_PYTHON.upper()}",
                 rf"C:/Program Files/WindowsApps/{_FULL}{_PYTHON.replace(chr(92), '/')}",
                 rf"{junction}{_PYTHON}"]

    found = {m and (m[1], m[2].casefold()) for m in (windows_package.package_member(s, _ENV) for s in spellings)}

    assert found == {(_FULL, _PYTHON.lstrip("\\").casefold())}


def test_the_family_name_is_the_first_and_last_field():
    assert package_family_name(_FULL) == "NousResearchInc.HermesAgent_sznbd6dv1j3v4"


def test_the_alias_is_the_per_package_path_only():
    """The shared ``WindowsApps\\<name>.exe`` belongs to whichever package claimed the name last."""
    assert app_execution_alias("hermes-canary", _FULL, _ENV) == (
        r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes-canary.exe")
    assert app_execution_alias("hermes", _FULL, {"LOCALAPPDATA": " "}) is None


def test_only_an_app_execution_link_is_an_alias(tmp_path, monkeypatch):
    marker = tmp_path / "hermes.exe"
    marker.write_bytes(b"not a registered alias")
    (tmp_path / "folder.exe").mkdir()
    for path in (marker, tmp_path / "folder.exe", tmp_path / "missing.exe", "bad\0.exe"):
        assert not alias_present(str(path))
    monkeypatch.setattr(windows_package, "_reparse_tag", lambda path: APPEXECLINK_TAG)
    assert alias_present(str(marker))


def test_only_the_removed_launcher_may_shadow_the_package(monkeypatch):
    shim = r"C:\Source\bin\hermes.exe"
    alias = app_execution_alias("hermes", _FULL, _ENV)
    assert alias is not None
    apps = _ENV["LOCALAPPDATA"] + r"\Microsoft\WindowsApps"
    env = {"PATH": rf'"C:\SOURCE\bin";{apps};C:\Other', "PATHEXT": ".COM;.EXE;.CMD"}
    files = {r"c:\source\bin\hermes.exe", r"c:\other\hermes.cmd"}
    monkeypatch.setattr(windows_package.ntpath, "lexists", lambda path: path.lower() in files)
    monkeypatch.setattr(windows_package, "alias_present", lambda path: True)
    monkeypatch.setattr(windows_package, "_alias_payload", lambda path: None)
    assert not alias_replaces_command(shim, alias, env)
    monkeypatch.setattr(windows_package, "_alias_payload", lambda path: b"same package")
    assert alias_replaces_command(shim, alias, env)
    assert not alias_replaces_command(shim, alias, dict(env, PATHEXT=".CMD"))
    assert not alias_replaces_command(shim, alias, dict(env, PATH=rf"C:\Other;{apps}"))
    files.add(r"c:\source\bin\hermes.ps1")
    assert not alias_replaces_command(shim, alias, env)
