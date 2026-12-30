"""New plugin-catalog sources must use the SDK, even under a version cap."""

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts.ci import catalog_validate_pinned_entries as gate

# The gate runs on Linux CI, with GNU grep and xargs.
pytestmark = pytest.mark.platforms("linux")

_REPO = "https://www.github.com/Example/Tools.git/"
_SDK = "from hermes_sdk import Plugin\nplugin = Plugin()\n"
_LEGACY = _SDK + "def register(ctx): pass\n"


@pytest.fixture
def submit(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("PATH", os.pathsep.join((str(Path(sys.executable).parent), os.defpath)))
    monkeypatch.setenv("GH_TOKEN", "attestation-only")
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as catalog:
        data = f"repo: {_REPO}\nsubdir: one\nsha: {'a' * 40}\n".encode()
        old = tarfile.TarInfo("original.yaml")
        old.size = len(data)
        catalog.addfile(old, io.BytesIO(data))

    run = subprocess.run
    calls = []

    def external(argv, **kwargs):
        if argv[:2] == ["git", "archive"]:
            assert "HEAD^1:plugin-catalog" in argv
            return subprocess.CompletedProcess(argv, 0, archive.getvalue())
        if "hermes" in argv:
            assert "GH_TOKEN" not in kwargs["env"]
            calls.append(argv)
            # Stop at dependency installation. Never run the submitted code.
            return subprocess.CompletedProcess(argv, 1, b"")
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", external)

    def submit(name, subdir, source, *, repo="https://github.com/example/tools", cap="", manifest="plugin.yml",
               mode="--require-sdk-for-added"):
        def checkout(url, sha, dest):
            package = Path(dest) / subdir
            package.mkdir()
            (package / manifest).write_text('{"name":"demo"}', encoding="utf-8")
            (package / "__init__.py").write_text(source, encoding="utf-8")

        monkeypatch.setattr(gate, "_checkout_pin", checkout)
        entry = tmp_path / name
        entry.write_text(f"repo: {repo}\nsha: {'b' * 40}\nsubdir: {subdir}\nrequires_hermes: '{cap}'\n", encoding="utf-8")
        monkeypatch.setenv("CHANGED_FILES", str(entry))
        calls.clear()
        if cap:
            # Shallow test checkouts have no release tags. Use a known host for the version comparison.
            with pytest.raises(gate.EntryRejected):
                gate.validate_entry(str(entry), str(tmp_path), core_version="1.0.0", base_packages=gate._base_packages)
        else:
            assert gate.main([mode]) == 1
        return calls.copy(), capfd.readouterr().out

    return submit


def test_renamed_repin_is_legacy_but_a_new_package_at_the_old_path_is_strict(submit):
    (renamed,), renamed_out = submit("renamed.yaml", "one", _LEGACY)
    (migrated,), migrated_out = submit("renamed.yaml", "one", _SDK)
    (moved,), _ = submit("original.yaml", "One", "import hermes_sdk as sdk\nplugin, group = sdk.Plugin(), sdk.Plugin()\n")
    (repointed,), _ = submit("original.yaml", "one", _SDK, repo="https://github.com/example/other")
    assert "--require-sdk" not in renamed and "--require-sdk" not in migrated
    assert "::warning::Existing Python plugin is not on hermes_sdk yet" in renamed_out
    assert "::warning::Existing Python plugin is not on hermes_sdk yet" not in migrated_out
    assert "--require-sdk" in moved and "--require-sdk" in repointed


def test_capped_new_native_pin_cannot_hide_legacy_registration_or_private_imports(submit):
    calls, output = submit("new.yaml", "two", "import hermes_sdk\nplugin = object()\n", cap=">=9999")
    assert not calls and "hermes_sdk.Plugin()" in output
    calls, output = submit("new.yaml", "two", _LEGACY, cap=">=9999")
    assert not calls and "legacy register" in output
    calls, output = submit("new.yaml", "two", _SDK + "import hermes_cli.plugins_loader\n", cap=">=9999")
    assert not calls and "hermes_cli.plugins_loader" in output
    (cmd,), _ = submit("new.yaml", "two", _SDK, cap=">=9999")
    assert "--json" in cmd and "--require-sdk" not in cmd


def test_portable_package_with_python_helpers_needs_no_native_sdk(submit):
    (cmd,), _ = submit("portable.yaml", "two", _LEGACY, manifest="plugin.json")
    assert "--require-sdk" not in cmd and "--json" not in cmd

def test_grace_period_warns_about_a_new_legacy_plugin_and_still_validates_it(submit, tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    (cmd,), output = submit("new.yaml", "two", _LEGACY, mode="--warn-sdk-for-added")
    assert "validate" in cmd and "--require-sdk" not in cmd
    (warning,) = [line for line in output.splitlines() if line.startswith("::warning title=Python SDK required soon::")]
    page = summary.read_text(encoding="utf-8")
    for text in (warning, page):
        assert "new.yaml" in text and "sdk-guide.md" in text and "requires_hermes" in text
    assert "legacy register" in output and "legacy register" in page

    summary.unlink()
    (cmd,), output = submit("new.yaml", "two", _SDK, mode="--warn-sdk-for-added")
    assert "--require-sdk" not in cmd and "::warning" not in output and not summary.exists()


def test_warn_and_require_modes_are_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as stopped:
        gate.main(["--warn-sdk-for-added", "--require-sdk-for-added"])
    assert stopped.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
