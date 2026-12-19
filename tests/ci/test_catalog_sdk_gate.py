"""New plugin-catalog sources must use the SDK, even under a version cap."""

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts.ci import catalog_validate_pinned_entries as gate


_REPO = "https://www.github.com/Example/Tools.git/"
_SDK = "from hermes_sdk import Plugin\nplugin = Plugin()\n"
_LEGACY = _SDK + "def register(ctx): pass\n"


def _add_tar_entry(catalog: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    catalog.addfile(info, io.BytesIO(data))


@pytest.fixture
def submit(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("PATH", os.pathsep.join((str(Path(sys.executable).parent), os.defpath)))
    monkeypatch.setenv("GH_TOKEN", "attestation-only")
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as catalog:
        _add_tar_entry(catalog, "original.yaml", f"repo: {_REPO}\nsubdir: one\nsha: {'a' * 40}\n".encode())

    run = subprocess.run
    calls = []

    def external(argv, **kwargs):
        cmd = argv[2:] if argv[:1] == ["timeout"] else argv
        if cmd[:2] == ["git", "archive"]:
            assert argv[:2] == ["timeout", "60"]
            assert "HEAD^1:plugin-catalog" in cmd
            return subprocess.CompletedProcess(argv, 0, archive.getvalue())
        if "hermes" in argv:
            assert "GH_TOKEN" not in kwargs["env"]
            calls.append(argv)
            # Stop at dependency installation. Never run the submitted code.
            return subprocess.CompletedProcess(argv, 1, b"")
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", external)

    def submit(
        name,
        subdir,
        source,
        *,
        repo="https://github.com/example/tools",
        cap="",
        manifest="plugin.yml",
        manifest_text='{"name":"demo"}',
        extra_files=None,
    ):
        def checkout(url, sha, dest):
            package = Path(dest) / subdir
            package.mkdir()
            (package / manifest).write_text(manifest_text, encoding="utf-8")
            if source is not None:
                (package / "__init__.py").write_text(source, encoding="utf-8")
            for rel, body in (extra_files or {}).items():
                target = package / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body, encoding="utf-8")

        monkeypatch.setattr(gate, "_checkout_pin", checkout)
        entry = tmp_path / name
        entry.write_text(
            f"repo: {repo}\nsha: {'b' * 40}\nsubdir: {subdir}\nrequires_hermes: '{cap}'\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("CHANGED_FILES", str(entry))
        calls.clear()
        if cap:
            # Shallow test checkouts have no release tags. Use a known host for the version comparison.
            with pytest.raises(gate.EntryRejected):
                gate.validate_entry(str(entry), str(tmp_path), core_version="1.0.0", base_packages=gate._base_packages)
        else:
            assert gate.main(["--require-sdk-for-added"]) == 1
        return calls.copy(), capfd.readouterr().out

    return submit


def test_renamed_repin_is_legacy_but_a_new_package_at_the_old_path_is_strict(submit):
    (renamed,), renamed_out = submit("renamed.yaml", "one", _LEGACY)
    (migrated,), migrated_out = submit("renamed.yaml", "one", _SDK)
    # An already-migrated SDK plugin must not get the "not on hermes_sdk yet" warning even if it has another issue.
    (migrated_with_issue,), migrated_issue_out = submit(
        "renamed.yaml", "one", _SDK + "import hermes_cli.plugins_loader\n"
    )
    (moved,), _ = submit("original.yaml", "One", "import hermes_sdk as sdk\nplugin, group = sdk.Plugin(), sdk.Plugin()\n")
    (repointed,), _ = submit("original.yaml", "one", _SDK, repo="https://github.com/example/other")
    assert "--require-sdk" not in renamed and "--require-sdk" not in migrated
    assert "--require-sdk" not in migrated_with_issue
    assert "::warning::Existing Python plugin is not on hermes_sdk yet" in renamed_out
    assert "::warning::Existing Python plugin is not on hermes_sdk yet" not in migrated_out
    assert "::warning::Existing Python plugin is not on hermes_sdk yet" not in migrated_issue_out
    assert "--require-sdk" in moved and "--require-sdk" in repointed


def test_capped_new_native_pin_cannot_hide_legacy_registration_or_private_imports(submit):
    calls, output = submit("new.yaml", "two", "import hermes_sdk\nplugin = object()\n", cap=">=9999")
    assert not calls and "hermes_sdk.Plugin()" in output
    calls, output = submit("new.yaml", "two", _LEGACY, cap=">=9999")
    assert not calls and "legacy register" in output
    calls, output = submit("new.yaml", "two", _LEGACY + "_ = register\n", cap=">=9999")
    assert not calls and "legacy register" in output
    calls, output = submit("new.yaml", "two", _SDK + "import hermes_cli.plugins_loader\n", cap=">=9999")
    assert not calls and "hermes_cli.plugins_loader" in output
    calls, output = submit("new.yaml", "two", _SDK + "import gateway.hooks\n", cap=">=9999")
    assert not calls and "gateway.hooks" in output
    calls, output = submit("new.yaml", "two", _SDK, cap=">=9999", extra_files={"HOOK.yaml": "name: old\n"})
    assert not calls and "HOOK.yaml" in output
    calls, output = submit(
        "new.yaml",
        "two",
        None,
        cap=">=9999",
        manifest_text="name: demo\nprovides_model_providers: [route]\n",
        extra_files={
            "route/plugin.yaml": "name: route\nkind: model-provider\n",
            "route/__init__.py": "import hermes_cli.plugins_loader\n",
        },
    )
    assert not calls and "route/" in output
    (cmd,), _ = submit("new.yaml", "two", _SDK, cap=">=9999")
    assert "--json" in cmd and "--require-sdk" not in cmd


def test_base_packages_reuses_yaml_isolates_parse_errors_and_reads_yml(monkeypatch, capsys):
    import ruamel.yaml

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as catalog:
        _add_tar_entry(catalog, "good.yaml", f"repo: https://github.com/One/Two\nsha: {'a' * 40}\n".encode())
        _add_tar_entry(catalog, "good2.yml", f"repo: https://github.com/Three/Four.git\nsubdir: p\nsha: {'b' * 40}\n".encode())
        _add_tar_entry(catalog, "broken.yaml", b"repo: [unclosed\n")
        _add_tar_entry(catalog, "bad_utf8.yaml", b"\xff\xfe\x00invalid")
        _add_tar_entry(catalog, "bad_fields.yaml", b"repo: http://insecure.example/r\nsha: notasha\n")
        _add_tar_entry(catalog, "README.md", b"# ignored\n")
        _add_tar_entry(catalog, "removed.yaml", b"removed: []\n")

    # Separate clean archive to verify single YAML instance reuse on happy path.
    clean_archive = io.BytesIO()
    with tarfile.open(fileobj=clean_archive, mode="w") as catalog:
        _add_tar_entry(catalog, "a.yaml", f"repo: https://github.com/A/A\nsha: {'a' * 40}\n".encode())
        _add_tar_entry(catalog, "b.yml", f"repo: https://github.com/B/B\nsha: {'b' * 40}\n".encode())
        _add_tar_entry(catalog, "c.yaml", f"repo: https://github.com/C/C\nsha: {'c' * 40}\n".encode())

    created = 0
    real_yaml = ruamel.yaml.YAML

    class CountingYAML(real_yaml):
        def __init__(self, *args, **kwargs):
            nonlocal created
            created += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(ruamel.yaml, "YAML", CountingYAML)
    payload = {"bytes": clean_archive.getvalue()}

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, payload["bytes"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    pkgs = gate._base_packages()
    assert created == 1
    assert pkgs == {
        ("https://github.com/a/a", ""),
        ("https://github.com/b/b", ""),
        ("https://github.com/c/c", ""),
    }

    payload["bytes"] = archive.getvalue()
    mixed = gate._base_packages()
    out = capsys.readouterr().out
    assert mixed == {
        ("https://github.com/one/two", ""),
        ("https://github.com/three/four", "p"),
    }
    assert "skipping unparseable base catalog entry: broken.yaml" in out
    assert "skipping unparseable base catalog entry: bad_utf8.yaml" in out
    assert "skipping invalid base catalog entry: bad_fields.yaml" in out


def test_portable_package_with_python_helpers_needs_no_native_sdk(submit):
    (cmd,), _ = submit("portable.yaml", "two", _LEGACY, manifest="plugin.json")
    assert "--require-sdk" not in cmd and "--json" not in cmd


def test_capped_new_pin_admission_precision_and_zero_indent_manifest(submit, monkeypatch):
    # Namedtuple helper parameter named `state` and dunder access on `ctx` pass cleanly.
    clean_src = (
        _SDK
        + "from collections import namedtuple\n"
        + "Row = namedtuple('Row', 'title')\n"
        + "def display(state): return state._asdict()\n"
        + "def describe(ctx): return ctx.__class__.__name__\n"
    )
    (cmd,), output = submit("clean.yaml", "two", clean_src, cap=">=9999")
    assert "--json" in cmd and "private context access" not in output

    # Alias of `stream` and renamed `@plugin.on` receiver are rejected.
    alias_src = _SDK + "from hermes_sdk import stream\ns = stream\nplugin.on(s.delta)\n"
    calls, output = submit("alias.yaml", "two", alias_src, cap=">=9999")
    assert not calls and "stream.delta" in output

    renamed_src = (
        _SDK
        + "from hermes_sdk import tool\n"
        + "@plugin.on(tool.before_call)\n"
        + "def guard(call, ev): return call._services\n"
    )
    calls, output = submit("renamed_ctx.yaml", "two", renamed_src, cap=">=9999")
    assert not calls and "call._services" in output

    # Zero-indent YAML block lists are rejected even when falling back to stdlib parsing.
    monkeypatch.setitem(sys.modules, "hermes_yaml", None)
    zero_manifest = (
        "name: demo\n"
        "provides_hooks:\n"
        "- on_stream_delta\n"
        "python_dependencies:\n"
        "- nous-hermes-plugin-sdk\n"
    )
    calls, output = submit("zero.yaml", "two", _SDK, cap=">=9999", manifest_text=zero_manifest)
    assert not calls and "on_stream_delta" in output and "nous-hermes-plugin-sdk" in output
