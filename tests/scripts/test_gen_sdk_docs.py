"""The SDK catalog and the published reference must describe the same host."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.middleware import VALID_MIDDLEWARE
from hermes_cli.plugins import VALID_HOOKS

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts/gen_sdk_docs.py"
DOCS = Path("apps/docs/content/en/developer-guide/plugins/sdk")
MANIFEST = Path("hermes_cli/data/sdk_contracts.json")
OUTPUTS = [
    MANIFEST,
    *(DOCS / f"{kind}-reference.md" for kind in ("hooks", "middleware", "providers")),
]


def check(*args):
    return subprocess.run(
        [sys.executable, str(GENERATOR), "--check", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_committed_contracts_are_current():
    result = check()
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "kind, names, count",
    [("hooks", VALID_HOOKS, 52), ("middleware", VALID_MIDDLEWARE, 4)],
)
def test_every_host_selector_has_a_stable_reference(kind, names, count):
    catalog = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))[kind]
    page = (ROOT / DOCS / f"{kind}-reference.md").read_text(encoding="utf-8")
    assert len(names) == count
    assert set(catalog) == names
    for name, entry in catalog.items():
        identifier = f"plugins.{kind}.{name}"
        assert entry["id"] == identifier
        assert entry["selector"] == f"{kind}.{name}"
        assert entry["legacy"]["name"] == name
        assert entry["availability"]["placement"]
        assert page.count(f"`{identifier}`") == 1
        assert f"[#{name}]" in page


def test_provider_roles_are_distinct_from_supporting_types():
    data = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    page = (ROOT / DOCS / "providers-reference.md").read_text(encoding="utf-8")
    roles = data["providers"]
    assert roles["tts"]["members"] == ["name", "synthesize"]
    assert roles["model_provider"]["kind"] == "protocol"
    assert (
        roles["terminal_env"]["legacy"]["registration"]
        == "ctx.register_terminal_environment_provider(provider)"
    )
    assert data["provider_types"]["transcription_stream_session"][
        "abstract_members"
    ] == ["finalize", "push_audio"]
    assert roles.keys().isdisjoint(data["provider_types"])
    for role, item in roles.items():
        assert role == item["sdk_provider_role"]
        assert item["id"] == f"plugins.providers.{role}"
        assert f"`{item['id']}`" in page
        assert f"[#{role}]" in page


def test_provider_support_matches_new_plugin_policy():
    from hermes_cli.plugin_validate_sdk import _TRANSITIONAL_KINDS
    from hermes_sdk.providers import PROVIDER_ROLES

    data = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    roles = data["providers"]
    assert roles.keys() == PROVIDER_ROLES.keys()
    ga = {
        "tts": "tts.provider", "transcription": "stt.provider",
        "browser": "browser.cloud_provider", "delegation": "delegation.backend",
        "terminal_env": "terminal.backend", "memory": "memory.provider",
    }
    for role, entry in roles.items():
        if role in ga:
            assert entry["status"] == "ga"
            assert entry["factory_binding"] == f"bind_{role}"
            assert entry["availability"]["discovery"]
            assert entry["availability"]["activation"] == ga[role]
            assert entry["offline_test"]
        else:
            assert entry["status"] == "transitional"
            assert entry["factory_binding"] is None
    assert set(data["transitional_kinds"]) == _TRANSITIONAL_KINDS == (
        (roles.keys() - ga.keys()) | {"web", "platform", "model-provider"}
    )


def test_deprecated_hooks_stay_in_sync_across_sdk_linter_and_docs():
    from hermes_cli.plugin_validate_sdk import DEPRECATED_HOOKS as LINT_DEPRECATED
    from hermes_sdk.hooks import DEPRECATED_HOOKS as SDK_DEPRECATED

    data = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    assert set(data["deprecated_hooks"]) == SDK_DEPRECATED == LINT_DEPRECATED
    assert len(SDK_DEPRECATED) == 11


def test_sidebar_pages_and_reference_links_resolve():
    docs = ROOT / DOCS
    meta = json.loads((docs / "meta.json").read_text(encoding="utf-8"))
    assert (
        "sdk"
        in json.loads((docs.parent / "meta.json").read_text(encoding="utf-8"))["pages"]
    )
    assert {meta["pagesIndex"], *meta["pages"]} == {
        page.stem for page in docs.glob("*.md")
    }
    for page in docs.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if not link.startswith("."):
                continue
            target, _, fragment = link.partition("#")
            destination = docs / target
            assert destination.is_file(), (page, link)
            if fragment and destination.parent == docs:
                assert f"[#{fragment}]" in destination.read_text(encoding="utf-8"), (
                    page,
                    link,
                )


def test_check_names_every_stale_output_without_repairing_it(tmp_path):
    for path in OUTPUTS:
        copy = tmp_path / path
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, copy)
    (tmp_path / MANIFEST).write_text("{}", encoding="utf-8")
    (tmp_path / OUTPUTS[-1]).unlink()
    result = check("--output-root", str(tmp_path))
    assert result.returncode == 1
    assert MANIFEST.as_posix() in result.stderr
    assert OUTPUTS[-1].as_posix() in result.stderr
    assert OUTPUTS[1].as_posix() not in result.stderr
    assert (tmp_path / MANIFEST).read_text(encoding="utf-8") == "{}"
    assert not (tmp_path / OUTPUTS[-1]).exists()


@pytest.mark.parametrize(
    "source, constant",
    [("plugins.py", "VALID_HOOKS"), ("middleware.py", "VALID_MIDDLEWARE")],
)
def test_unmapped_core_name_fails_generation(tmp_path, source, constant):
    from scripts import gen_sdk_docs

    folder = tmp_path / "hermes_cli"
    folder.mkdir()
    for module in ("plugins.py", "middleware.py"):
        text = (ROOT / "hermes_cli" / module).read_text(encoding="utf-8")
        if module == source:
            marker = f"{constant}: set[str] = {{"
            text = text.replace(marker, marker + '\n    "new_callback",', 1)
        (folder / module).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="new_callback"):
        gen_sdk_docs.validate_selectors(tmp_path)


def test_public_files_and_python_examples():
    pages = list((ROOT / DOCS).glob("*.md"))
    assert len(pages) >= 6
    for path in [ROOT / MANIFEST, *pages]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(
            r"/(?:home|Users|tmp)\b|[.]hermes/plans|[A-Z]{3,}-[0-9]+", text
        ), path
        if path.suffix == ".md":
            blocks = re.findall(
                r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL
            )
            assert blocks and len(blocks) * 2 == text.count("```"), path
            for block in blocks:
                ast.parse(block, filename=str(path), feature_version=(3, 11))
