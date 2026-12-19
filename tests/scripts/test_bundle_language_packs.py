"""Native payloads ship exactly the reviewed language-pack revision, as data only, or fail."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.bundles.language_packs import (
    DESTINATION,
    LanguagePackError,
    stage_fetched_checkout,
    stage_language_packs,
)
from scripts.bundles.payload import INERT_SNAPSHOT_DIRS

GIT = ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test"]
LANGS = ("de", "zh-hant")
MANIFEST = 'name: hermes-language-packs\nversion: "0.1.1"\nprovides_locales:\n  - de\n  - zh-hant\n'


def _commit(repo: Path, files: dict[str, str], *, links: dict[str, str] | None = None) -> str:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8")
    for path, target in (links or {}).items():
        (repo / path).symlink_to(target)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-qm", "pack"], cwd=repo, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _pack_files() -> dict[str, str]:
    files = {"plugin.yaml": MANIFEST, "LICENSE": "MIT\n", "README.md": "readme\n",
             "tools/language-packs/scripts/sync.py": "print('pack tooling')\n",
             ".github/workflows/sync.yml": "on: push\n"}
    for lang in LANGS:
        for suffix in (".yaml", ".tui.yaml", ".desktop.yaml"):
            files[f"locales/{lang}{suffix}"] = f"greeting: hallo {lang}{suffix}\n"
        files[f"web/{lang}.json"] = '{"hello": "hallo"}\n'
    return files


def _payload(root: Path, sha: str, *, locales=LANGS) -> Path:
    code = root / "hermes-agent"
    (code / "locales").mkdir(parents=True)
    (code / "locales/en.yaml").write_text("greeting: hello\n", encoding="utf-8")
    listed = "".join(f"  - {lang}\n" for lang in locales)
    (code / "plugin-catalog").mkdir()
    (code / "plugin-catalog/hermes-language-packs.yaml").write_text(
        "name: hermes-language-packs\nrepo: https://github.com/NousResearch/hermes-language-packs\n"
        f"sha: {sha}\ntier: official\nversion: \"0.1.1\"\nlocale_surfaces: [core, tui, desktop]\n"
        f"provides_locales:\n{listed}", encoding="utf-8")
    return code


def test_snapshot_keeps_the_catalog_that_pins_the_pack():
    assert "plugin-catalog" not in INERT_SNAPSHOT_DIRS
    assert "locales" not in INERT_SNAPSHOT_DIRS


def test_stages_only_the_pinned_data_files_byte_for_byte(tmp_path):
    files = _pack_files()
    sha = _commit(tmp_path / "pack", files)
    code = _payload(tmp_path, sha)

    pin = stage_language_packs(code, remote=str(tmp_path / "pack"))

    staged = code / DESTINATION
    inventory = {p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()}
    expected = {p for p in files if p.startswith(("locales/", "web/"))} | {"plugin.yaml", "LICENSE"}
    assert pin.sha == sha and inventory == expected
    assert all((staged / p).read_text(encoding="utf-8") == files[p] for p in expected)
    assert (code / "locales/en.yaml").read_text(encoding="utf-8") == "greeting: hello\n"


def test_a_later_commit_on_the_pack_branch_is_not_shipped(tmp_path):
    pack = tmp_path / "pack"
    sha = _commit(pack, _pack_files())
    (pack / "locales/de.yaml").write_text("greeting: unreviewed\n", encoding="utf-8")
    subprocess.run([*GIT, "commit", "-qam", "unreviewed"], cwd=pack, check=True)
    code = _payload(tmp_path, sha)

    stage_language_packs(code, remote=str(pack))

    assert (code / DESTINATION / "locales/de.yaml").read_text(encoding="utf-8") == "greeting: hallo de.yaml\n"


@pytest.mark.parametrize("mutate", [
    lambda files: files.pop("web/de.json"),
    lambda files: files.update({"locales/de.py": "import os\n"}),
    lambda files: files.update({"plugin.yaml": MANIFEST + "hooks: [on_start]\n"}),
    lambda files: files.update({"plugin.yaml": MANIFEST.replace("  - zh-hant\n", "")}),
    lambda files: files.update({"web/de.json": "not json"}),
], ids=["incomplete", "foreign-file", "code-manifest", "manifest-locales", "invalid-json"])
def test_any_departure_from_the_reviewed_shape_fails_without_staging(tmp_path, mutate):
    files = _pack_files()
    mutate(files)
    sha = _commit(tmp_path / "pack", files)
    code = _payload(tmp_path, sha)

    with pytest.raises(LanguagePackError):
        stage_language_packs(code, remote=str(tmp_path / "pack"))
    assert sorted(p.name for p in (code / "locales").iterdir()) == ["en.yaml"]


@pytest.mark.platforms("posix")
def test_a_symlinked_catalog_entry_is_refused(tmp_path):
    files = _pack_files()
    files.pop("web/zh-hant.json")
    sha = _commit(tmp_path / "pack", files, links={"web/zh-hant.json": "de.json"})
    code = _payload(tmp_path, sha)
    with pytest.raises(LanguagePackError, match="plain data file"):
        stage_language_packs(code, remote=str(tmp_path / "pack"))


def test_an_unfetchable_pin_fails(tmp_path):
    _commit(tmp_path / "pack", _pack_files())
    code = _payload(tmp_path, "ab" * 20)
    with pytest.raises(LanguagePackError, match="fetch"):
        stage_language_packs(code, remote=str(tmp_path / "pack"))


def test_a_checkout_or_an_already_staged_payload_is_never_written(tmp_path):
    sha = _commit(tmp_path / "pack", _pack_files())
    code = _payload(tmp_path, sha)
    stage_language_packs(code, remote=str(tmp_path / "pack"))
    with pytest.raises(LanguagePackError, match="already carries"):
        stage_language_packs(code, remote=str(tmp_path / "pack"))

    checkout = _payload(tmp_path / "checkout", sha)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    with pytest.raises(LanguagePackError, match="git checkout"):
        stage_language_packs(checkout, remote=str(tmp_path / "pack"))
    assert not (checkout / DESTINATION).exists()


def _checkout(root: Path, files: dict[str, str]) -> Path:
    """What ``builtins.fetchGit`` hands the Nix build: the commit's files, no ``.git``."""
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    return root


def _staged(code: Path) -> dict[str, bytes]:
    staged = code / DESTINATION
    return {p.relative_to(staged).as_posix(): p.read_bytes() for p in staged.rglob("*") if p.is_file()}


def test_a_fetched_checkout_of_the_pin_stages_what_the_native_fetch_stages(tmp_path):
    files = _pack_files()
    sha = _commit(tmp_path / "pack", files)
    native = _payload(tmp_path / "native", sha)
    stage_language_packs(native, remote=str(tmp_path / "pack"))
    nix = _payload(tmp_path / "nix", sha)

    pin = stage_fetched_checkout(nix, _checkout(tmp_path / "checkout", files), revision=sha)

    assert pin.sha == sha and _staged(nix) == _staged(native)


def test_a_checkout_of_another_revision_is_never_staged_as_the_pin(tmp_path):
    code = _payload(tmp_path, "ab" * 20)
    with pytest.raises(LanguagePackError, match="not the pinned"):
        stage_fetched_checkout(code, _checkout(tmp_path / "checkout", _pack_files()), revision="cd" * 20)
    assert sorted(p.name for p in (code / "locales").iterdir()) == ["en.yaml"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("tamper", [
    lambda root: (root / "locales/de.yaml").chmod(0o755),
    lambda root: ((root / "web/zh-hant.json").unlink(), (root / "web/zh-hant.json").symlink_to("de.json")),
    lambda root: (root / "locales/de.py").write_text("import os\n", encoding="utf-8"),
    lambda root: (root / "plugin.yaml").write_text(MANIFEST.replace("0.1.1", "0.1.0"), encoding="utf-8"),
], ids=["executable", "symlink", "foreign-file", "other-version"])
def test_a_checkout_is_held_to_the_native_data_checks(tmp_path, tamper):
    sha = "ab" * 20
    code = _payload(tmp_path, sha)
    checkout = _checkout(tmp_path / "checkout", _pack_files())
    tamper(checkout)
    with pytest.raises(LanguagePackError):
        stage_fetched_checkout(code, checkout, revision=sha)
    assert not (code / DESTINATION).exists()
