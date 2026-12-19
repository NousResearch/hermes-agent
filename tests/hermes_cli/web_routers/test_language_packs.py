"""``/api/i18n/*``: reading a dashboard catalog never installs; only the explicit pick does.

A browser's stored language preference calls ``GET /api/i18n/web/{lang}`` on every reload, so that
route must only read the installed pack (and answer 404 when it is absent), while
``POST /api/i18n/install`` is the one path that runs ``ensure_language_pack``.
"""

import asyncio
import json

import pytest
from fastapi import HTTPException

from hermes_cli import language_packs
from hermes_cli.web_routers import language_packs as router


@pytest.fixture
def no_install(monkeypatch):
    def _install(lang):
        raise AssertionError(f"a catalog read installed {lang!r}")

    monkeypatch.setattr(language_packs, "ensure_language_pack", _install)


def _pack(tmp_path, monkeypatch, catalog):
    root = tmp_path / "hermes-language-packs"
    (root / "web").mkdir(parents=True)
    (root / "web" / "de.json").write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(router, "_installed_pack_dir", lambda lang: root if lang == "de" else None)


def _status(coro):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(coro)
    return exc.value.status_code


def test_read_serves_installed_catalog_without_installing(tmp_path, monkeypatch, no_install):
    catalog = {"language": {"switchTo": "Sprache wechseln"}, "app": {"tabs": ["a", "b"]}}
    _pack(tmp_path, monkeypatch, catalog)

    assert asyncio.run(router.get_web_catalog("de")) == catalog


def test_read_of_missing_pack_is_404_and_never_installs(tmp_path, monkeypatch, no_install):
    _pack(tmp_path, monkeypatch, {})

    assert _status(router.get_web_catalog("fr")) == 404


@pytest.mark.parametrize("lang", ["en", "xx", "../de", "de/../../etc"])
def test_read_rejects_languages_outside_the_dashboard_set(lang, no_install):
    assert _status(router.get_web_catalog(lang)) == 404


def test_read_rejects_a_catalog_that_is_not_data_only(tmp_path, monkeypatch, no_install):
    _pack(tmp_path, monkeypatch, {"language": {"switchTo": 3}})

    assert _status(router.get_web_catalog("de")) == 422


def test_explicit_install_runs_ensure_language_pack(monkeypatch):
    seen = []
    monkeypatch.setattr(language_packs, "ensure_language_pack", seen.append)

    assert asyncio.run(router.install_language(router.LanguageInstall(lang="de"))) == {"lang": "de"}
    assert seen == ["de"]


def test_failed_install_is_reported_as_502(monkeypatch):
    def _fail(lang):
        raise language_packs.LanguagePackError("catalog unreachable")

    monkeypatch.setattr(language_packs, "ensure_language_pack", _fail)

    assert _status(router.install_language(router.LanguageInstall(lang="de"))) == 502


def _snapshot(tmp_path, monkeypatch, catalog):
    from agent import i18n

    locales = tmp_path / "bundled-locales"
    snap = locales / i18n.SNAPSHOT_DIRNAME
    (snap / "locales").mkdir(parents=True)
    (snap / "web").mkdir()
    (snap / "plugin.yaml").write_text("name: hermes-language-packs\nprovides_locales: [de]\n", encoding="utf-8")
    (snap / "locales" / "de.yaml").write_text("hello: Hallo\n", encoding="utf-8")
    (snap / "web" / "de.json").write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    i18n.reset_language_cache()


def test_read_serves_the_staged_snapshot_when_the_profile_has_no_pack(tmp_path, monkeypatch, no_install):
    catalog = {"language": {"switchTo": "Snapshot"}}
    _snapshot(tmp_path, monkeypatch, catalog)
    monkeypatch.setattr(router, "_installed_pack_dir", lambda lang: None)

    assert asyncio.run(router.get_web_catalog("de")) == catalog
    assert _status(router.get_web_catalog("fr")) == 404  # not in the snapshot


def test_enabled_profile_pack_wins_over_the_snapshot(tmp_path, monkeypatch, no_install):
    _snapshot(tmp_path, monkeypatch, {"language": {"switchTo": "Snapshot"}})
    _pack(tmp_path, monkeypatch, {"language": {"switchTo": "Profile"}})

    assert asyncio.run(router.get_web_catalog("de")) == {"language": {"switchTo": "Profile"}}
