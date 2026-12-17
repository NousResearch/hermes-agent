"""``hermes_cli.language_packs.upgrade_saved_language``: a profile whose saved language core no longer
bundles gets that language's official pack at the in-tree pin, once, at CLI start.

Real config.yaml / .env files under temp homes and the real in-tree catalog; only the network install
(``_install_pinned``) is a stand-in, which records what it was asked to install. The live install at the
real pin is exercised end to end against a scratch home outside the unit suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import i18n, i18n_layers
from hermes_cli import language_packs as lp
from hermes_cli.language_packs import UpgradeOutcome
from hermes_cli.plugin_catalog import get_catalog_entry

_OFFICIAL = "hermes-language-packs"


def _home(root: Path, config: str) -> Path:
    home = root / "home"
    home.mkdir(parents=True)
    (home / ".env").touch()
    (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


@pytest.fixture
def use_home(tmp_path, monkeypatch):
    """Point HERMES_HOME at a fresh home with *config*; a new process per call (fresh attempt set)."""
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")  # the stand-in installer is the only network
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)

    def use(config: str, name: str = "a") -> Path:
        home = _home(tmp_path / name, config)
        monkeypatch.setenv("HERMES_HOME", str(home))
        return home

    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    yield use
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()


def _new_process(monkeypatch) -> None:
    monkeypatch.setattr(lp, "_upgrade_attempted", set())
    i18n.reset_language_cache()


@pytest.fixture
def installs(monkeypatch):
    """Records every pack install the upgrade asks for; ``installs.result`` is what the install returns."""
    class Recorder(list):
        result: dict = {"ok": True, "plugin_name": _OFFICIAL, "enabled": True}

    calls = Recorder()

    def fake(entry, *, unattended=False):
        calls.append({"name": entry.name, "tier": entry.tier, "sha": entry.sha, "unattended": unattended})
        return dict(calls.result)

    monkeypatch.setattr(lp, "_install_pinned", fake)
    _new_process(monkeypatch)
    return calls


def test_saved_official_language_installs_the_pinned_official_pack_unattended(use_home, installs, monkeypatch):
    use_home("display:\n  language: de\n")
    said: list[str] = []
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.INSTALLED
    pinned = get_catalog_entry(_OFFICIAL)
    assert pinned is not None and pinned.tier == "official"
    assert installs == [{"name": _OFFICIAL, "tier": "official", "sha": pinned.sha, "unattended": True}]
    assert any("Installing the official" in line for line in said)
    # One attempt per process and home: a second start hook in the same process does nothing.
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.SKIPPED
    assert len(installs) == 1


def test_legacy_brazilian_preference_keeps_official_portuguese(use_home, installs):
    use_home("display:\n  language: pt-BR\n")
    assert lp.upgrade_saved_language(say=lambda _: None) is UpgradeOutcome.INSTALLED
    assert [call["name"] for call in installs] == [_OFFICIAL]


def test_a_removed_pack_is_not_reinstalled_on_later_starts(use_home, installs, monkeypatch):
    use_home("display:\n  language: de\n")
    assert lp.upgrade_saved_language(say=lambda _m: None) is UpgradeOutcome.INSTALLED
    # The stand-in placed nothing on disk: as if the user ran `hermes plugins remove` after the upgrade.
    _new_process(monkeypatch)
    said: list[str] = []
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.REMOVED
    _new_process(monkeypatch)
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.REMOVED
    assert len(installs) == 1
    assert len(said) == 1 and "hermes config set display.language de" in said[0]


def test_community_only_language_is_never_installed_automatically(use_home, installs, monkeypatch):
    use_home("display:\n  language: ca\n")
    said: list[str] = []
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.COMMUNITY
    _new_process(monkeypatch)
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.COMMUNITY
    assert installs == []
    assert len(said) == 1 and "never installs community packs" in said[0]


def test_disabled_pack_is_left_off_and_nothing_is_fetched(use_home, installs):
    use_home(f"display:\n  language: fr\nplugins:\n  disabled: [{_OFFICIAL}]\n")
    said: list[str] = []
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.KEPT_DISABLED
    assert installs == []
    assert "plugins.disabled" in said[0]


def test_lazy_installs_off_fetches_nothing(use_home, installs, monkeypatch):
    use_home("display:\n  language: ja\nsecurity:\n  allow_lazy_installs: false\n")
    said: list[str] = []
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.LAZY_OFF
    _new_process(monkeypatch)
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.LAZY_OFF
    assert installs == []
    assert len(said) == 1 and "allow_lazy_installs" in said[0]


def test_an_offline_failure_backs_off_instead_of_retrying_every_start(use_home, installs, monkeypatch):
    use_home("display:\n  language: es\n")
    installs.result = {"ok": False, "error": "fatal: unable to access 'https://github.com/': Could not resolve host"}
    said: list[str] = []
    assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.FAILED
    assert "Could not resolve host" in said[-1]
    for _ in range(3):
        _new_process(monkeypatch)
        assert lp.upgrade_saved_language(say=said.append) is UpgradeOutcome.BACKED_OFF
    assert len(installs) == 1


def test_each_profile_home_is_upgraded_on_its_own(use_home, installs, monkeypatch):
    first = use_home("display:\n  language: de\n", name="first")
    assert lp.upgrade_saved_language(say=lambda _m: None) is UpgradeOutcome.INSTALLED
    second = use_home("display:\n  language: en\n", name="second")
    assert lp.upgrade_saved_language(say=lambda _m: None) is UpgradeOutcome.NOT_NEEDED
    third = use_home("display:\n  language: it\n", name="third")  # same process: its own attempt
    assert lp.upgrade_saved_language(say=lambda _m: None) is UpgradeOutcome.INSTALLED
    assert len(installs) == 2
    assert (first / "cache" / "language-pack-upgrade.json").is_file()
    assert not (second / "cache" / "language-pack-upgrade.json").exists()
    assert (third / "cache" / "language-pack-upgrade.json").is_file()


@pytest.mark.parametrize("config", ["", "display:\n  language: en\n", "display:\n  language: en-GB\n"])
def test_english_or_auto_never_reads_the_catalog(use_home, installs, monkeypatch, config):
    use_home(config)

    def no_catalog():
        raise AssertionError("the catalog was scanned for an English profile")

    monkeypatch.setattr(i18n, "offered_language_packs", no_catalog)
    assert lp.upgrade_saved_language(say=lambda _m: None) is UpgradeOutcome.NOT_NEEDED
    assert installs == []


def test_ignored_user_config_skips_the_upgrade(use_home, installs, monkeypatch):
    use_home("display:\n  language: de\n")
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert lp.upgrade_saved_language(say=lambda _m: None) is UpgradeOutcome.SKIPPED
    assert installs == []

@pytest.fixture
def staged_snapshot(tmp_path, monkeypatch):
    """A native build's offline copy of the official pack's data under the bundled locales dir."""
    import hermes_yaml as yaml

    locales = tmp_path / "bundled-locales"
    snap = locales / i18n.SNAPSHOT_DIRNAME
    (snap / "locales").mkdir(parents=True)
    (locales / "en.yaml").write_text("hello: Hello\n", encoding="utf-8")
    (snap / "plugin.yaml").write_text(yaml.safe_dump({"name": _OFFICIAL, "provides_locales": ["de", "pt"]}),
                                      encoding="utf-8")
    for lang in ("de", "pt"):
        (snap / "locales" / f"{lang}.yaml").write_text(f"hello: Hello-{lang}\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    i18n.reset_language_cache()
    return locales


@pytest.mark.parametrize("saved", ["de", "pt-BR"])
def test_saved_language_the_snapshot_renders_never_downloads(use_home, installs, staged_snapshot, saved):
    use_home(f"display:\n  language: {saved}\n")
    assert lp.upgrade_saved_language(say=lambda _: None) is UpgradeOutcome.NOT_NEEDED
    assert installs == []


def test_explicit_switch_to_a_snapshot_language_installs_nothing(use_home, installs, staged_snapshot):
    use_home("display:\n  language: en\n")
    lp.ensure_language_pack("de")
    assert installs == []
    with pytest.raises(lp.LanguagePackError):  # the stand-in install registers no layer
        lp.ensure_language_pack("ja")  # not in the snapshot: the pinned official pack is still installed
    assert [call["name"] for call in installs] == [_OFFICIAL]
