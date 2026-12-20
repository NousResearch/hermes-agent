"""Tests for agent/pet/soul.py — per-pet soul resolution for companion side questions."""

from unittest.mock import patch

from agent.pet.soul import DEFAULT_PET_SOUL, load_pet_soul


def _install_pet(tmp_path, slug: str, soul_text=None):
    """Create a usable pet (spritesheet present) under a fake HERMES_HOME; optionally write soul.md."""
    directory = tmp_path / "pets" / slug
    directory.mkdir(parents=True)
    (directory / "spritesheet.webp").write_bytes(b"")  # InstalledPet.exists only checks is_file
    if soul_text is not None:
        (directory / "soul.md").write_text(soul_text, encoding="utf-8")
    return directory


def test_no_pets_returns_default(tmp_path):
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path):
        assert load_pet_soul() == DEFAULT_PET_SOUL


def test_pet_soul_file_is_used(tmp_path):
    _install_pet(tmp_path, "boba", "Ye are a pirate.")
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path):
        assert load_pet_soul() == "Ye are a pirate."


def test_pet_without_soul_file_returns_default(tmp_path):
    _install_pet(tmp_path, "boba")
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path):
        assert load_pet_soul() == DEFAULT_PET_SOUL


def test_blank_soul_file_returns_default(tmp_path):
    _install_pet(tmp_path, "boba", "   \n  ")
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path):
        assert load_pet_soul() == DEFAULT_PET_SOUL


def test_huge_soul_file_is_capped(tmp_path):
    _install_pet(tmp_path, "boba", "x" * 9000)
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path):
        assert len(load_pet_soul()) == 4000


def test_explicit_slug_wins_over_installed_fallback(tmp_path):
    _install_pet(tmp_path, "alpha", "Alpha soul.")
    _install_pet(tmp_path, "boba", "Boba soul.")
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path):
        assert load_pet_soul("boba") == "Boba soul."


def test_configured_slug_is_honored(tmp_path):
    _install_pet(tmp_path, "alpha", "Alpha soul.")
    _install_pet(tmp_path, "boba", "Boba soul.")
    with patch("agent.pet.store.get_hermes_home", return_value=tmp_path), \
         patch("hermes_cli.config.load_config_readonly",
               return_value={"display": {"pet": {"slug": "boba", "enabled": True}}}):
        assert load_pet_soul() == "Boba soul."


def test_default_soul_describes_the_pet_role():
    assert "desktop pet" in DEFAULT_PET_SOUL
    assert "Hermes" in DEFAULT_PET_SOUL