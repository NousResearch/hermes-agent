"""``pet.thumb`` reads and writes its cached PNG only inside ``pets/.thumbs``, whatever the slug spells."""

import pytest

from tui_gateway import server

PIL = pytest.importorskip("PIL.Image")


@pytest.fixture
def home(tmp_path, monkeypatch):
    from agent.pet import store
    from agent.pet.constants import FRAME_H, FRAME_W

    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    pet_dir = store.pets_dir() / "boba"
    pet_dir.mkdir(parents=True)
    PIL.new("RGBA", (FRAME_W, FRAME_H), (40, 60, 120, 255)).save(pet_dir / "spritesheet.webp")
    (pet_dir / "pet.json").write_text('{"id":"boba","spritesheetPath":"spritesheet.webp"}', encoding="utf-8")
    return home


def _thumb(slug):
    response = server.handle_request({"id": "pet", "method": "pet.thumb", "params": {"slug": slug}})
    assert "error" not in response, response
    return response["result"]


def test_pet_thumb_does_not_return_a_png_outside_the_cache(home):
    (home / "other.png").write_bytes(b"not a thumbnail")
    result = _thumb("../../other")
    assert result["ok"] is False and "dataUri" not in result


def test_pet_thumb_caches_only_inside_the_thumbs_directory(home):
    assert _thumb("../../boba")["ok"] is True
    assert [p.relative_to(home).as_posix() for p in home.rglob("*.png")] == ["pets/.thumbs/boba.png"]


def test_pet_thumb_serves_an_installed_pet(home):
    first = _thumb("boba")
    assert first["ok"] is True and first["dataUri"].startswith("data:image/png;base64,")
    assert _thumb("boba") == first
