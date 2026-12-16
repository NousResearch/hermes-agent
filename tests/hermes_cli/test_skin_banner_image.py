"""banner_image renders through chafa and populates both hero sizes."""

from hermes_cli import skin_engine


def test_banner_image_populates_hero_and_small_hero(monkeypatch):
    calls = []

    def fake_render(path, size="60x11"):
        calls.append((path, size))
        return f"ANSI-{size}"

    monkeypatch.setattr(skin_engine, "_chafa_render", fake_render)

    skin = skin_engine._build_skin_config({"name": "custom", "banner_image": "/tmp/hero.png"})

    assert skin.banner_hero == "ANSI-60x11"
    assert skin.banner_hero_small == "ANSI-35x7"
    assert skin.banner_image == "/tmp/hero.png"
    assert calls == [("/tmp/hero.png", "60x11"), ("/tmp/hero.png", "35x7")]


def test_explicit_banner_hero_wins_over_banner_image(monkeypatch):
    monkeypatch.setattr(skin_engine, "_chafa_render", lambda path, size="60x11": "GENERATED")

    skin = skin_engine._build_skin_config(
        {"name": "custom", "banner_image": "/tmp/hero.png", "banner_hero": "AUTHORED"}
    )

    assert skin.banner_hero == "AUTHORED"
    assert skin.banner_hero_small == "GENERATED"
