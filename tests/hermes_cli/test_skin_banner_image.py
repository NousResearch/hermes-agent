"""banner_image renders through chafa and populates both hero sizes."""

from types import SimpleNamespace

from hermes_cli import banner, skin_engine


def test_classic_cli_banner_rejects_chafa_ansi_hero():
    ansi_skin = SimpleNamespace(banner_hero="\x1b[31mblock\x1b[0m")
    rich_skin = SimpleNamespace(banner_hero="[red]hero[/]")

    assert banner._cli_banner_hero(ansi_skin) == banner.HERMES_CADUCEUS
    assert banner._cli_banner_hero(rich_skin) == "[red]hero[/]"


def test_chafa_render_caches_identical_image_version(tmp_path, monkeypatch):
    image = tmp_path / "hero.png"
    image.write_bytes(b"x")
    calls = []

    class Result:
        stdout = "ANSI\n"

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return Result()

    skin_engine._chafa_render_cached.cache_clear()
    monkeypatch.setattr(skin_engine.shutil, "which", lambda _name: "chafa")
    monkeypatch.setattr(skin_engine.subprocess, "run", fake_run)
    try:
        assert skin_engine._chafa_render(str(image)) == "ANSI"
        assert skin_engine._chafa_render(str(image)) == "ANSI"
        assert len(calls) == 1
        assert skin_engine._chafa_render(str(image), "35x7") == "ANSI"
        assert len(calls) == 2
    finally:
        skin_engine._chafa_render_cached.cache_clear()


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
