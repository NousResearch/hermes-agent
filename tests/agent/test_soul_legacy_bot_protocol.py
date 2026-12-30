"""The plugin-era "## Messaging other agents" SOUL append is dead weight: the server injects
the live section in Bot Chat only, so every copy in SOUL.md must vanish — at load time for
sessions that start before the migration runs, and on disk once the migration runs."""

from bots import roster_probe as bot_mode_probe

LEGACY = "# Me\n\nBe terse.\n\n## Messaging other agents\n\nold plugin text\n- `bot-a`\n"


def test_load_soul_md_drops_legacy_protocol_section(tmp_path, monkeypatch):
    from agent import prompt_builder

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "SOUL.md").write_text(LEGACY + "\n## Symbols\n\nuse ◆\n", encoding="utf-8")

    soul = prompt_builder.load_soul_md(home_override=home)

    assert "Messaging other agents" not in soul and "old plugin text" not in soul
    assert "Be terse." in soul and "use ◆" in soul  # neighbouring sections survive
    # Bot Chat itself keeps the live section: SOUL no longer suppresses the probe.
    bot_mode_probe._reset_cache_for_tests()
    (home / "profiles" / "bot").mkdir(parents=True)
    (home / "profiles" / "bot" / "profile.yaml").write_text("ui_meta:\n  hermes-bots: {}\n", encoding="utf-8")
    assert "`@bot`" in bot_mode_probe.get_bot_mode_protocol_section(home)


def _voice_pinned():
    # An explicit voice mode keeps the later voice-mode pin (v58) out of ``config_added``: this test
    # judges only what the SOUL.md step records.
    return {"voice": {"voice_chat_mode": "chained"}}


def test_migration_41_strips_every_profile_soul_once(tmp_path, monkeypatch):
    from hermes_cli.config_migrations import run_migrations

    home = tmp_path / ".hermes"
    (home / "profiles" / "worker").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "SOUL.md").write_text(LEGACY, encoding="utf-8")
    (home / "profiles" / "worker" / "SOUL.md").write_text("# Worker\n\n## Messaging other agents\nx\n", encoding="utf-8")

    results = {"env_added": [], "config_added": [], "warnings": []}
    effects = []
    run_migrations(40, results, quiet=True, config=_voice_pinned(), effects=effects, config_only=False)
    for effect in effects:
        effect()

    assert (home / "SOUL.md").read_text(encoding="utf-8") == "# Me\n\nBe terse.\n"
    assert (home / "profiles" / "worker" / "SOUL.md").read_text(encoding="utf-8") == "# Worker\n"
    assert results["config_added"] and "default" in results["config_added"][0] and "worker" in results["config_added"][0]
    results = {"env_added": [], "config_added": [], "warnings": []}
    effects = []
    run_migrations(40, results, quiet=True, config=_voice_pinned(), effects=effects, config_only=False)
    for effect in effects:
        effect()
    assert results["config_added"] == []  # idempotent: nothing left to strip
