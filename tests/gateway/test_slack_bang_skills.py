"""``!skill-name`` rewrite in Slack threads."""


class TestBangSkillCommands:
    """``!skill-name`` works in threads (where Slack blocks native slashes) like ``!queue``."""

    def test_bang_rewrites_installed_skill_command(self, monkeypatch):
        import agent.skill_commands as sc
        from plugins.platforms.slack.adapter import _rewrite_known_bang_command

        monkeypatch.setattr(
            sc, "resolve_skill_command_key",
            lambda name, **_kw: "/my-report" if name == "my-report" else None)
        assert _rewrite_known_bang_command("!my-report today") == "/my-report today"

    def test_bang_unknown_name_is_left_alone(self, monkeypatch):
        import agent.skill_commands as sc
        from plugins.platforms.slack.adapter import _rewrite_known_bang_command

        monkeypatch.setattr(sc, "resolve_skill_command_key", lambda name, **_kw: None)
        assert _rewrite_known_bang_command("!definitely-not-a-skill hi") == "!definitely-not-a-skill hi"
