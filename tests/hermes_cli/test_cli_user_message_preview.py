from unittest.mock import patch


def _make_cli(display=None):
    import cli

    with patch.object(cli, "CLI_CONFIG", {**cli.CLI_CONFIG, "display": display or {}}), \
         patch.object(cli, "get_tool_definitions", return_value=[]):
        return cli.HermesCLI()


class TestSubmittedUserMessagePreview:
    def test_default_preview_shows_first_two_lines_and_last_two_lines(self):
        cli = _make_cli()

        rendered = cli._format_submitted_user_message_preview(
            "line1\nline2\nline3\nline4\nline5\nline6"
        )

        assert "line1" in rendered
        assert "line2" in rendered
        assert "line5" in rendered
        assert "line6" in rendered
        assert "line3" not in rendered
        assert "line4" not in rendered
        assert "(+2 more lines)" in rendered

    def test_multiline_preview_colours_every_visible_line(self):
        cli = _make_cli()
        rendered = cli._format_submitted_user_message_preview(
            "line1\nline2\nline3\nline4\nline5\nline6"
        )
        assert "[bold #4EEBD4]line1[/]" in rendered
        assert "[bold #4EEBD4]line2[/]" in rendered
        assert "[bold #4EEBD4]line5[/]" in rendered
        assert "[bold #4EEBD4]line6[/]" in rendered

    def test_preview_can_hide_last_lines(self):
        cli = _make_cli({"user_message_preview": {"first_lines": 2, "last_lines": 0}})

        rendered = cli._format_submitted_user_message_preview(
            "line1\nline2\nline3\nline4\nline5\nline6"
        )

        assert "line1" in rendered
        assert "line2" in rendered
        assert "line5" not in rendered
        assert "line6" not in rendered
        assert "(+4 more lines)" in rendered
