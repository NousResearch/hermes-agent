"""Discord format_message: tables converted to bullet groups."""

import types
import sys
from unittest import mock


def _make_discord_adapter():
    """Construct a DiscordAdapter with discord.py stubbed out."""
    # discord.py is stubbed so these tests run without the real package (as in CI/Docker).
    # The adapter and its submodules subclass several discord symbols and evaluate
    # ``discord.*`` annotations at import time, so the stub must (a) provide REAL classes for
    # everything that is subclassed (discord.ui.View/Modal/Button/Select, discord.AudioSource)
    # plus a decorator factory for @discord.ui.button/select, and (b) auto-vivify every other
    # symbol (discord.Interaction, discord.Color, discord.ButtonStyle.*, discord.SelectOption,
    # ...) via MagicMock so new references never reintroduce an AttributeError at import.
    fake_discord = mock.MagicMock(name="discord")
    fake_ui = types.ModuleType("discord.ui")
    for _cls in ("View", "Modal", "Button", "Select", "TextInput"):
        setattr(fake_ui, _cls, type(_cls, (), {}))

    def _ui_decorator(*args, **kwargs):
        def _decorator(func):
            return func
        return _decorator

    fake_ui.button = _ui_decorator
    fake_ui.select = _ui_decorator
    fake_discord.ui = fake_ui
    fake_discord.AudioSource = type("AudioSource", (), {})
    fake_discord.Intents = type("Intents", (), {"default": classmethod(lambda cls: cls())})
    fake_discord.Message = object
    fake_ext = types.ModuleType("discord.ext")
    fake_commands = types.ModuleType("discord.ext.commands")
    fake_ext.commands = fake_commands
    fake_discord.ext = fake_ext
    sys.modules.setdefault("discord", fake_discord)
    sys.modules.setdefault("discord.ui", fake_ui)
    sys.modules.setdefault("discord.ext", fake_ext)
    sys.modules.setdefault("discord.ext.commands", fake_commands)

    from plugins.platforms.discord.adapter import DiscordAdapter
    adapter = object.__new__(DiscordAdapter)
    return adapter


class TestDiscordFormatMessage:

    def test_table_converted_to_bullets(self):
        adapter = _make_discord_adapter()
        text = (
            "Results:\n\n"
            "| Name | Score |\n"
            "|------|-------|\n"
            "| Alice | 95   |\n"
            "| Bob   | 80   |\n"
            "\nDone."
        )
        out = adapter.format_message(text)
        assert "**Alice**" in out
        assert "• Score: 95" in out
        assert "**Bob**" in out
        assert "• Score: 80" in out
        assert out.startswith("Results:")
        assert out.rstrip().endswith("Done.")
        assert "|---" not in out


class TestDiscordToolPreviewFormatting:
    def test_truncated_url_keeps_full_click_target(self):
        from agent.display import ToolPreview

        adapter = _make_discord_adapter()
        url = "https://hermes-agent.nousresearch.com/docs/gateway/discord/tool-progress"
        visible = "https://hermes-agent.nousresearch..."

        out = adapter.format_tool_preview(ToolPreview(visible, truncated=True, url=url))

        assert out == f"[hermes-agent.nousresearch...](<{url}>)"

    def test_truncated_url_label_is_not_a_second_url_target(self):
        from agent.display import ToolPreview

        adapter = _make_discord_adapter()
        url = "https://centaur.run/secrets/advanced-permissioning"
        visible = "https://centaur.run/secrets/advanced-..."

        out = adapter.format_tool_preview(ToolPreview(visible, truncated=True, url=url))

        assert out == (
            "[centaur.run/secrets/advanced-...]"
            "(<https://centaur.run/secrets/advanced-permissioning>)"
        )

    def test_link_escapes_discord_markdown_delimiters(self):
        from agent.display import ToolPreview

        adapter = _make_discord_adapter()
        preview = ToolPreview(
            r"https://example.com/docs/[beta]...",
            truncated=True,
            url="https://example.com/docs/_(beta)",
        )

        assert adapter.format_tool_preview(preview) == (
            r"[example.com/docs/\[beta\]...]"
            r"(<https://example.com/docs/_%28beta%29>)"
        )

    def test_structured_tool_event_uses_clickable_truncated_url(self):
        from gateway.stream_events import ToolCallChunk
        from agent.display import truncate_middle

        adapter = _make_discord_adapter()
        url = "https://hermes-agent.nousresearch.com/docs/gateway/discord/tool-progress"
        # The tool-preview path now truncates via truncate_middle (head + "..." +
        # short tail with no prev on a first event), keeping the link target clickable.
        visible = truncate_middle(url, 40)

        out = adapter.format_tool_event(
            ToolCallChunk("web_extract", preview=url, args={"urls": [url]}),
            mode="all",
            preview_max_len=40,
        )

        assert out is not None
        assert f"[{visible.removeprefix('https://')}](<{url}>)" in out

    def test_untruncated_url_remains_plain(self):
        from agent.display import ToolPreview

        adapter = _make_discord_adapter()
        url = "https://example.com/page"

        out = adapter.format_tool_preview(ToolPreview(url))

        assert out == url

    def test_truncated_non_url_remains_plain(self):
        from agent.display import ToolPreview

        adapter = _make_discord_adapter()
        visible = "a long search query that was trunc..."

        out = adapter.format_tool_preview(ToolPreview(visible, truncated=True))

        assert out == visible
