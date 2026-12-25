"""Discord's Apps → Select Text action lets mobile users copy part of a message."""

_INPUT_LIMIT = 4000


def register_select_text(discord, tree, authorize) -> None:
    """Use the connected adapter’s SDK so discord.py can resolve the Message annotation."""
    from plugins.platforms.discord.adapter import _t_discord, utf16_len

    @tree.context_menu(name="Select Text")
    async def select_text(interaction: discord.Interaction, message: discord.Message) -> None:
        if not await authorize(interaction, "Select Text"):
            return

        content = message.content
        if not content.strip():
            await interaction.response.send_message(
                _t_discord("platform.discord.select_text.empty", 2000), ephemeral=True,
            )
            return
        if utf16_len(content) > _INPUT_LIMIT:
            await interaction.response.send_message(
                _t_discord("platform.discord.select_text.too_long", 2000), ephemeral=True,
            )
            return

        class SelectTextModal(discord.ui.Modal):
            async def on_submit(self, interaction: discord.Interaction) -> None:
                # Discord always shows Submit. Ignore edits, including mentions and commands.
                await interaction.response.send_message(
                    _t_discord("platform.discord.select_text.closed", 2000), ephemeral=True,
                )

        modal = SelectTextModal(title=_t_discord("platform.discord.select_text.title", 45), timeout=300)
        modal.add_item(discord.ui.Label(
            text=_t_discord("platform.discord.select_text.hint", 45),
            component=discord.ui.TextInput(
                style=discord.TextStyle.paragraph, default=content, required=False, max_length=_INPUT_LIMIT,
            ),
        ))
        await interaction.response.send_modal(modal)
