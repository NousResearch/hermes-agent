"""Discord's Channels-page card (Desktop + web dashboard): the PlatformEntry ``dashboard_*`` /
``docs_url`` fields register() spreads in. Kept apart from adapter.py, which is over its size cap."""

DASHBOARD_CARD = dict(
    dashboard_description="Hermes'i Discord DM'leri, kanalları ve konularına bağlayın.",
    docs_url="https://discord.com/developers/applications",
    dashboard_env_vars=("DISCORD_BOT_TOKEN", "DISCORD_ALLOWED_USERS"),
)
