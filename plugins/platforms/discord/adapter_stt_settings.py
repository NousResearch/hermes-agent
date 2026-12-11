"""Discord voice mode selection and runtime enablement gates."""
import logging

logger = logging.getLogger(__name__)

def _read_discord_stt_settings() -> tuple[str, dict]:
    """Return the selected Discord voice STT mode and merged config."""
    try:
        from hermes_cli.config import load_config

        config = load_config() or {}
    except Exception:  # health: allow BLE001 -- user config loader may fail across managed and plugin-backed layers
        logger.warning("Discord STT mode configuration unavailable", exc_info=True)
        config = {}
    discord_config = config.get("discord")
    discord_config = discord_config if isinstance(discord_config, dict) else {}
    voice_stt = discord_config.get("voice_stt")
    voice_stt = voice_stt if isinstance(voice_stt, dict) else {}
    from plugins.platforms.discord.live_transcription import (
        normalize_discord_stt_mode,
    )

    mode = normalize_discord_stt_mode(voice_stt.get("mode", "configured"))
    return mode, config

def _stt_enabled_in_config(config: dict) -> bool:
    stt_config = config.get("stt")
    stt_config = stt_config if isinstance(stt_config, dict) else {}
    value = stt_config.get("enabled", True)
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "on"}
    return bool(value)

def _read_runtime_stt_enabled() -> bool:
    try:
        from hermes_cli.config import load_config

        config = load_config() or {}
    except Exception:  # health: allow BLE001 -- unavailable config disables optional runtime STT
        logger.warning("Discord runtime STT configuration unavailable", exc_info=True)
        return False
    return _stt_enabled_in_config(config)
