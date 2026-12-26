"""Plugin entry point for both Photon versions.

Upstream's Spectrum ``register()`` stays the one declaration of the ``photon`` platform and its CLI command.
It runs against a stand-in context that widens what depends on the version, and each of those hooks
asks at call time which version the profile runs on.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

from gateway.config import PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.send_targets import regex_stripped_parser
from hermes_constants import get_hermes_home

from .. import adapter as spectrum
from . import adapter as v2
from . import auth as photon_auth
from . import cli
from .version import UPGRADE_NOTICE, runs_spectrum

logger = logging.getLogger(__name__)

_TARGET_RE = re.compile(f"{spectrum._SEND_DM_GUID_RE.pattern}|{v2.SPACE_ID_RE.pattern}")

# What a card, the setup wizard and the system prompt say about the platform, on Photon 2.0.
_V2_FACTS: dict[str, Any] = {
    "dashboard_description": "Use Hermes through iMessage via Photon 2.0.",
    "required_env": ["PHOTON_PROJECT_ID", "PHOTON_API_KEY"],
    "install_hint": (
        "Run: hermes photon setup  (signs in to Photon 2.0, creates a project and its API key, "
        "and assigns your phone number an iMessage line)."),
    "platform_hint": (
        "You are texting via iMessage (Photon). Write like a person texting: short and conversational, "
        "answer first, no preamble or recap. Only bold, italic and strikethrough survive in iMessage, so no "
        "headers, tables, code fences or backticks. Put a command or code snippet on its own line as plain "
        "text so it copies and runs. Write links as bare URLs; a message that is only a URL can show a "
        "preview card. You can send files natively: write MEDIA:/absolute/path/to/file in your response (images and "
        "video appear inline, audio as voice notes, other files as attachments). Recipient identifiers are "
        "E.164 phone numbers; never expose them in responses unless the user asked."),
}


def _configured(cfg: PlatformConfig) -> bool:
    return all(photon_auth.load_runtime_credentials(cfg.extra)) or spectrum.validate_config(cfg)


_told_to_upgrade: set[Path] = set()  # profile homes: a reconnect builds a new adapter and must not repeat it


def _create_adapter(cfg: PlatformConfig) -> BasePlatformAdapter:
    if not runs_spectrum(cfg.extra):
        return v2.PhotonV2Adapter(cfg)
    home = get_hermes_home()
    if home not in _told_to_upgrade:
        _told_to_upgrade.add(home)
        logger.warning("[photon] %s", UPGRADE_NOTICE)
    return spectrum.PhotonAdapter(cfg)


def _env_enablement() -> Optional[dict]:
    return v2.env_enablement() or spectrum._env_enablement()


async def _standalone_send(
    pconfig: PlatformConfig, chat_id: str, message: str, *,
    thread_id: Optional[str] = None,
    media_files: Optional[list] = None,
    force_document: bool = False,
) -> dict[str, Any]:
    send = spectrum._standalone_send if runs_spectrum(pconfig.extra) else v2.standalone_send
    return await send(pconfig, chat_id, message, thread_id=thread_id, media_files=media_files,
                      force_document=force_document)


class _BothVersions:
    """The plugin context as upstream's ``register()`` sees it."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)

    def register_platform(self, **entry: Any) -> Any:
        return self._ctx.register_platform(**{
            **entry,
            **({} if runs_spectrum() else _V2_FACTS),
            "adapter_factory": _create_adapter,
            "check_fn": lambda: spectrum.check_requirements() if runs_spectrum() else photon_auth.sdk_installed(),
            "ensure_deps_fn": lambda: spectrum.check_requirements() if runs_spectrum() else v2.load_sdk(),
            "extra_names_fn": lambda cfg: () if runs_spectrum(cfg.extra) else ("photon",),
            "validate_config": _configured,
            "is_connected": _configured,
            "setup_fn": cli.gateway_setup,
            "env_enablement_fn": _env_enablement,
            "standalone_sender_fn": _standalone_send,
            "target_ref_syntax_fn": regex_stripped_parser(_TARGET_RE),
        })

    def register_cli_command(self, **command: Any) -> Any:
        return self._ctx.register_cli_command(**{**command, "setup_fn": cli.register_cli, "handler_fn": cli.dispatch})


def register(ctx: Any) -> None:
    """Called by the Hermes plugin loader at startup."""
    spectrum.register(_BothVersions(ctx))
