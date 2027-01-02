"""Which Photon version a profile runs on.

Each profile answers from its own credentials: Photon 2.0 once it has a 2.0 project and API key, else
Photon Spectrum when it has Spectrum credentials, else (a new user) Photon 2.0. Spectrum users are told
that 2.0 is recommended and are never moved to it.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from gateway.config import PlatformConfig
from hermes_constants import get_hermes_home

from .. import adapter as spectrum
from . import auth as photon_auth

UPGRADE_NOTICE = (
    "This install runs on Photon Spectrum. Photon 2.0 is out and recommended: run `hermes photon upgrade` to "
    "switch. Spectrum keeps working until you do.")


def runs_spectrum(extra: Optional[Mapping[str, Any]] = None) -> bool:
    """True on a profile set up with Photon Spectrum and not with Photon 2.0. ``extra`` is the platform's
    config block; it is read from the profile's config.yaml when omitted."""
    if extra is None:
        from gateway.config_env import saved_platform_settings
        extra = saved_platform_settings(get_hermes_home(), "photon").extra
    extra = dict(extra)
    if all(photon_auth.load_runtime_credentials(extra)):
        return False
    return spectrum.validate_config(PlatformConfig(extra=extra))
