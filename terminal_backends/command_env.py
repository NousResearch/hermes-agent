"""Variables the profile's config keeps from the commands an agent runs on this host, beyond the
credential lists of ``local_env_policy``: ``terminal.env_passthrough`` may allow each of them again.

Applied to the environment a command starts from (terminal, background jobs, file search,
``execute_code``, ``no_agent`` cron scripts), not in the shared scrub: that also builds the environment
of Hermes' own workers, which need these values to sign in."""

import logging
from collections.abc import Mapping
from pathlib import Path

from agent.secret_scope import current_secret_scope
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective
from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
from terminal_backends.env_passthrough import is_env_passthrough
from terminal_backends.local_env_policy import _profile_alias_lookups

logger = logging.getLogger(__name__)

# What azure-identity signs in to Azure Foundry with. Withheld only from a profile that signs in this way:
# they are also the standard sign-in of Terraform and Azure SDK scripts. The client and tenant ids are no secrets.
_ENTRA_SIGN_IN_ENV = frozenset({"AZURE_CLIENT_SECRET", "AZURE_CLIENT_CERTIFICATE_PASSWORD",
                                "AZURE_CLIENT_CERTIFICATE_PATH", "AZURE_FEDERATED_TOKEN_FILE"})


def _signs_in_with_entra(config_path: Path | None = None) -> bool:
    """Whether the bound profile's config, or the one at *config_path*, sets ``model.auth_mode: entra_id``."""
    try:
        model = load_user_config_effective(config_path, want_deepcopy=False).get("model")
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- an unknown sign-in is withheld
        logger.warning("Cannot read model.auth_mode; commands run without the AZURE_* sign-in variables: %s", exc)
        return True
    return isinstance(model, dict) and str(model.get("auth_mode") or "").strip().lower() == "entra_id"


def _entra_names() -> frozenset[str]:
    if _signs_in_with_entra():
        return _ENTRA_SIGN_IN_ENV
    launch = get_routing_process_hermes_home()
    if hermes_home_key(get_hermes_home()) != hermes_home_key(launch) and _signs_in_with_entra(launch / "config.yaml"):
        # Served by another profile's process, whose sign-in is in the process environment. A value the
        # served profile sets itself is its own.
        return _ENTRA_SIGN_IN_ENV - {name.upper() for name in current_secret_scope() or {}}
    return frozenset()


def withheld_from_commands(env: Mapping[str, str]) -> frozenset[str]:
    """The names a command must not get, upper-folded: those of *env*, and the fixed ones whether *env*
    holds them or not, because a login profile may export them."""
    if not (entra := _entra_names()):
        return frozenset()
    aliases = _profile_alias_lookups()  # ``<NAME>_<PROFILE>`` is the same credential
    names = {*entra, *(name for name in env if any(of(name) in entra for of in aliases))}
    return frozenset(name.upper() for name in names if not is_env_passthrough(name))


def drop_withheld_from_commands(env: dict[str, str]) -> dict[str, str]:
    """Drop :func:`withheld_from_commands` from *env* in place; returns *env*."""
    withheld = withheld_from_commands(env)
    for name in [name for name in env if name.upper() in withheld]:
        del env[name]
    return env
