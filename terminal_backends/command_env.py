"""Variables the profile's config keeps from the commands an agent runs on this host, beyond the
credential lists of ``local_env_policy``: ``terminal.env_passthrough`` may allow each of them again.

Applied to the environment a command starts from (terminal, background jobs, file search,
``execute_code``, ``no_agent`` cron scripts), not in the shared scrub: that also builds the environment
of Hermes' own workers, which need these values to sign in."""

import logging
from pathlib import Path

from agent.secret_scope import current_secret_scope
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective
from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
from terminal_backends.env_passthrough import is_env_passthrough
from terminal_backends.local_env_policy import _profile_alias_lookup, _profile_suffixed

logger = logging.getLogger(__name__)

# What azure-identity signs in to Azure Foundry with. Withheld only from a profile that signs in this way:
# they are also the standard sign-in of Terraform and Azure SDK scripts. The client and tenant ids are no secrets.
_ENTRA_SIGN_IN_ENV = frozenset({"AZURE_CLIENT_SECRET", "AZURE_CLIENT_CERTIFICATE_PASSWORD",
                                "AZURE_CLIENT_CERTIFICATE_PATH", "AZURE_FEDERATED_TOKEN_FILE"})


def _signs_in_with_entra(config_path: Path | None = None) -> bool:
    """Whether the bound profile's config, or the one at *config_path*, signs in to Azure Foundry with Entra ID.
    Another provider ignores a ``model.auth_mode`` that a model switch left behind (``_resolve_azure_foundry_runtime``)."""
    try:
        try:
            config = load_user_config_effective(config_path, fail_closed=True, want_deepcopy=False)
        except Exception:  # a broken file is judged by its last good copy
            config = load_user_config_effective(config_path, want_deepcopy=False)
            if "model" not in config:  # there is none
                raise
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- an unknown sign-in is withheld
        logger.warning("Cannot read model.auth_mode; commands run without the AZURE_* sign-in variables: %s", exc)
        return True
    model = config.get("model")
    return isinstance(model, dict) and [str(model.get(key) or "").strip().lower() for key in ("provider", "auth_mode")] == [
        "azure-foundry", "entra_id"]


def _launch_sign_in_is_foreign(home: Path) -> bool:
    """Whether *home* is served by the process of another profile that signs in with Entra ID, and does not
    itself: the sign-in in the process environment is then not its own."""
    launch = get_routing_process_hermes_home()
    return (hermes_home_key(home) != hermes_home_key(launch) and _signs_in_with_entra(launch / "config.yaml")
            and not _signs_in_with_entra(home / "config.yaml"))


def withheld_from_commands() -> frozenset[str]:
    """The names a command must not get, upper-folded, whether its environment holds them or not: a login
    profile may export them. ``<NAME>_<PROFILE>`` is the same credential as ``<NAME>``."""
    own: set[str] = set()
    if not _signs_in_with_entra():
        if not _launch_sign_in_is_foreign(get_hermes_home()):
            return frozenset()
        own = {name.upper() for name in current_secret_scope() or {}}  # what the served profile sets itself
    names = (_ENTRA_SIGN_IN_ENV | _profile_suffixed(_ENTRA_SIGN_IN_ENV)) - own
    return frozenset(name for name in names if not is_env_passthrough(name))


def drop_withheld_from_commands(env: dict[str, str]) -> dict[str, str]:
    """Drop :func:`withheld_from_commands` from *env* in place; returns *env*."""
    withheld = withheld_from_commands()
    for name in [name for name in env if name.upper() in withheld]:
        del env[name]
    return env


def drop_foreign_sign_in(env: dict[str, str], home: str | Path) -> dict[str, str]:
    """Drop the launch profile's sign-in from *env* in place, for a Hermes process that acts for the served
    profile *home*: there it would pass for that profile's own and reach its commands. A profile that uses
    Entra ID keeps it, to sign in with. Call it before the profile's own secrets are added."""
    if _launch_sign_in_is_foreign(Path(home)):
        launch_name = _profile_alias_lookup(get_routing_process_hermes_home())
        for name in [name for name in env if (launch_name(name) or name.upper()) in _ENTRA_SIGN_IN_ENV]:
            del env[name]
    return env
