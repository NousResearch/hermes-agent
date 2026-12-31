"""Variables the profile's config keeps from the commands an agent runs on this host, beyond the
credential lists of ``local_env_policy``: ``terminal.env_passthrough`` may allow each of them again.

Applied to the environment a command starts from (terminal, background jobs, file search,
``execute_code``, ``no_agent`` cron scripts), not in the shared scrub: that also builds the environment
of Hermes' own workers, which need these values to sign in."""

import logging
import re
from collections.abc import Mapping
from pathlib import Path

from agent.secret_scope import current_secret_scope
from agent.session_client_env import toolchain_environ
from hermes_cli import managed_scope
from hermes_cli.config import cfg_get, get_config_path
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective, load_user_config_raw_last_good
from hermes_cli.env_loader import source_supplied_names
from hermes_cli.profile_env import is_global_env
from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
from session_rules.local_create import is_secret_env_name
from terminal_backends.env_passthrough import is_env_passthrough
from terminal_backends.local_env_policy import _is_terminal_first_party_env, _profile_alias_lookup, _profile_suffixed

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


# Safe-looking prefixes also admit an operator's own names (``USER_PASS``, ``HOME_DB_URL``), so a password suffix
# or a database URL with a password in it still withholds one. A bare "PASS" substring would hit
# COMPASS_DIR (session_rules.local_create); other URL schemes stay, a package index may need its login.
# The password is the login's (clients accept a raw ``@`` in the user name and ``/?#`` or a space in the
# password, so only a port or a list of hosts after the ``:`` rules one out) or a query field's (MySQL
# numbers them for multi-factor logins: ``password1=``). SQL Server
# puts ``;name=value`` settings right after the host, where an ``@`` belongs to a setting and not to a login.
_DB_URL_PASSWORD_RE = re.compile(
    r"[\s\"']*(?:(?:jdbc|r2dbcs?):(?:[\w-]+:)?)?"
    r"(?:postgres(?:ql)?|postgis|cockroachdb|mysql2?|mariadb|mssql|(?P<settings>sqlserver)|oracle|clickhouse|mongodb|rediss?|amqps?)"
    r"(?:[+:][\w.-]+)*://(?:(?(settings)(?![^:;/?#@\s]*(?::\d+)?;[\w\s]+=))"
    r"[^:/?#\[\s]*:(?!\d+(?:,[^/?#@\s]*)?(?:[/?#]|['\"]?[;,]?\s))[^\r\n]+@"
    r"|[^\r\n]*[?&;]\s*\w*(?:password|passwd|pwd)\d*\s*=[ \t]*[^&;\s])", re.IGNORECASE)


def holds_password(name: str, value: str) -> bool:
    return name.upper().endswith("_PASS") or _DB_URL_PASSWORD_RE.match(value) is not None


# Hermes' own settings whose names only look like a credential: a ``hermes`` a command runs reads them.
_HERMES_SETTINGS = frozenset({"HERMES_SESSION_KEY", "HERMES_SHARED_AUTH_DIR"})
_LAST_STRICT: dict[str, bool] = {}  # home key -> the last answer of the profile's own config
_LAST_MANAGED: dict[str, bool | None] = {}  # managed directory -> its last answer
# A line that may set the filter in a file YAML cannot load. The installers' template mentions it in a comment.
_ENV_FILTER_LINE_RE = re.compile(r"^(?!\s*#).*env_filter", re.MULTILINE)


def _may_set_filter(path: Path) -> bool:
    """Whether the config file at *path*, which cannot be loaded, may set ``terminal.env_filter`` (as
    ``approval.context`` asks for ``approvals.deny``): a broken file that does not name it changes nothing."""
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")  # config-reader: ok — only raw text survives a failed parse
    except OSError:
        return True
    return "\x00" in text or _ENV_FILTER_LINE_RE.search(text) is not None  # NULs: UTF-16 hides the name


def _is_strict(value: object) -> bool:
    """An unknown value is strict too: a misspelling must not switch the filter off."""
    text = "default" if value is None or value is False else str(value).strip().lower() or "default"
    if text not in ("default", "strict"):
        logger.warning("terminal.env_filter must be default or strict, not %r: using strict", value)
    return text != "default"


def _managed_strict() -> bool | None:
    """The administrator's answer; None when the managed config does not set the filter. Read on its own:
    the loader goes on without a managed file it cannot read."""
    managed_dir = str(managed_scope.configured_managed_dir())
    try:
        value = cfg_get(managed_scope.apply_managed_overlay({}, strict=True), "terminal", "env_filter")
    except Exception as exc:  # health: allow BLE001 -- whatever the managed read raises, the last answer stays
        logger.warning("Cannot read terminal.env_filter from the managed config: %s", exc)
        if managed_dir not in _LAST_MANAGED:
            return _may_set_filter(Path(managed_dir) / "config.yaml") or None
        return _LAST_MANAGED[managed_dir]
    _LAST_MANAGED[managed_dir] = None if value is None else _is_strict(value)
    return _LAST_MANAGED[managed_dir]


def _strict_filter() -> bool:
    """``terminal.env_filter: strict``. The administrator's answer wins, also while the profile's file is
    broken. A file that cannot be read keeps its last answer (the profile's also the one in its last good
    backup); without one, the filter is on if the file may set it."""
    if (managed := _managed_strict()) is not None:
        return managed
    key = hermes_home_key()
    try:
        config = load_user_config_effective(fail_closed=True, want_deepcopy=False)
        _LAST_STRICT[key] = _is_strict(cfg_get(config, "terminal", "env_filter"))
        return _LAST_STRICT[key]
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- answered below; the loader reports it
        if key in _LAST_STRICT:
            return _LAST_STRICT[key]
    try:  # an empty copy answers nothing: the loader also records one for a file that is not a mapping
        if load_user_config_raw_last_good():
            return _is_strict(cfg_get(load_user_config_effective(want_deepcopy=False), "terminal", "env_filter"))
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- unknown means strict
        logger.warning("Cannot read terminal.env_filter: using strict", exc_info=True)
        return True
    return _may_set_filter(get_config_path())


def _credential_like(env: Mapping[str, str]) -> set[str]:
    """The names of *env* that ``execute_code`` would withhold as a credential, plus every name an external
    secret source supplied. Process-wide settings and the Buzz carve-out stay."""
    supplied = {name.upper() for name in source_supplied_names()}
    return {name for name, value in env.items()
            if (is_secret_env_name(name) or holds_password(name, value or "") or name.upper() in supplied)
            and name.upper() not in _HERMES_SETTINGS and not is_global_env(name)
            and not _is_terminal_first_party_env(name)}


_GIT_CONFIG_RE = re.compile(r"GIT_CONFIG_(?:COUNT|(?:KEY|VALUE)_\d+)")
_GIT_CERT_KEYS = {"GIT_SSL_CERT": "GIT_SSL_KEY", "GIT_PROXY_SSL_CERT": "GIT_PROXY_SSL_KEY"}


def _withheld_sign_in() -> frozenset[str]:
    """The Entra ID sign-in, whether an environment holds it or not: a login profile may export it.
    ``<NAME>_<PROFILE>`` is the same credential as ``<NAME>``."""
    own: set[str] = set()
    if not _signs_in_with_entra():
        if not _launch_sign_in_is_foreign(get_hermes_home()):
            return frozenset()
        own = {name.upper() for name in current_secret_scope() or {}}  # what the served profile sets itself
    return (_ENTRA_SIGN_IN_ENV | _profile_suffixed(_ENTRA_SIGN_IN_ENV)) - own


def withheld_from_commands(env: Mapping[str, str], *, sign_in: bool = True) -> frozenset[str]:
    """The names a command must not get, upper-folded: those of *env* the filter withholds and, with
    *sign_in*, :func:`_withheld_sign_in`."""
    names = _credential_like(env) if _strict_filter() else set()
    if sign_in:
        names |= _withheld_sign_in()
    withheld = {name.upper() for name in names if not is_env_passthrough(name)}
    # Half of a set breaks git: every command fails on an incomplete GIT_CONFIG_* list, HTTPS on a certificate
    # without its key.
    if any(_GIT_CONFIG_RE.fullmatch(name) for name in withheld):
        withheld |= {name.upper() for name in env if _GIT_CONFIG_RE.fullmatch(name.upper())}
    return frozenset(withheld | {cert for cert, key in _GIT_CERT_KEYS.items() if key in withheld})


def drop_withheld_from_commands(env: dict[str, str], *, sign_in: bool = True) -> dict[str, str]:
    """Drop :func:`withheld_from_commands` from *env* in place; returns *env*."""
    withheld = withheld_from_commands(env, sign_in=sign_in)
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


def command_base_env(base: Mapping[str, str]) -> dict[str, str]:
    """What a turn's command starts from: *base* with the session's client toolchain. ``strict`` covers that
    too, because the client's shell exports secrets (``CONDA_PASS``, a database URL in ``NODE_*``). A sign-in
    variable the client sends is one the user listed in ``client_env_passthrough``: *base* went without its own."""
    return drop_withheld_from_commands(toolchain_environ(base), sign_in=False)
