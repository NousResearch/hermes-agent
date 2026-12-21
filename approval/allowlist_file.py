"""The ``command_allowlist`` value in config.yaml: read it as a set, and undo a write nobody could verify.

The gate (``approval.gate``) owns the read-merge-write-reread cycle and its locks; this module holds
the pure value parsing and the rollback it falls back to when a saved list could not be re-read.
"""
import logging

import hermes_yaml as yaml
from hermes_cli import config as _hermes_config
from hermes_cli.config_read_errors import FailedConfigRead
from hermes_cli.config_worker_save import ABSENT as _ABSENT
from approval.unverified_grants import FallbackAllowlist, MalformedAllowlist

logger = logging.getLogger(__name__)


def allowlist_of(config: dict) -> set:
    """*config*'s ``command_allowlist`` as a set: a legacy string recovered, any other malformed value an empty
    :class:`MalformedAllowlist`. From a fail-open fallback (``FailedConfigRead``) it is a :class:`FallbackAllowlist`."""
    found = _allowlist_value(config)
    return FallbackAllowlist(found) if isinstance(config, FailedConfigRead) else found


def _allowlist_value(config: dict) -> set:
    raw = config.get("command_allowlist")
    legacy = isinstance(raw, str)
    if legacy:
        # Old config-set versions serialized list values as scalar strings.
        try:
            raw = yaml.safe_load(raw)
        except yaml.YAMLError:
            raw = False
    if raw is None and not legacy:
        raw = []
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        logger.warning("Ignoring malformed command_allowlist; configure a list of strings.")
        return MalformedAllowlist()
    if legacy:
        logger.warning("Recovered legacy string command_allowlist; re-save it as a list of strings.")
    return set(raw)


def roll_back_allowlist(config: dict, live: dict | None, prior, written: list[str]) -> None:
    """Best-effort: put back the ``command_allowlist`` (*prior*, ``_ABSENT`` = no key) a save replaced
    with *written*, for a write whose read-back failed. Callers hold ``gate._allowlist_write_lock``."""
    if prior is _ABSENT and live is None:
        config.pop("command_allowlist", None)
    else:  # a frozen worker's save keeps a key it is not given: an empty list takes back what was written
        config["command_allowlist"] = [] if prior is _ABSENT else prior
    try:
        if live is None:
            _hermes_config.save_config(config)
        else:
            _hermes_config.save_config(config, edit_base={"command_allowlist": written})
    except Exception as e:  # health: allow BLE001 -- best-effort undo: the save already reports not_saved
        logger.warning("Could not roll back an unverified allowlist write: %s", e, exc_info=True)
