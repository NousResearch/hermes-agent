"""The config schema-version stamp: raw reads of ``_config_version`` from config.yaml.

Split out of :mod:`hermes_cli.config` (code-health size ratchet); ``hermes_cli.config``
late-imports these and re-exports them, and :mod:`scripts.docker_config_migrate` reads the
raw stamp directly. ``_coerce_config_version`` stays module-private here.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional, Tuple

from hermes_cli.config_defaults import DEFAULT_CONFIG


def _coerce_config_version(value) -> int:
    """Return a safe integer config version, treating invalid values as legacy."""
    if isinstance(value, bool):
        return 0
    try:
        version = int(value)
    except (TypeError, ValueError):
        return 0
    return max(version, 0)


def read_config_version_stamp(*, raise_on_parse_error: bool = False) -> tuple[Optional[int], int]:
    """Single raw read behind ``check_config_version()``: ``(stamp, latest_version)`` where
    *stamp* is ``None`` when config.yaml parsed but carries no ``_config_version`` key (a
    never-stamped current-schema file, not an ancient install — ``migrate_config()`` gives it only
    the legacy-key steps). A missing file, or malformed YAML under a tolerant caller, reads as
    ``latest`` exactly as ``check_config_version()`` always reported it."""
    from hermes_cli.config import InvalidUserConfigError, _warn_config_parse_failure, get_config_path
    from hermes_cli.config_backend import config_exists, read_config_doc_readonly

    latest = _coerce_config_version(DEFAULT_CONFIG.get("_config_version", 1)) or 1
    config_path = get_config_path()
    if not config_exists(config_path):
        return latest, latest

    try:
        config = read_config_doc_readonly(config_path)
    except Exception as e:
        _warn_config_parse_failure(config_path, e)
        if raise_on_parse_error:
            raise InvalidUserConfigError(
                f"Cannot inspect {config_path}: config.yaml is not valid YAML ({e})"
            ) from e
        return latest, latest

    if config is None:
        config = {}  # empty file / bare document: valid first-run state
    if not isinstance(config, dict):
        # A list/scalar root parses fine but is just as unusable as broken YAML: save_config()
        # would refuse it later, after .env was already rewritten. Strict callers see it up front.
        if raise_on_parse_error:
            raise InvalidUserConfigError(
                f"Cannot inspect {config_path}: config.yaml top-level value must be "
                f"a mapping, got {type(config).__name__}"
            )
        config = {}
    if "_config_version" not in config:
        return None, latest
    return _coerce_config_version(config.get("_config_version")), latest


def newer_stamp_message(stamp: int) -> str:
    """Why a config stamped *stamp* by a newer build gets no migration."""
    latest = _coerce_config_version(DEFAULT_CONFIG.get("_config_version", 1)) or 1
    return (f"config.yaml is at version {stamp}, written by a newer Hermes (this build knows up to "
            f"{latest}). No migration runs on it, so this build does not rewrite settings the newer one "
            "wrote. Update Hermes to migrate it.")


def check_config_version(*, raise_on_parse_error: bool = False) -> tuple[int, int]:
    """Return ``(current_version, latest_version)`` from the raw on-disk config.
    Reads the raw file rather than ``load_config()``: the deep-merge would make a file lacking
    ``_config_version`` inherit the latest version, hiding that the schema was never migrated.
    Invalid YAML gets a parse warning, not an automatic schema rewrite. Tolerant runtime status
    callers keep the historical latest/latest fallback for malformed YAML; mutation and explicit
    validation paths set ``raise_on_parse_error`` so a parse failure or a non-mapping root cannot
    be mistaken for an up-to-date config. A file with no version key reads as 0."""
    stamp, latest = read_config_version_stamp(raise_on_parse_error=raise_on_parse_error)
    return (0 if stamp is None else stamp), latest


def note_first_stamp(
    home, on_disk: dict, to_write: dict, *, pinned_out: list[str] | None = None,
    preserve_keys: set[tuple[str, ...]] | None = None,
) -> list[str]:
    """``save_config`` is about to give *home*'s config.yaml (*on_disk*: missing or never stamped) its first
    ``_config_version`` outside a migration, so the steps up to that version never see this home. Do into
    *to_write* what they would have done with the home's pre-split files: record the left-core rows in use
    (``left_core_migration.record_core_use``; a Labs row only on its gateway's record), or the stamp
    would make a home that ran the core feature look newer than the split, and move its AGENT_BROWSER_* settings (``config_migrations_browser``), which
    nothing reads any more. Returns those browser moves."""
    if "_config_version" in on_disk or "_config_version" not in to_write:
        return []
    from agent.safe_worker_policy import worker_config_snapshot
    if worker_config_snapshot() is not None:
        return []  # a frozen worker never reads the profile's files; its owner migrates the home
    from hermes_cli.config_migrations_browser import adopt_agent_browser_env
    from hermes_cli.config_migrations import CHOSEN_WHISPER_KEY, drop_seeded_whisper, pending_lsp_defaults
    from hermes_cli.left_core_migration import LEFT_CORE, record_core_use
    # An unrelated save can stamp an old config before post-update runs. Only reset
    # values carried over from disk, not a new choice made by this write.
    lsp = to_write.get("lsp")
    if isinstance(lsp, dict) and _coerce_config_version(to_write["_config_version"]) >= 60:
        for key, value in pending_lsp_defaults(on_disk).items():
            if lsp.get(key) == on_disk["lsp"][key] and ("lsp", key) not in (preserve_keys or ()):
                lsp[key] = value
    chosen = to_write.pop(CHOSEN_WHISPER_KEY, None) or on_disk.get(CHOSEN_WHISPER_KEY)  # v67 may have consumed it
    if (not chosen and _local_stt_model(on_disk.get("stt")) == "base"
            and ("stt", "local", "model") not in (preserve_keys or ())):
        drop_seeded_whisper(to_write)
    for version in sorted({feature.left_at for feature in LEFT_CORE if feature.left_at}):
        record_core_use(home, to_write, version, first_stamp=True)
    return adopt_agent_browser_env(home, to_write, pinned_out=pinned_out, preserve_keys=preserve_keys)


def stamp_new_config(home, config: dict, *, pinned_out: list[str] | None = None) -> list[str]:
    """Stamp a newly created ``config.yaml`` with the current schema version and run first-stamp adoption."""
    config["_config_version"] = _coerce_config_version(DEFAULT_CONFIG.get("_config_version", 1)) or 1
    return note_first_stamp(home, {}, config, pinned_out=pinned_out)


def lsp_reset_pending(config: dict) -> bool:
    """An explicit old stamp is not consent, even if the migration could not finish."""
    return "_config_version" in config and _coerce_config_version(config["_config_version"]) < 60


def _requires_lsp_migration(key: str, value: str) -> bool:
    """Opting out is always safe, even when the upgrade cannot run."""
    from hermes_cli.config import _coerce_config_set_value

    if key == "lsp.enabled":
        return _coerce_config_set_value(key, value) is not False
    if key == "lsp.install_strategy":
        return value != "manual"
    return key == "lsp"


_WHISPER_CHOICE_VERSION = 67


def _local_stt_model(stt):
    local = stt.get("local") if isinstance(stt, dict) else None
    return local.get("model") if isinstance(local, dict) else None


def whisper_reset_pending(raw: dict) -> bool:
    """Whether config step v67 has yet to drop a seeded Whisper `base` from *raw*. Bundles never run
    `hermes update`, and boot migrates only the launching home's stamped config."""
    if _coerce_config_version(raw.get("_config_version")) >= _WHISPER_CHOICE_VERSION:
        return False
    from hermes_cli.config import is_managed
    from hermes_cli.config_backend import supports_file_tooling
    from hermes_cli.config_migrations import CHOSEN_WHISPER_KEY
    from hermes_cli.managed_scope import is_key_managed

    # A managed config is never migrated, so its owner could not record a choice of `base`.
    return (not raw.get(CHOSEN_WHISPER_KEY) and supports_file_tooling() and not is_managed()
            and not is_key_managed("stt.local.model"))


def holds_seeded_whisper(raw: dict) -> bool:
    """Whether *raw*'s `stt.local.model` is the installer-seeded Whisper `base` v67 will drop."""
    return _local_stt_model(raw.get("stt")) == "base" and whisper_reset_pending(raw)


def _pending_raw() -> dict | None:
    """This home's raw config, or None off the file backend, where an extra read moves the save base."""
    from hermes_cli.config_backend import supports_file_tooling
    if not supports_file_tooling():
        return None
    from hermes_cli.config import read_raw_config_readonly
    return read_raw_config_readonly()


def without_seeded_whisper(stt):
    """*stt*, loaded from this home's config, with the local model v67 will leave it."""
    if _local_stt_model(stt) != "base":
        return stt
    raw = _pending_raw()
    if raw is None or not holds_seeded_whisper(raw):
        return stt
    return {**stt, "local": {**stt["local"], "model": DEFAULT_CONFIG["stt"]["local"]["model"]}}


def legacy_stt_model(stt: dict):
    """The pre-v14 flat `stt.model`. Its `base` is the old default, also after an unrelated save stamped
    the file; a chosen `base` lives in stt.local.model."""
    model = stt.get("model")
    if model != "base" or str(stt.get("provider") or "").strip().lower() not in ("", "local_command"):
        return model
    from hermes_cli.config import is_managed
    from hermes_cli.config_backend import supports_file_tooling
    from hermes_cli.managed_scope import is_key_managed
    return None if supports_file_tooling() and not is_managed() and not is_key_managed("stt.model") else model


def shown_config(config: dict) -> dict:
    """This home's loaded *config*, changed in place, with the local model v67 will leave it."""
    from hermes_cli.config_migrations import CHOSEN_WHISPER_KEY
    if "stt" in config and not config.get(CHOSEN_WHISPER_KEY):
        config["stt"] = without_seeded_whisper(config["stt"])
    return config


def working_config(config: dict) -> dict:
    """A loaded *config* that a wizard may save more than once. Only a first stamp makes its stale `base`
    look chosen; under an older stamp the seed stays for the runtime fallback until migration."""
    return shown_config(config) if config.get("_config_version") == DEFAULT_CONFIG["_config_version"] else config


def settle_form_whisper(config: dict, sent: dict, raw: dict) -> None:
    """Apply the local model a settings form *sent* into *config*. An echoed default leaves the seed in
    place for the runtime fallback; an unstamped file drops it on this save anyway."""
    default = DEFAULT_CONFIG["stt"]["local"]["model"]
    if (_local_stt_model(sent.get("stt")) == default and "_config_version" in raw and holds_seeded_whisper(raw)
            and whisper_reset_pending(config)):  # a reset to defaults sends the current stamp
        config["stt"] = {**config["stt"], "local": {**config["stt"]["local"], "model": "base"}}
    else:
        record_whisper_choice(config, sent, raw)


def record_whisper_choice(config: dict, sent: dict, raw: dict | None = None) -> None:
    """Keep a `base` that *sent* puts into *config*, about to replace *raw* (default: the file), as the
    user's choice. Only this key is settled: a form saved again would undo what else a full migration changed."""
    if _local_stt_model(sent.get("stt")) != "base":
        return
    if raw is None:
        raw = _pending_raw()
    if raw is not None and whisper_reset_pending(raw):
        from hermes_cli.config_migrations import CHOSEN_WHISPER_KEY
        config[CHOSEN_WHISPER_KEY] = ["stt.local.model"]


def _version_before_choice(key: str, value: str) -> int:
    """The config version a file must reach before this choice is written: that step resets the same value
    when it is an old default, and would undo the choice later. 0 for every other key."""
    if key == "stt.local.model" and value.strip() == "base":
        return _WHISPER_CHOICE_VERSION
    return 60 if _requires_lsp_migration(key, value) else 0


def _validate_edit(key: str, value: str, force: bool) -> None:
    """Do not commit a migration for a refused edit. Check again under the normal write lock."""
    from copy import deepcopy
    from hermes_cli.config import (
        _coerce_config_set_value, _exit_invalid, _refuse_container_type_mismatch, _set_nested,
        read_raw_config_readonly,
    )
    from hermes_cli.config_section_guard import _guard_section_overwrite

    doc = deepcopy(read_raw_config_readonly())
    parsed = _coerce_config_set_value(key, value)
    _guard_section_overwrite(key, parsed, doc, force)
    parsed = _refuse_container_type_mismatch(key, parsed, doc, force)
    try:
        _set_nested(doc, key, parsed)
    except ValueError as exc:
        _exit_invalid(f"✗ {exc}")


@contextmanager
def edit_for_config_set(path, key: str, value: str, force: bool):
    """Apply the old defaults reset before an explicit choice, never on top of it.

    An absent file already reads as current: stamp it in the setter's first write.
    Existing files must go through the normal ladder so no other step is skipped.
    """
    from hermes_cli.config import InvalidUserConfigError, migrate_config, user_config_edit
    from hermes_cli.config_backend import config_exists, supports_file_tooling

    needed = _version_before_choice(key, value) if supports_file_tooling() else 0
    if needed:
        stamp, _ = read_config_version_stamp(raise_on_parse_error=True)
        if stamp is None or stamp < needed:
            _validate_edit(key, value, force)
            migrate_config(interactive=False, quiet=True)
    with user_config_edit(path) as doc:
        if needed:
            # Check the actual document under the write lock: migration can refuse
            # a below-floor config or stop at an earlier step without raising.
            if not doc and not config_exists(path):
                stamp_new_config(path.parent, doc)
            elif "_config_version" not in doc or _coerce_config_version(doc["_config_version"]) < needed:
                raise InvalidUserConfigError(
                    f"Cannot set {key} until config migration reaches version {needed}. "
                    "Resolve any migration warnings and run `hermes config migrate` first."
                )
        yield doc


def stamp_missing_config() -> bool:
    """A missing config.yaml reads as current (:func:`read_config_version_stamp`), so no config step ever
    runs on the home. When its .env still carries AGENT_BROWSER_* settings, create config.yaml with its
    first stamp (:func:`note_first_stamp`) now, before callers trust that shortcut, or the browser those
    settings chose is lost. A home without them stays without a config.yaml. Returns whether one was written."""
    from hermes_cli.config import _secure_file, atomic_config_write, get_config_path, is_managed
    from hermes_cli.config_backend import config_exists
    path = get_config_path()
    if config_exists(path) or is_managed():
        return False
    config = {"_config_version": _coerce_config_version(DEFAULT_CONFIG.get("_config_version", 1)) or 1}
    if not note_first_stamp(path.parent, {}, config):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_config_write(path, config)
    _secure_file(path)
    return True
