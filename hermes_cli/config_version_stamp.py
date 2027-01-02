"""The config schema-version stamp: raw reads of ``_config_version`` from config.yaml.

Split out of :mod:`hermes_cli.config` (code-health size ratchet); ``hermes_cli.config``
late-imports these and re-exports them, and :mod:`scripts.docker_config_migrate` reads the
raw stamp directly. ``_coerce_config_version`` stays module-private here.
"""

from __future__ import annotations

import threading
import logging
import os
from contextlib import contextmanager
from typing import Optional, Tuple

from hermes_cli.config_defaults import DEFAULT_CONFIG
from utils import is_truthy_value

logger = logging.getLogger(__name__)

_STAMP_CACHE_MAX = 64
_stamp_cache_lock = threading.Lock()
_stamp_cache: dict[tuple[str, object], tuple[Optional[int], int]] = {}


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
    from hermes_cli.config_backend import config_cache_version_or_none, config_exists, read_config_doc_readonly

    latest = _coerce_config_version(DEFAULT_CONFIG.get("_config_version", 1)) or 1
    config_path = get_config_path()
    if not config_exists(config_path):
        return latest, latest

    cache_ver = None if raise_on_parse_error else config_cache_version_or_none(config_path)
    cache_key = (str(config_path), cache_ver) if cache_ver is not None else None
    if cache_key is not None:
        with _stamp_cache_lock:
            cached = _stamp_cache.get(cache_key)
        if cached is not None and cached[1] == latest:
            return cached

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
        result: tuple[Optional[int], int] = (None, latest)
    else:
        result = (_coerce_config_version(config.get("_config_version")), latest)
    if cache_key is not None:
        with _stamp_cache_lock:
            if len(_stamp_cache) >= _STAMP_CACHE_MAX:
                _stamp_cache.clear()
            _stamp_cache[cache_key] = result
    return result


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
    from hermes_cli.config_migrations import CHOSEN_KEY, drop_seeded_whisper, pending_lsp_defaults
    from hermes_cli.left_core_migration import LEFT_CORE, record_core_use
    # An unrelated save can stamp an old config before post-update runs. Only reset
    # values carried over from disk, not a new choice made by this write.
    lsp = to_write.get("lsp")
    if isinstance(lsp, dict) and _coerce_config_version(to_write["_config_version"]) >= 60:
        for key, value in pending_lsp_defaults(on_disk).items():
            if lsp.get(key) == on_disk["lsp"][key] and ("lsp", key) not in (preserve_keys or ()):
                lsp[key] = value
    # A migration may have consumed the note of a choice already, so the file's own counts too.
    chosen = [*(to_write.pop(CHOSEN_KEY, None) or ()), *(on_disk.get(CHOSEN_KEY) or ())]
    if ("stt.local.model" not in chosen and _local_stt_model(on_disk.get("stt")) == "base"
            and ("stt", "local", "model") not in (preserve_keys or ())):
        drop_seeded_whisper(to_write)
    if ("stt.provider" not in chosen and holds_seeded_nous_stt(on_disk) and _on_nous_stt(to_write.get("stt"))
            and ("stt", "provider") not in (preserve_keys or ())):
        to_write["stt"] = _off_nous_stt(to_write["stt"])
    if "stt.provider" not in chosen and holds_seeded_nous_stt(on_disk) and not (to_write.get("stt") or {}).get("provider"):
        from hermes_cli.config_migrations import nous_stt_moved_note
        from hermes_cli.left_core_migration import defer_startup_notice
        defer_startup_notice(nous_stt_moved_note(home), home=home)  # v69 won't run here to say it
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


# The step that unsets each old speech-to-text default.
_WHISPER_CHOICE_VERSION = 67
_NOUS_STT_CHOICE_VERSION = 69


def _local_stt_model(stt):
    local = stt.get("local") if isinstance(stt, dict) else None
    return local.get("model") if isinstance(local, dict) else None


def _reset_pending(raw: dict, key: str, version: int) -> bool:
    """Whether config step *version* has yet to unset *raw*'s old default of *key*. Bundles never run
    `hermes update`, and boot migrates only the launching home's stamped config."""
    if _coerce_config_version(raw.get("_config_version")) >= version:
        return False
    from hermes_cli.config import is_managed
    from hermes_cli.config_backend import supports_file_tooling
    from hermes_cli.managed_scope import is_key_managed
    from speech.transcription.languages import chosen_before_migration

    # A managed config is never migrated, so its owner could not record a choice of the old default.
    return (not chosen_before_migration(raw, key) and supports_file_tooling() and not is_managed()
            and not is_key_managed(key))


def whisper_reset_pending(raw: dict) -> bool:
    """Whether config step v67 has yet to drop a seeded Whisper `base` from *raw*."""
    return _reset_pending(raw, "stt.local.model", _WHISPER_CHOICE_VERSION)


def holds_seeded_whisper(raw: dict) -> bool:
    """Whether *raw*'s `stt.local.model` is the installer-seeded Whisper `base` v67 will drop."""
    return _local_stt_model(raw.get("stt")) == "base" and whisper_reset_pending(raw)


def _on_nous_stt(stt) -> bool:
    """Whether *stt* sends speech through the Nous gateway: `nous`, or the older `use_gateway` flag."""
    if not isinstance(stt, dict):
        return False
    provider = str(stt.get("provider") or "").strip().lower()
    return provider == "nous" or (provider in ("", "openai") and is_truthy_value(stt.get("use_gateway")))


def _nous_stt_unchosen(stt) -> bool:
    """Whether *stt* is on Nous with nothing next to it that only a user sets: another speech model (also in the
    pre-v14 places), an endpoint or a key. Speech-to-text that is off is left as it is."""
    if not _on_nous_stt(stt) or not is_truthy_value(stt.get("enabled", True), default=True):
        return False
    openai, nous = (stt[name] if isinstance(stt.get(name), dict) else {} for name in ("openai", "nous"))
    models = (openai.get("model"), nous.get("model"), stt.get("model"))
    return (not openai.get("base_url") and not openai.get("api_key")
            and all(str(model or "").strip() in ("", "whisper-1", "base") for model in models))


def _tinyasr_serves(stt: dict) -> bool:
    """Whether TinyASR would transcribe for *stt* on this machine: it can run or be installed here, no command of
    the user's own, Whisper size or language it cannot write is set, and a language set for Nous still applies."""
    if os.getenv("HERMES_LOCAL_STT_COMMAND", "").strip() or _local_stt_model(stt) not in (
            None, "", DEFAULT_CONFIG["stt"]["local"]["model"]):
        return False
    openai = stt.get("openai")
    spoken = str((openai.get("language") if isinstance(openai, dict) else None) or "").strip()
    try:
        from speech.transcription import tinyasr
        # Nous reads stt.openai.language, then stt.language; TinyASR reads stt.local.language, then stt.language.
        on_nous = spoken or tinyasr.pinned_language({"language": stt.get("language")})
        if on_nous and on_nous != tinyasr.pinned_language(stt):
            return False
        return tinyasr.covers(stt) and (tinyasr.engine_path() is not None or tinyasr.installable())
    except Exception:  # health: allow BLE001 -- a failed engine lookup keeps the speech-to-text that works
        logger.warning("TinyASR lookup failed; speech-to-text stays on Nous", exc_info=True)
        return False


def without_nous_stt(stt):
    """*stt* without the Nous selection older versions wrote for signed-in subscribers, so it follows the local
    default. *stt* itself where the user or an administrator decided, or TinyASR cannot take over."""
    if not _nous_stt_unchosen(stt):
        return stt
    from hermes_cli.config import is_managed
    from hermes_cli.config_backend import supports_file_tooling
    from hermes_cli.managed_scope import managed_config_keys
    if not supports_file_tooling() or is_managed() or any(key.startswith("stt.") for key in managed_config_keys()):
        return stt
    local = _off_nous_stt(stt)
    return local if _tinyasr_serves(local) else stt


def holds_seeded_nous_stt(raw: dict) -> bool:
    """Whether *raw* is on the Nous speech-to-text selection v69 will unset, once v67 dropped a seeded `base`."""
    stt = raw.get("stt")
    if not isinstance(stt, dict) or not _nous_stt_unchosen(stt) or not _reset_pending(raw, "stt.provider", _NOUS_STT_CHOICE_VERSION):
        return False
    if holds_seeded_whisper(raw):
        stt = {**stt, "local": {**stt["local"], "model": DEFAULT_CONFIG["stt"]["local"]["model"]}}
    return without_nous_stt(stt) is not stt


def _off_nous_stt(stt: dict) -> dict:
    return {key: value for key, value in stt.items() if key not in ("provider", "use_gateway")}


def without_seeded_nous_stt(stt):
    """*stt*, loaded from this home's config, with the provider v69 will leave it. The file decides: an edit made
    in *stt* since (a Whisper size, a language) must not bring Nous back."""
    if not _on_nous_stt(stt):
        return stt
    raw = _pending_raw()
    return stt if raw is None or not holds_seeded_nous_stt(raw) else _off_nous_stt(stt)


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
    """This home's loaded *config*, changed in place, with the speech-to-text v67 and v69 will leave it."""
    from speech.transcription.languages import chosen_before_migration
    if "stt" in config and not chosen_before_migration(config, "stt.local.model"):
        config["stt"] = without_seeded_whisper(config["stt"])
    if "stt" in config and not chosen_before_migration(config, "stt.provider"):
        config["stt"] = without_seeded_nous_stt(config["stt"])
    return config


def working_config(config: dict) -> dict:
    """A loaded *config* that a wizard may save more than once. Only a first stamp makes its stale `base`
    look chosen; under an older stamp the seed stays for the runtime fallback until migration."""
    return shown_config(config) if config.get("_config_version") == DEFAULT_CONFIG["_config_version"] else config


def settle_form_stt(config: dict, sent: dict, raw: dict) -> None:
    """Apply the speech-to-text choices a settings form *sent* into *config*. An echoed default leaves the seed in
    place for the runtime fallback while the saved file still awaits v67."""
    default = DEFAULT_CONFIG["stt"]["local"]["model"]
    if (_local_stt_model(sent.get("stt")) == default and holds_seeded_whisper(raw)
            and whisper_reset_pending(config)):  # a reset to defaults sends the current stamp
        config["stt"] = {**config["stt"], "local": {**config["stt"]["local"], "model": "base"}}
    else:
        record_whisper_choice(config, sent, raw)
    if _on_nous_stt(sent.get("stt")):
        # Where the file stays on Nous the form showed it, and may only send it back.
        # An edit that makes it look like the old default (the model back to whisper-1) is a choice too.
        if holds_seeded_nous_stt(raw) or not _on_nous_stt(raw.get("stt")) or holds_seeded_nous_stt(config):
            record_nous_stt_choice(config, raw)
    elif holds_seeded_nous_stt(raw) and _on_nous_stt(config.get("stt")) and not holds_seeded_nous_stt(config):
        # The form showed local transcription. What it changed (a Whisper size, a language, the stamp of a reset
        # to defaults) would make the old selection read as a choice.
        config["stt"] = _off_nous_stt(config["stt"])


def _record_choice(config: dict, key: str) -> None:
    from hermes_cli.config_migrations import CHOSEN_KEY
    config[CHOSEN_KEY] = list(dict.fromkeys([*(config.get(CHOSEN_KEY) or ()), key]))


def record_whisper_choice(config: dict, sent: dict, raw: dict | None = None) -> None:
    """Keep a `base` that *sent* puts into *config*, about to replace *raw* (default: the file), as the
    user's choice. Only this key is settled: a form saved again would undo what else a full migration changed."""
    if _local_stt_model(sent.get("stt")) != "base":
        return
    if raw is None:
        raw = _pending_raw()
    if raw is not None and whisper_reset_pending(raw):
        _record_choice(config, "stt.local.model")


def record_nous_stt_choice(config: dict, raw: dict | None = None) -> None:
    """:func:`record_whisper_choice` for a pick of Nous speech-to-text already in *config*."""
    if not _on_nous_stt(config.get("stt")):
        return
    if raw is None:
        raw = _pending_raw()
    if raw is not None and _reset_pending(raw, "stt.provider", _NOUS_STT_CHOICE_VERSION):
        _record_choice(config, "stt.provider")


def _version_before_choice(key: str, value: str) -> int:
    """The config version a file must reach before this choice is written: that step resets the same value
    when it is an old default, and would undo the choice later. 0 for every other key."""
    if key == "stt.local.model" and value.strip() == "base":
        return _WHISPER_CHOICE_VERSION
    if (key == "stt.provider" and value.strip().lower() == "nous") or (
            key == "stt.use_gateway" and is_truthy_value(value)):
        return _NOUS_STT_CHOICE_VERSION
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
    if key.startswith("stt."):
        raw = _pending_raw() or {}
        if _on_nous_stt(raw.get("stt")) and _reset_pending(raw, "stt.provider", _NOUS_STT_CHOICE_VERSION):
            needed = _NOUS_STT_CHOICE_VERSION  # decide on the file as it was: the edit could turn a yes into a no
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
