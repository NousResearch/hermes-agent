"""What Hermes does when an existing ``config.yaml`` cannot be read or parsed.

Readers fail open (``{}`` / defaults / last-known-good) so a broken file never takes the process
down; this module makes that fallback loud (one warning per file signature, a ``corrupt`` backup),
remembers the failure for :func:`get_active_config_parse_failure`, and marks every fallback as a
:class:`FailedConfigRead` so the writers refuse to persist it.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional


logger = logging.getLogger(__name__)

# (config_path, mtime_ns, size) tuples already warned about, so concurrent CLI/gateway
# loads of a broken config.yaml don't spam stderr. A changed file (new mtime) warns again.
_CONFIG_PARSE_WARNED: set = set()

# path -> (mtime_ns, size, error message) of active parse failures. Written by
# _warn_config_parse_failure() (the single funnel for every load-path parse failure) and
# probed by get_active_config_parse_failure() so provider auto-resolution can refuse to
# adopt a paid provider from env keys while the user's REAL config is unreadable.
_CONFIG_PARSE_FAILURES: dict = {}

# (key, type name, hash of the value) of malformed sections already warned about: the CLI reads
# one file through two loaders, and a broken section is one problem. A changed value warns again.
_SECTION_WARNED: set = set()

_PARSE_FAILURE_FALLBACK_MSG = {
    "last-known-good": "Hermes is running on the settings it loaded before the edit until it is fixed, so recent changes are not applied.",
    "last-known-good-backup": "Hermes is running on your last good settings until it is fixed, so recent changes are not applied.",
    "refuse-write": "Nothing was written, so the existing file is preserved."}
_PARSE_FAILURE_DEFAULTS_MSG = (
    "Hermes is running on default settings until it is fixed, so none of your saved settings are applied.")
_PARSE_FAILURE_REPAIR_MSG = "Open it with `hermes config edit`, fix {where}, then run `hermes config check`."
_FIX_PERMS = "Fix the file permissions or move it aside first."
_FIX_YAML = (
    "Fix it with `hermes config edit` and check with `hermes config check`, or copy the newest good "
    "file from {backups} over config.yaml.")


def _yaml_error_location(exc: Exception) -> str:
    """``"line 12"`` from a PyYAML problem mark (1-based), else ``""``."""
    mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
    line = getattr(mark, "line", None)
    return f"line {line + 1}" if isinstance(line, int) else ""


def _yaml_error_details(exc: Exception) -> str:
    """Single-line ``Details:`` text: the PyYAML problem, or the exception's first line."""
    problem = getattr(exc, "problem", None)
    text = f"{problem}" if problem else str(exc).strip()
    return " ".join(text.split())


def format_config_parse_failure(config_path: Path, exc: Exception, *, fallback: str = "defaults") -> str:
    """User copy for an unparseable config.yaml: what happened, what Hermes is doing, how to fix.
    Only the problem line/column is printed; the raw PyYAML text goes to a ``Details:`` line."""
    where = _yaml_error_location(exc)
    at = f" at {where}" if where else ""
    fallback_msg = _PARSE_FAILURE_FALLBACK_MSG.get(fallback, _PARSE_FAILURE_DEFAULTS_MSG)
    if isinstance(exc, OSError):  # the file is intact; EMFILE/EIO/sharing violation, not a YAML problem
        return f"Your settings file ({config_path}) could not be read. {fallback_msg} {_read_error_fix(exc)}"
    repair = _PARSE_FAILURE_REPAIR_MSG.format(where=where or "the problem")
    return f"Your settings file ({config_path}) has a formatting error{at}. {fallback_msg} {repair}"


def unreadable_config_issue():
    """One :class:`ConfigIssue` while the active config.yaml exists but cannot be read, else None. Every
    reader falls back, so nothing else tells a client that the file is not in use. It names the line and
    never what is on it."""
    from hermes_cli.config import read_raw_config_readonly
    from hermes_cli.config_issues import ConfigIssue
    from hermes_constants import display_hermes_home

    config = read_raw_config_readonly()
    if not isinstance(config, FailedConfigRead):
        return None
    exc = config.read_error
    if not isinstance(exc, Exception):  # a SystemExit: the config server did not answer, no file to fix
        return None
    name = f"{display_hermes_home()}/config.yaml"
    unused = "Hermes is not using the settings in it until it is fixed."
    if isinstance(exc, OSError):
        return ConfigIssue("error", f"{name} could not be read. {unused}", _read_error_fix(exc))
    where = _yaml_error_location(exc)
    return ConfigIssue(
        "error", f"{name} has a formatting error{f' at {where}' if where else ''}. {unused}",
        _PARSE_FAILURE_REPAIR_MSG.format(where=where or "the problem"))


def _warn_config_parse_failure(
    config_path: Path, exc: Exception, *, fallback: str = "defaults") -> None:
    """Surface a config.yaml parse failure to log and stderr (once per file signature).
    Silent fallback to ``DEFAULT_CONFIG`` drops every user override, so this must be loud.

    ``fallback`` selects the message wording: ``"defaults"`` (fresh process, nothing else to serve) or
    ``"last-known-good"`` (in-process retention of the previously loaded config — see the codex#31188 port
    in ``hermes_cli.config._load_config_impl``).
    """
    try:
        from hermes_cli.config_backend import config_version
        sig = config_version(config_path)
        key = (str(config_path), *sig)
        _CONFIG_PARSE_FAILURES[str(config_path)] = (*_failure_version(config_path), str(exc))
    except OSError:
        key = (str(config_path), 0, 0, 0, 0)
    if key in _CONFIG_PARSE_WARNED:
        return
    _CONFIG_PARSE_WARNED.add(key)
    from hermes_cli.config_backups import backup_config
    # A read error leaves an intact file behind: no "corrupt" copy of a good file.
    backup_path = None if isinstance(exc, OSError) else backup_config(config_path, "corrupt")
    msg = format_config_parse_failure(config_path, exc, fallback=fallback)
    if backup_path is not None:
        msg += f" A copy of the broken file was saved to {backup_path}."
    logger.warning("%s Details: %s", msg, _yaml_error_details(exc))
    try:
        sys.stderr.write(f"⚠️  hermes config: {msg}\n    Details: {_yaml_error_details(exc)}\n")
        sys.stderr.flush()
    except Exception:
        pass


def section_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    """``config[key]`` as a fresh dict; absent or empty reads as ``{}``. Any other non-mapping value
    (``agent: fast``, ``agent: 90``) also reads as ``{}``, with a warning naming the key and the
    value's type but never the value, so loading keeps working while the user fixes the file (#144067)."""
    value = config.get(key)
    if isinstance(value, dict):
        return dict(value)
    seen = (key, type(value).__name__, hash(repr(value)))
    if value is not None and seen not in _SECTION_WARNED:
        _SECTION_WARNED.add(seen)
        logger.warning(
            "Ignoring the '%s' section of config.yaml: expected settings, found a value of type %s. "
            "Run `hermes config edit` to fix it.", key, type(value).__name__)
    return {}


def _failure_version(path: Path) -> tuple:
    """What a parse-failure record is matched on: ``file_cache_version`` hashed even once settled,
    because the record is compared long after it was taken and a same-tick same-size fix must clear
    it. An unreadable file (the OSError failures) gets its stat signature and the error's name."""
    from utils import file_cache_version
    try:
        return file_cache_version(path, always_digest=True)
    except OSError:
        from hermes_cli.config_backend import config_version
        return (*config_version(path), None)


def get_active_config_parse_failure() -> Optional[str]:
    """Return the recorded parse error while the ACTIVE config.yaml is still byte-identical
    (``file_cache_version`` with its content digest) to the file that failed to parse; else None."""
    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import versioned_cache_value

    try:
        path = get_config_path()
        path_key = str(path)
        if path_key not in _CONFIG_PARSE_FAILURES:
            return None
        return versioned_cache_value(_CONFIG_PARSE_FAILURES, path_key, _failure_version(path))
    except Exception:
        return None


class FailedConfigRead(dict):
    """The fail-open fallback a config reader serves when an existing config.yaml could not be read
    or parsed (``{}``, defaults or last-known-good). Readers use it like any dict; ``save_config`` /
    ``atomic_config_write`` refuse to persist it. The writer merges by deletion, so saving a fallback
    after one transient EMFILE/EIO replaced the whole file with the fallback plus the caller's edit.
    A dict subclass so the refusal survives the load→mutate→save round trip at every call site.
    ``fallback`` is ``"defaults"`` when nothing of the user's file survived (no last-known-good)."""

    def __init__(
        self,
        data: Any = (),
        *,
        error: BaseException,
        fallback: str | None = None,
        cache_key: Optional[tuple[Any, ...]] = None,
    ):
        super().__init__(data)
        self.read_error = error
        self.fallback = fallback
        self.cache_key = cache_key


def terminal_defaults(config: Any) -> Any:
    """``config["terminal"]``, the values that fill in what neither the user nor the managed layer sets. Without
    ``backend`` when nothing of an existing config.yaml survived: the lost file may have named a sandbox, and
    writing the default ``local`` would hide that from ``terminal_scope.enforce_no_refusal``."""
    terminal = config.get("terminal")
    if isinstance(terminal, dict) and isinstance(config, FailedConfigRead) and config.fallback == "defaults":
        return {k: v for k, v in terminal.items() if k != "backend"}
    return terminal


class EmptyConfigRead(dict):
    """Config dict returned when ``config.yaml`` was absent or empty (no user settings loaded).

    Acts like a normal dict for readers and first-run writes; ``save_config`` and
    ``atomic_config_replace`` refuse to overwrite a now-populated file when this write would drop
    or reset settings that appeared on disk since the empty read.
    """

    def __init__(self, data: Any = (), *, empty: bool = True):
        super().__init__(data)
        self._empty = empty

    def copy(self) -> EmptyConfigRead:
        return EmptyConfigRead(super().copy(), empty=self._empty)

    @classmethod
    def carry(cls, source: Any, data: dict[str, Any]) -> dict[str, Any]:
        return cls(data) if isinstance(source, cls) and source._empty else data


def _lost_on_disk_paths(
    existing: dict[str, Any], proposed: dict[str, Any], prefix: tuple[str, ...] = (),
) -> list[str]:
    """Paths in *existing* that *proposed* would drop or overwrite with a different value."""
    lost: list[str] = []
    for key, old_value in existing.items():
        path = (*prefix, str(key))
        if key not in proposed:
            lost.append(".".join(path))
            continue
        new_value = proposed[key]
        if isinstance(old_value, dict):
            if isinstance(new_value, dict):
                lost.extend(_lost_on_disk_paths(old_value, new_value, path))
            else:
                lost.append(".".join(path))
        elif (type(new_value) is bool) != (type(old_value) is bool) or new_value != old_value:
            lost.append(".".join(path))
    return lost


def _refuse_empty_read_overwrite(
    config_path: Path, source: Any, existing: dict[str, Any], proposed: dict[str, Any],
) -> None:
    """Refuse to overwrite a populated config.yaml from a dict loaded when the file was blank/absent."""
    if not (isinstance(source, EmptyConfigRead) and source._empty and existing):
        return
    from hermes_cli.config_backend import ConfigWriteError, refuse_ignored_write
    refuse_ignored_write()
    lost = _lost_on_disk_paths(existing, proposed)
    if not lost:
        return

    shown = ", ".join(lost[:12]) + (f", +{len(lost) - 12} more" if len(lost) > 12 else "")
    msg = (
        f"Your settings file ({config_path}) was empty when these settings were loaded, but now "
        f"holds saved settings this write would lose or reset ({shown}), so this change was not "
        "saved. Retry once the other writer finishes.")
    logger.error("%s", msg)
    raise ConfigWriteError(msg, code="config_empty_read_refused")


def _mark_empty_read_saved(source: Any) -> None:
    """Clear the empty-read flag once *source* itself has been persisted to disk."""
    if isinstance(source, EmptyConfigRead):
        source._empty = False


def _read_error_fix(exc: OSError) -> str:
    return _FIX_PERMS if isinstance(exc, PermissionError) else (
        "Try again; run `hermes config check` if it keeps failing.")


def _refuse_failed_read(config_path: Path, data: Any) -> None:
    """Refuse to save a fallback; only a read error is worth retrying, bad YAML needs an edit."""
    if not isinstance(data, FailedConfigRead):
        return
    exc = data.read_error
    if isinstance(exc, OSError):
        raise _refuse_overwrite(config_path, "could not be read", exc, _read_error_fix(exc))
    if isinstance(exc, SystemExit):  # ConfigBackendUnavailable: the config backend could not serve it
        raise RuntimeError(f"The config could not be read, so this change was not saved: {exc.code}")
    raise _refuse_overwrite(
        config_path, "has a formatting error", exc, _FIX_YAML.format(backups=_backups_dir_display()))


def _refuse_overwrite(config_path: Path, reason: str, exc: Exception, fix: str) -> RuntimeError:
    """Error for a write that must not replace an existing config.yaml. Plain lead + ``Details:``."""
    where = _yaml_error_location(exc)
    at = f" ({where})" if where else ""
    return RuntimeError(
        f"Your settings file ({config_path}) {reason}{at}, so this change was not saved. {fix} "
        f"Details: {_yaml_error_details(exc)}")


def _backups_dir_display() -> str:
    from hermes_constants import display_hermes_home
    return f"{display_hermes_home()}/backups/config/"
