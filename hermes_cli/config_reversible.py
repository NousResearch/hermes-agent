"""Reviewed, reversible config changes: ``hermes config propose`` / ``hermes config undo``.

Cost advice (an agent suggestion, a usage report) names a config key and a value. ``propose``
previews that change and, only with ``--yes``, applies it through the normal ``config set`` path and
records the exact prior state in ``<home>/config_changes.json``. ``undo`` puts it back:

* the whole config file byte-for-byte when nothing else touched it since the apply;
* otherwise only the proposed key (prior value, or removed when it was absent), leaving other
  edits alone;
* never when the key itself changed after the apply: that later edit wins and undo refuses.

Changes take effect for new sessions; a running session keeps the config it started with. Keys
that change tools, memory, plugins or MCP servers are refused: those change what the agent can do,
not what it costs, and are never applied from advice.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import hermes_yaml as yaml

_LEDGER_NAME = "config_changes.json"
_MISSING = object()
# Capability surfaces: advice may never switch these.
_REFUSED_PREFIXES = ("toolsets", "platform_toolsets", "tools", "memory", "mcp_servers", "plugins",
                     "skills", "agent.disabled_toolsets")


def _ledger_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / _LEDGER_NAME


def _load_ledger() -> list[dict[str, Any]]:
    try:
        data = json.loads(_ledger_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _save_ledger(entries: list[dict[str, Any]]) -> None:
    from utils.files import atomic_replace, mkstemp_beside
    path = _ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = mkstemp_beside(path, suffix=".tmp", prefix=".config_changes_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    atomic_replace(tmp, path)


def _read_bytes(path: Path) -> Optional[bytes]:
    """Raw bytes of the user config file, or None when absent or not a local file (a non-file
    backend gets key-only undo)."""
    from hermes_cli.config_backend import get_config_backend
    if not get_config_backend().supports_file_tooling():
        return None
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _sha(data: Optional[bytes]) -> Optional[str]:
    return None if data is None else hashlib.sha256(data).hexdigest()


def _value_at(data: Optional[bytes], key: str) -> Any:
    from hermes_cli.config import _MISSING as CONFIG_MISSING, _get_nested
    parsed = yaml.safe_load(data.decode("utf-8-sig")) if data else None
    value = _get_nested(parsed, key) if isinstance(parsed, dict) else CONFIG_MISSING
    return _MISSING if value is CONFIG_MISSING else value


def _show(key: str, value: Any) -> str:
    if value is _MISSING:
        return "(not set: default applies)"
    from hermes_cli.config_secret_refs import masked_display_value
    shown = masked_display_value(key, value)
    return json.dumps(shown) if isinstance(shown, (dict, list, str)) else str(shown)


def _encode(value: Any) -> dict[str, Any]:
    return {"present": False} if value is _MISSING else {"present": True, "value": value}


def _decode(record: dict[str, Any]) -> Any:
    return record["value"] if record.get("present") else _MISSING


def refused_reason(key: str) -> Optional[str]:
    """Why ``key`` can't be changed from advice, or None."""
    from hermes_cli.config_env_routing import is_env_setting_key
    lowered = key.strip().lower()
    if is_env_setting_key(key):
        return f"{key} is an environment setting; reversible changes cover config.yaml keys only."
    for prefix in _REFUSED_PREFIXES:
        if lowered == prefix or lowered.startswith(prefix + "."):
            return (f"{key} changes what the agent can do (tools, memory, plugins), not what it "
                    "costs; change it yourself with 'hermes config set'.")
    return None


def _exit(msg: str) -> None:
    print(msg, file=sys.stderr)
    sys.exit(1)


def cmd_config_propose(args) -> None:
    """``hermes config propose <key> <value> [--reason TEXT] [--yes]``."""
    from hermes_cli.config import _run_write_command, _usage_exit
    key, value = getattr(args, "key", None), getattr(args, "value", None)
    if not isinstance(key, str) or not key or not isinstance(value, str):
        _usage_exit("Usage: hermes config propose <key> <value> [--reason TEXT] [--yes]", [
            "hermes config propose agent.reasoning_effort low --reason 'most turns are short'",
            "hermes config propose auxiliary.compression.model google/gemini-3-flash --yes"],
            [f"Missing the new value for {key}."] if isinstance(key, str) and key else None)
        return
    _run_write_command(lambda: propose_change(
        key, value, reason=getattr(args, "reason", "") or "", apply=bool(getattr(args, "yes", False))))


def cmd_config_undo(args) -> None:
    """``hermes config undo [N]``."""
    from hermes_cli.config import _run_write_command
    _run_write_command(undo_change, getattr(args, "change_id", None))


def propose_change(key: str, value: str, *, reason: str = "", apply: bool = False) -> Optional[dict]:
    """Preview ``key = value``; with ``apply`` write it and record the prior state for undo."""
    from hermes_cli.config import _coerce_config_set_value, get_config_path, set_config_value
    if why := refused_reason(key):
        _exit(f"✗ Refused: {why}")
    config_path = get_config_path()
    before = _read_bytes(config_path)
    prior = _value_at(before, key)
    print("Proposed config change" + (f" ({reason})" if reason else ""))
    print(f"  {key}: {_show(key, prior)}  →  {_show(key, _coerce_config_set_value(key, value))}")
    print("  Affects: new sessions only; running sessions keep their current settings.")
    print("  Savings are an estimate, not a guarantee.")
    if not apply:
        print(f"Nothing changed. Apply with: hermes config propose {key} {value!r} --yes")
        return None
    set_config_value(key, value)
    after = _read_bytes(config_path)
    entries = _load_ledger()
    entry = {"id": max((e.get("id", 0) for e in entries), default=0) + 1, "key": key,
             "reason": reason, "applied_at": time.time(), "prior": _encode(prior),
             "applied": _encode(_value_at(after, key)),
             "before_b64": None if before is None else base64.b64encode(before).decode("ascii"),
             "after_sha256": _sha(after), "undone": False}
    entries.append(entry)
    _save_ledger(entries)
    print(f"Recorded change #{entry['id']}. Undo with: hermes config undo {entry['id']}")
    return entry


def _pick(entries: list[dict], change_id: Optional[int]) -> dict:
    pending = [e for e in entries if not e.get("undone")]
    if change_id is None:
        if not pending:
            _exit("✗ No applied change to undo.")
        return pending[-1]
    for e in entries:
        if e.get("id") == change_id:
            if e.get("undone"):
                _exit(f"✗ Change #{change_id} was already undone.")
            return e
    _exit(f"✗ No recorded change #{change_id}.")
    raise AssertionError  # unreachable: _exit raises SystemExit


def _restore_bytes(config_path: Path, before: Optional[bytes]) -> None:
    from hermes_cli.config_store import ConfigStore
    from utils.files import atomic_write_bytes
    if before is None:
        config_path.unlink(missing_ok=True)
    else:  # keeps the file's mode and owner
        atomic_write_bytes(config_path, before, tmp_prefix=".config_undo_", preserve_owner=True)
    ConfigStore.active().invalidate()


def _restore_key(config_path: Path, key: str, prior: Any) -> None:
    from hermes_cli.config import _set_nested, _unset_nested, _write_user_config, user_config_edit
    with user_config_edit(config_path) as user_config:
        if prior is _MISSING:
            _unset_nested(user_config, key)
        else:
            _set_nested(user_config, key, prior)
        _write_user_config(config_path, user_config)


def undo_change(change_id: Optional[int] = None) -> dict:
    """Restore the state recorded before change ``change_id`` (latest when None)."""
    from hermes_cli.config import get_config_path
    entries = _load_ledger()
    entry = _pick(entries, change_id)
    key, config_path = entry["key"], get_config_path()
    current = _read_bytes(config_path)
    now, applied = _value_at(current, key), _decode(entry["applied"])
    if json.dumps(now, sort_keys=True, default=str) != json.dumps(applied, sort_keys=True, default=str):
        _exit(f"✗ Refused: {key} changed since change #{entry['id']} was applied "
              f"(now {_show(key, now)}, applied {_show(key, applied)}). Nothing was restored.")
    prior = _decode(entry["prior"])
    if entry.get("after_sha256") is not None and _sha(current) == entry["after_sha256"]:
        b64 = entry.get("before_b64")
        _restore_bytes(config_path, None if b64 is None else base64.b64decode(b64))
        how = "config file restored byte-for-byte"
    else:
        _restore_key(config_path, key, prior)
        how = "other edits since then kept; only this key restored"
    entry["undone"] = True
    _save_ledger(entries)
    print(f"✓ Undid change #{entry['id']}: {key} back to {_show(key, prior)} ({how}).")
    return entry
