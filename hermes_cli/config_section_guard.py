"""Guards for ``hermes config set``/``unset``: a single-segment key overwriting a whole config
section, and a write to a key the managed layer or Remote Config pins.

Split out of :mod:`hermes_cli.config` (code-health size ratchet).
"""

from __future__ import annotations

import sys
from typing import Any, Dict

from hermes_cli.config_backend import ConfigLockedError
from hermes_cli.config_store import check_key_write_locks
from hermes_constants import get_hermes_home

# Where ``_normalize_root_model_keys`` moves a non-empty value on every load and save.
_MOVED_MODEL_KEYS = {
    "provider": "model.provider", "base_url": "model.base_url", "context_length": "model.context_length",
    "api_base": "model.base_url", "model.api_base": "model.base_url",
    "model.model": "model.default", "model.name": "model.default"}


def _exit_if_key_managed(key: str, action: str) -> None:
    """A key pinned by the managed layer cannot be set/unset (the next load would reinstate it):
    hard-reject and name the source. Distinct from ``is_managed()``; env-shaped keys route to the
    .env writers, which carry their own guard. Callers that rewrite the key before writing
    (``display.platforms`` redirect, bare ``model``) call it again with the key that is written."""
    try:
        if action == "unset":
            check_key_write_locks(get_hermes_home(), unsets=(key,))
        else:
            check_key_write_locks(get_hermes_home(), sets=(key,))
    except ConfigLockedError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)


def _exit_if_moved_key_managed(key: str, value: Any, user_config: dict[str, Any]) -> None:
    """``config set`` of a key that load and save move to another key: refuse it when that key is
    pinned. An empty model value is never moved, so clearing the old spelling stays allowed."""
    key = key.strip().lower()
    if key == "max_turns":  # ``_normalize_max_turns_config`` moves every value, 0 and null included
        _exit_if_key_managed("agent.max_turns", "set")
    if key in ("model.default", "model.model", "model.name") and isinstance(value, dict):
        # The mapping is flattened: its provider fills an unset or "auto" ``model.provider``, and
        # only its model id moves on to ``model.default``.
        section = user_config.get("model")
        own_provider = section.get("provider") if isinstance(section, dict) else None
        if str(value.get("provider") or "").strip() and str(own_provider or "").strip() in ("", "auto"):
            _exit_if_key_managed("model.provider", "set")
        value = str(value.get("model") or value.get("default") or "").strip()
    moved_to = _MOVED_MODEL_KEYS.get(key)
    if moved_to and value:
        _exit_if_key_managed(moved_to, "set")


def _guard_section_overwrite(key: str, value: Any, user_config: dict[str, Any], force: bool) -> str:
    """Refuse (or with ``force`` allow) a single-segment key overwriting a mapping with a scalar.
    Bare ``model`` is a documented shorthand — redirected to ``model.default`` so siblings survive;
    a list (or a mapping over an existing section) under it is refused without ``force``.
    Returns the (possibly redirected) key."""
    from hermes_cli.config import _exit_invalid
    existing = user_config.get(key)
    kind = "mapping" if isinstance(value, dict) else "list"
    # Containers under the model-id shorthand have no reader slot (#131435).
    if key == "model" and not force and (
            isinstance(value, list) or (isinstance(value, dict) and isinstance(existing, dict))):
        _exit_invalid(
            f"✗ Cannot set 'model' to a {kind} — "
            "the bare 'model' shorthand takes a model id, and a container value has no "
            "slot there.\n"
            "  Set the section's keys individually instead:\n"
            "    hermes config set model.provider <provider>\n"
            "    hermes config set model.default <model-id>\n"
            "  Or replace the whole section deliberately:\n"
            "    hermes config set --force model '{provider: <provider>, default: <model-id>}'")
    # A bare model id is read as ``model.default``, whether or not a section exists to redirect into.
    if key == "model" and not isinstance(value, (dict, list)):
        _exit_if_key_managed("model.default", "set")
    if "." in key or not isinstance(existing, dict):
        return key
    if key == "model":
        if force:
            what = f"the given {kind}" if isinstance(value, (dict, list)) else "a scalar"
            print(
                f"⚠ Replacing entire 'model' section with {what} "
                f"(discarding {len(existing)} existing sub-key(s))")
            return key
        print(
            f"✓ Redirecting bare 'model' to 'model.default' "
            f"(preserving {len(existing)} existing model sub-key(s))")
        return "model.default"
    if force:
        return key
    sub = [k for k in existing if isinstance(k, str)]
    err = [
        f"✗ Cannot set '{key}' to a scalar — '{key}' is a "
        f"configuration section with {len(sub)} sub-key(s)."]
    if sub:
        err.append(f"  Sub-keys: {', '.join(sub[:8])}")
        if len(sub) > 8:
            err.append(f"  ... and {len(sub) - 8} more")
    err += [
        "  Use a dotted path to set a specific leaf key:",
        f"    hermes config set {key}.<sub-key> <value>",
        "  Or use --force to replace the entire section:",
        f"    hermes config set --force {key} {value!r}"]
    print("\n".join(err), file=sys.stderr)
    sys.exit(1)
