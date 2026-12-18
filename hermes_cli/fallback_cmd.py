"""hermes fallback — manage the fallback provider chain (tried in order when the primary fails).

Subcommands: ``list`` (default), ``add`` (same picker as `hermes model`), ``remove``, ``clear``,
``check`` (readiness, in :mod:`hermes_cli.fallback_check`), ``heuristics``, ``resolve``.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional

from hermes_cli.fallback_check import cmd_fallback_check, print_dropped_entries
from hermes_cli.fallback_config import describe_dropped_fallback_entries, get_stored_fallback_rules

# Declarative fallback chain (stores raw rules, preserves inactive heuristics); always a fresh copy.
_read_chain = get_stored_fallback_rules


_MISSING_ACTIVE_PROVIDER = object()


def _identity(entry: dict[str, Any]):
    """BackendIdentity for a ``{provider, model, base_url?}`` entry."""
    from agent.backend_identity import BackendIdentity
    return BackendIdentity.build(provider=entry.get("provider"), model=entry.get("model"), base_url=entry.get("base_url"))


def _write_chain(config: dict[str, Any], chain: list[dict[str, Any]]) -> None:
    """Persist entries without ``_from_fallback_model`` to ``fallback_providers``.

    Preserves remaining legacy ``_from_fallback_model`` entries in ``fallback_model``
    (dropping ``fallback_model`` once none remain).
    """
    fp_entries: list[dict[str, Any]] = []
    fm_entries: list[dict[str, Any]] = []
    for entry in chain:
        copied = copy.deepcopy(entry)
        if copied.pop("_from_fallback_model", False):
            fm_entries.append(copied)
        else:
            fp_entries.append(copied)
    config["fallback_providers"] = fp_entries
    if fm_entries:
        config["fallback_model"] = fm_entries
    else:
        config.pop("fallback_model", None)


def _format_entry(entry: dict[str, Any]) -> str:
    """One-line human-readable rendering of a fallback entry."""
    base = entry.get("base_url")
    base_str = f"  [{base}]" if base else ""
    criteria_str = ""
    if entry.get("criteria_matched"):
        rank = f" #{entry.get('criteria_rank')}" if entry.get("criteria_rank") else ""
        criteria_str = f"  [heuristic: {entry['criteria_matched']}{rank}]"
    elif (
        entry.get("criteria")
        or entry.get("heuristic")
        or str(entry.get("model", "")).startswith(("auto:", "heuristic:", "criteria:"))
    ):
        try:
            from hermes_cli.fallback_heuristics import parse_fallback_criteria
            desc = parse_fallback_criteria(entry).describe()
        except (ValueError, TypeError, KeyError):
            desc = "heuristic rule"
        criteria_str = f"  [heuristic: {desc}]"
    reasoning_str = ""
    effort = entry.get("reasoning_effort")
    if effort is not None and str(effort).strip().lower() != "default":
        reasoning_str = f"  [thinking: {effort}]"
    model_name = entry.get("model")
    if not model_name or str(model_name).startswith(("auto:", "heuristic:", "criteria:")):
        model_name = "auto"
    provider_label = entry.get("provider")
    if not provider_label and entry.get("providers"):
        raw_p = entry["providers"]
        provider_label = ",".join(str(p) for p in raw_p) if isinstance(raw_p, list) else str(raw_p)
    return f"{model_name}  (via {provider_label or '?'}){criteria_str}{reasoning_str}{base_str}"


def _extract_fallback_from_model_cfg(model_cfg: Any) -> Optional[dict[str, Any]]:
    """Pull the ``{provider, model, base_url?, api_mode?}`` dict from a ``config["model"]`` snapshot."""
    if not isinstance(model_cfg, dict):
        return None
    provider = (model_cfg.get("provider") or "").strip()
    model = (model_cfg.get("default") or model_cfg.get("model") or "").strip()  # the picker writes ``model.default``
    if not provider or not model:
        return None
    entry: dict[str, Any] = {"provider": provider, "model": model}
    entry.update({key: value for key in ("base_url", "api_mode") if (value := (model_cfg.get(key) or "").strip())})
    return entry


def _snapshot_auth_active_provider() -> Any:
    """Return the current ``active_provider`` in auth.json."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        return store.get("active_provider", _MISSING_ACTIVE_PROVIDER)


def _restore_auth_active_provider(value: Any) -> None:
    """Write back a previously snapshotted ``active_provider`` value."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        if value is _MISSING_ACTIVE_PROVIDER:
            store.pop("active_provider", None)
        else:
            store["active_provider"] = value
        _save_auth_store(store)


def _restore_model_cfg(model_before: Any) -> None:
    """Restore ``config["model"]`` to a previously-captured snapshot."""
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg.pop("model", None)
    if model_before is not None:
        cfg["model"] = copy.deepcopy(model_before)
    save_config(cfg)


def _restore_primary_route(model_before: Any, active_provider_before: Any) -> None:
    """Attempt both halves of temporary picker-route restoration."""
    errors: list[BaseException] = []
    try:
        _restore_model_cfg(model_before)
    except BaseException as exc:
        errors.append(exc)
    try:
        _restore_auth_active_provider(active_provider_before)
    except BaseException as exc:
        errors.append(exc)
    if errors:
        details = "; ".join(str(exc) for exc in errors)
        raise RuntimeError(f"Could not fully restore the primary route: {details}") from errors[0]


def _entries(n: int) -> str:
    return f"{n} {'entry' if n == 1 else 'entries'}"


def _print_chain(heading: str, chain: list[dict[str, Any]]) -> None:
    print(f"  {heading} ({_entries(len(chain))}):")
    print("".join(f"    {i}. {_format_entry(entry)}\n" for i, entry in enumerate(chain, 1)))


def _load_chain(empty_message: str):
    """Load config + chain; print ``empty_message`` block and return ``(config, None)`` when empty.

    Declared-but-unusable entries get the dropped-entry diagnostic instead of
    ``empty_message``: 'nothing declared' and 'declared but 0 usable' are different states."""
    from hermes_cli.config import load_config
    config = load_config()
    chain = _read_chain(config)
    if not chain:
        if dropped := describe_dropped_fallback_entries(config):
            print_dropped_entries(dropped, 0)
        else:
            print(f"\n{empty_message}\n")
    return config, chain or None


def _describe_primary(config: dict[str, Any]) -> Optional[str]:
    """One-line description of the primary model for display purposes."""
    model_cfg = config.get("model")
    if isinstance(model_cfg, dict):
        provider = (model_cfg.get("provider") or "?").strip() or "?"
        model = (model_cfg.get("default") or model_cfg.get("model") or "?").strip() or "?"
        return f"{model}  (via {provider})"
    return model_cfg.strip() or None if isinstance(model_cfg, str) else None


def cmd_fallback_list(args) -> None:
    """Print the current fallback chain."""
    config, chain = _load_chain("  No fallback providers configured.")
    if chain is None:
        print("  Add one with:  hermes fallback add\n")
        return
    print()
    if primary := _describe_primary(config):
        print(f"  Primary:    {primary}")
    from hermes_cli.fallback_config import is_fallback_heuristics_enabled
    heuristics_status = "enabled" if is_fallback_heuristics_enabled(config) else "disabled (default)"
    print(f"  Heuristics: {heuristics_status}\n")
    _print_chain("Fallback chain", chain)
    if dropped := describe_dropped_fallback_entries(config):
        print_dropped_entries(dropped, len(chain))
    print("  Tried in order when the primary fails (rate-limit, 5xx, connection errors).")
    print("  Docs: https://hermes-agent.nousresearch.com/docs/user-guide/features/fallback-providers\n")


def cmd_fallback_add(args) -> None:
    """Launch the same picker as `hermes model`, then append the selection to the chain."""
    from hermes_cli.main import _require_tty, select_provider_and_model
    from hermes_cli.config import load_config, save_config
    _require_tty("fallback add")

    # Snapshot BEFORE the picker runs; both route stores must be restored on every exit path.
    model_before = copy.deepcopy(load_config().get("model"))
    active_provider_before = _snapshot_auth_active_provider()
    print("\n  Adding a fallback provider.  The picker below is the same one used by\n"
          "  `hermes model` — select the provider + model you want as a fallback.\n")

    try:
        select_provider_and_model(args=args)
        after_cfg = load_config()
        model_after = after_cfg.get("model")
        new_entry = _extract_fallback_from_model_cfg(model_after)
    except BaseException as picker_error:
        try:
            _restore_primary_route(model_before, active_provider_before)
        except Exception as restore_error:
            picker_error.add_note(
                "Could not fully restore the primary route after fallback "
                f"selection failed: {restore_error}"
            )
        raise

    # From here onward no identity/import/append failure can strand the temporary picker route.
    _restore_primary_route(model_before, active_provider_before)

    if not new_entry:
        print("\n  No fallback added.")
        return

    from agent.backend_identity import same_deployment
    new_ident = _identity(new_entry)
    primary_entry = _extract_fallback_from_model_cfg(model_before)
    if primary_entry and same_deployment(_identity(primary_entry), new_ident):
        print(f"\n  Selected model matches the current primary ({_format_entry(new_entry)}).")
        print("  A provider cannot be a fallback for itself — no change.")
        return

    # Reload after primary restoration; picker-created providers/credentials remain.
    final_cfg = load_config()
    chain = _read_chain(final_cfg)
    if any(same_deployment(_identity(existing), new_ident) for existing in chain):
        print(f"\n  {_format_entry(new_entry)} is already in the fallback chain — skipped.")
        return
    chain.append(new_entry)
    _write_chain(final_cfg, chain)
    save_config(final_cfg)
    print(f"\n  Added fallback: {_format_entry(new_entry)}")
    print(f"  Chain is now {_entries(len(chain))} long.\n")
    print("  Run `hermes fallback list` to view, or `hermes fallback remove` to delete.")


def cmd_fallback_remove(args) -> None:
    """Pick an entry from the chain and remove it."""
    from hermes_cli.config import save_config
    config, chain = _load_chain("  No fallback providers configured — nothing to remove.")
    if chain is None:
        return

    # The curses menu owns its own non-TTY guard and numbered fallback; -1 means cancelled.
    from hermes_cli.setup import _curses_prompt_choice
    idx = _curses_prompt_choice("Select a fallback to remove:", [_format_entry(e) for e in chain] + ["Cancel"], 0)
    if idx is None or idx < 0 or idx >= len(chain):
        print("\n  Cancelled — no change.")
        return
    removed = chain.pop(idx)
    _write_chain(config, chain)
    save_config(config)
    print(f"\n  Removed fallback: {_format_entry(removed)}")
    print(f"  Chain is now {_entries(len(chain))} long.\n" if chain else "  Fallback chain is now empty.\n")


def cmd_fallback_clear(args) -> None:
    """Remove all fallback entries (with confirmation)."""
    from hermes_cli.config import save_config
    config, chain = _load_chain("  No fallback providers configured — nothing to clear.")
    if chain is None:
        return
    print()
    _print_chain("Current fallback chain", chain)
    try:
        resp = input("  Clear all entries? [y/N]: ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\n  Cancelled.")
        return
    if resp not in {"y", "yes"}:
        print("  Cancelled — no change.")
        return
    _write_chain(config, [])
    config.pop("fallback_model", None)
    save_config(config)
    print("\n  Fallback chain cleared.\n")


def cmd_fallback_heuristics(args) -> None:
    """Turn fallback heuristics on or off, or display current status."""
    from hermes_cli.config import load_config, save_config
    from hermes_cli.fallback_config import is_fallback_heuristics_enabled

    action = getattr(args, "heuristics_action", None)
    if action is None:
        rem = getattr(args, "args", None)
        if rem and len(rem) > 0:
            action = rem[0]

    action_norm = str(action or "").strip().lower()
    cfg = load_config()

    if action_norm in ("on", "enable", "true", "1"):
        cfg["fallback_heuristics"] = True
        save_config(cfg)
        print("\n  Fallback heuristics: ENABLED")
        print("  Dynamic heuristics in fallback_providers will now resolve on failure.\n")
        return

    if action_norm in ("off", "disable", "false", "0"):
        cfg["fallback_heuristics"] = False
        save_config(cfg)
        print("\n  Fallback heuristics: DISABLED (default)")
        print("  Only explicit static fallback models will be used.\n")
        return

    current = is_fallback_heuristics_enabled(cfg)
    status_str = "ENABLED" if current else "DISABLED (default)"
    print(f"\n  Fallback heuristics: {status_str}")
    print("  To enable:   hermes fallback heuristics on")
    print("  To disable:  hermes fallback heuristics off\n")


def _build_resolve_rule_from_args(args) -> Optional[dict[str, Any]]:
    """Build an ad-hoc heuristic rule dict from CLI flags, or None when no criteria flags were passed."""
    flag_map = (
        ("provider", "provider"),
        ("providers", "providers"),
        ("exclude_providers", "exclude_providers"),
        ("exclude_models", "exclude_models"),
        ("sort_by", "sort_by"),
        ("min_context", "min_context"),
        ("max_context", "max_context"),
        ("min_params", "min_params"),
        ("max_params", "max_params"),
        ("max_cost", "max_cost"),
        ("vendor", "vendor"),
        ("name_filter", "filter"),
        ("max_candidates", "max_candidates"),
    )
    criteria: dict[str, Any] = {}
    for attr, key in flag_map:
        val = getattr(args, attr, None)
        if val is not None:
            criteria[key] = val
    for attr, key in (
        ("free_only", "free_only"),
        ("paid_only", "paid_only"),
        ("exclude_primary_provider", "exclude_primary_provider"),
    ):
        if getattr(args, attr, False):
            criteria[key] = True
    one_per = getattr(args, "one_per_provider", None)
    if one_per is not None:
        criteria["one_per_provider"] = bool(one_per)
    require_tools = getattr(args, "require_tools", None)
    if require_tools is not None:
        criteria["require_tools"] = bool(require_tools)
    heuristic = getattr(args, "criteria", None)
    if not criteria and not heuristic:
        return None
    rule: dict[str, Any] = {}
    if heuristic:
        rule["heuristic"] = heuristic
    if criteria:
        rule["criteria"] = criteria
    return rule


def _resolve_preview_candidates(args, config: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Resolve either an ad-hoc CLI heuristic rule or the configured fallback chain (preview)."""
    from hermes_cli.fallback_config import _primary_route_from_config, get_fallback_chain
    from hermes_cli.fallback_heuristics import parse_fallback_criteria, resolve_fallback_entry

    rule = _build_resolve_rule_from_args(args)
    if rule is None:
        preview_cfg = dict(config)
        preview_cfg["fallback_heuristics"] = True
        return get_fallback_chain(preview_cfg), "configured fallback chain (heuristics preview)"

    primary_provider, primary_model = _primary_route_from_config(config)
    if primary_provider and primary_model:
        rule["_exclude_routes"] = [(primary_provider, primary_model)]
    if primary_provider:
        crit_block = dict(rule.get("criteria") or {})
        crit_block.setdefault("current_provider", primary_provider)
        rule["criteria"] = crit_block
    desc = parse_fallback_criteria(rule).describe()
    resolved = resolve_fallback_entry(
        rule,
        force_refresh=bool(getattr(args, "refresh", False)),
        config=config,
    )
    return resolved, desc


def cmd_fallback_resolve(args) -> None:
    """Dry-run heuristic model fallback resolution without making any LLM inference calls."""
    from hermes_cli.config import load_config

    config = load_config()
    candidates, description = _resolve_preview_candidates(args, config)
    if getattr(args, "json_output", False):
        print(json.dumps({"criteria": description, "candidates": candidates}, indent=2))
        return
    print(f"\n  Heuristic preview ({description}):")
    if not candidates:
        print("    No matching candidates found.\n")
        return
    for idx, entry in enumerate(candidates, 1):
        print(f"    {idx}. {_format_entry(entry)}")
    print()


def cmd_fallback(args) -> None:
    """Top-level dispatcher for ``hermes fallback [subcommand]``."""
    sub = getattr(args, "fallback_command", None)
    handler = _SUBCOMMANDS.get(sub)
    if handler is None:
        print(f"Unknown fallback subcommand: {sub}")
        print("Use one of: list, add, remove, clear, check, heuristics, resolve")
        raise SystemExit(2)
    handler(args)


_SUBCOMMANDS = {
    **dict.fromkeys((None, "", "list", "ls"), cmd_fallback_list), "add": cmd_fallback_add,
    **dict.fromkeys(("remove", "rm"), cmd_fallback_remove), "clear": cmd_fallback_clear,
    "check": cmd_fallback_check,
    **dict.fromkeys(("heuristics", "heuristic"), cmd_fallback_heuristics),
    "resolve": cmd_fallback_resolve,
}
