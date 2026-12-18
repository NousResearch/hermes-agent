"""``hermes chat --worker ROUTE [--dry-run]``: one new chat whose planner is the chat's model and whose
subagents all run on one configured route (a ``model_aliases`` name).

The plan is read from the profile's config without changing it: the planner is ``-m`` (else the profile
default), the worker is the named route. A missing route stops the launch before any chat exists; the
gateway refuses it too (``session.create worker=``), so no client can fall back to another route.
"""
from __future__ import annotations

import sys
from typing import Any


def _route_line(model: str, provider: str, base_url: str) -> str:
    from agent.model_metadata import is_local_endpoint
    cost = "local (this machine or your network)" if base_url and is_local_endpoint(base_url) else "cloud (metered)"
    where = f" at {base_url}" if base_url else ""
    return f"{model} via {provider or 'auto'}{where} - {cost}"


def pairing_plan(args: Any, config: dict) -> list[str]:
    """The paired chat's plan as display lines; raises ``SystemExit(2)`` when the worker route is missing."""
    from hermes_cli.model_switch import _load_direct_aliases
    aliases = {key.lower(): alias for key, alias in _load_direct_aliases(config).items()}
    name = str(getattr(args, "worker", "") or "").strip()
    worker = aliases.get(name.lower())
    if worker is None or not worker.model:
        configured = ", ".join(sorted(aliases)) or "none"
        print(f"Error: no configured route named {name!r} in model_aliases (configured: {configured}).\n"
              "  No chat was created and nothing was routed elsewhere. Add the route under model_aliases "
              "in config.yaml, or pick a configured one.", file=sys.stderr)
        raise SystemExit(2)
    raw_model = config.get("model")
    model_cfg: dict = raw_model if isinstance(raw_model, dict) else {}
    planner = getattr(args, "model", None) or model_cfg.get("default") or model_cfg.get("model") or "?"
    planner_provider, planner_url = getattr(args, "provider", None) or model_cfg.get("provider") or "", ""
    if (alias := aliases.get(str(planner).lower())) is not None and alias.model:
        planner, planner_provider, planner_url = alias.model, alias.provider, alias.base_url
    elif not getattr(args, "model", None):
        planner_url = str(model_cfg.get("base_url") or "")
    return [
        "Paired chat plan (nothing is saved to your profile):",
        f"  Planner: {_route_line(str(planner), str(planner_provider), planner_url)}",
        f"  Worker ({name}): {_route_line(worker.model, worker.provider, worker.base_url)}",
        "  Your first prompt goes to the planner. Subagents it starts run on the worker only;",
        "  if the worker is unreachable those tasks fail instead of moving to another route.",
        "  /new and later chats use the profile's own delegation settings again.",
    ]


def apply_worker_pairing(args: Any) -> None:
    """Print the plan; ``--dry-run`` exits after it without creating a chat."""
    dry_run = bool(getattr(args, "worker_dry_run", False))
    if getattr(args, "worker", None) is None:
        if dry_run:
            print("Error: --dry-run previews a paired chat; use it with --worker ROUTE.", file=sys.stderr)
            raise SystemExit(2)
        return
    from hermes_cli.config import load_config_readonly
    plan = pairing_plan(args, load_config_readonly() or {})
    print("\n".join(plan), file=sys.stdout if dry_run else sys.stderr)
    if dry_run:
        print("Dry run: no chat was created.")
        raise SystemExit(0)
