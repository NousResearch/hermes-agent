"""Model shorthand on cron jobs: the names ``/model`` accepts work for ``--model`` and ``cron.model``.

Two kinds of name, resolved at two times:

- An entry of the user's alias table (``model_aliases:`` / ``model.aliases``) stays on the job by NAME
  and expands on every run (``alias_request``). Its model, endpoint and key are one route: copying the
  endpoint onto the job would lose the key, or pair the endpoint with another provider's.
- A built-in short name (``kimi``, ``sonnet``) expands when the job is saved (``expand_short_name``), where
  the user can still answer an ambiguous one. A run never consults the catalog.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _text(section: Any, key: str) -> str:
    return str(section.get(key) or "").strip() if isinstance(section, dict) else ""


def alias_request(job: dict[str, Any], cfg: Any) -> Optional[dict[str, Any]]:
    """``resolve_runtime_provider`` kwargs of the alias this job's model (its own, else ``cron.model``, else
    the main model) names, or None when it names none. A provider written beside that model wins: then only the alias's
    model name is used (``requested`` absent), never its endpoint, which must not get that provider's key."""
    cron = cfg.get("cron") if isinstance(cfg, dict) else None
    name = _text(job, "model") or _text(cron, "model")
    if not name:
        from hermes_cli.model_switch_providers import default_alias_request
        routed = _text(job, "provider") or _text(job, "base_url") or _text(cron, "model_provider")
        return None if routed else default_alias_request(cfg)
    from hermes_cli.model_switch import _load_direct_aliases, direct_alias_runtime_request
    alias = _load_direct_aliases(cfg).get(name.lower()) if isinstance(cfg, dict) else None
    if alias is None or not alias.model:
        return None
    if _text(job, "provider") or _text(job, "base_url") or (
            not _text(job, "model") and _text(cron, "model_provider")):
        return {"target_model": alias.model}
    provider, key = direct_alias_runtime_request(alias)
    return {"requested": provider, "target_model": alias.model,
            "explicit_base_url": alias.base_url or None, "explicit_api_key": key}


def expand_short_name(model: Optional[str], provider: Optional[str]) -> Optional[str]:
    """The catalog model a built-in short name means on the provider the job runs on, else *model*.
    ``ValueError`` listing the candidates when it means several. An alias-table entry keeps its name."""
    from hermes_cli.auth import resolve_provider
    from hermes_cli.config import load_config
    from hermes_cli.model_switch import MODEL_ALIASES, AmbiguousAliasError, resolve_alias
    from hermes_cli.model_switch_providers import user_alias_table
    name = (model or "").strip().lower()
    if name not in MODEL_ALIASES:
        return model
    cfg = load_config()
    if name in user_alias_table(cfg):
        return model
    provider = provider or _text(cfg.get("cron"), "model_provider") or _text(cfg.get("model"), "provider") or "auto"
    try:
        hit = resolve_alias(name, resolve_provider() if provider.lower() == "auto" else provider)
    except AmbiguousAliasError as err:
        shown = "\n".join(f"  {m}" for m in err.candidates[:10])
        raise ValueError(
            f"'{model}' matches {len(err.candidates)} models on {err.provider}, so the job was not saved. "
            f"Use one of the exact names:\n{shown}") from err
    except Exception:  # health: allow BLE001 -- an unreachable catalog must not block saving a job
        logger.debug("cron: short model name %r not expanded", model, exc_info=True)
        return model
    return hit[1] if hit else model
