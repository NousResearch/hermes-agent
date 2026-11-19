#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Build the Hermes Model Catalog — a centralized JSON manifest of curated models.

This script reads the in-repo hardcoded curated lists (``OPENROUTER_MODELS``,
``_PROVIDER_MODELS``) and writes them to a JSON manifest that the
Hermes CLI fetches at runtime. Publishing the catalog through the docs site
lets maintainers update model lists without shipping a Hermes release.

OpenRouter and Nous Portal are read as the whole list. Every other provider's
block only adds picker rows to the list an install already ships (see
``hermes_cli.model_catalog.merge_remote_models``). ``model_metadata`` and
``context_lengths`` publish the built-in metadata and context-window tables
the same way: an install reads them only for a model it has no entry for.
``model_sets`` publishes the id sets that gate request handling, so a model
that fits an existing contract is driven correctly before its release ships.
``pricing`` publishes the bundled rate snapshots under the same rule.

The runtime fetcher falls back to the same in-repo hardcoded lists if the
manifest is unreachable, so this script is a convenience for keeping the
manifest in sync — not a source of truth.

Usage::

    python scripts/build_model_catalog.py

Output: ``apps/docs/public/api/model-catalog.json`` (served at
``/docs/api/model-catalog.json``) plus a byte-identical legacy copy at
``website/static/api/model-catalog.json`` — the raw fallback URL released
Hermes clients fetch, which a web redirect cannot repair.

Live URL (after ``deploy-site.yml`` runs on merge to main):
``https://hermes-assets.nousresearch.com/api/model-catalog.json``, a mirror of
``https://hermes-agent.nousresearch.com/docs/api/model-catalog.json``
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import fields
from datetime import datetime, timezone, UTC
from decimal import Decimal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Ensure HERMES_HOME is set for imports that touch it at module level.
os.environ.setdefault("HERMES_HOME", os.path.join(os.path.expanduser("~"), ".hermes"))

from agent.bedrock_adapter import _BEDROCK_OPENAI_MODEL_IDS_LOWER, BEDROCK_CONTEXT_LENGTHS
from agent.model_metadata import (
    _ANTHROPIC_FAST_MODE_MODELS,
    _CODEX_OAUTH_CONTEXT_FALLBACK,
    DEFAULT_CONTEXT_LENGTHS,
)
from agent.models_dev import _BUILTIN_MODEL_METADATA
from agent.reasoning_effort import GPT62_MODEL_IDS
from agent.usage_pricing import (
    _ANTHROPIC_FAST_MODE_PRICING,
    _OFFICIAL_DOCS_PRICING,
    _OPENAI_ULTRAFAST_PRICING,
)
from hermes_cli.model_catalog import MODEL_SETS, OWN_LIST_ROWS
from hermes_cli.models_catalog_static import _OPENAI_ULTRAFAST_MODELS
from hermes_cli.models_fast_regions import _FAST_REGION_MODELS
from hermes_cli.models import (
    OPENROUTER_MODELS,
    PREFERRED_SILENT_DEFAULT_MODEL,
    _PROVIDER_MODELS,
)

OUTPUT_PATHS = (
    # Served by the docs app at /docs/api/model-catalog.json.
    os.path.join(REPO_ROOT, "apps", "docs", "public", "api", "model-catalog.json"),
    # Legacy raw URL fetched by released clients
    # (hermes_cli.model_catalog.DEFAULT_CATALOG_FALLBACK_URLS): a web redirect
    # cannot repair a GitHub raw path, so the generator keeps this copy
    # byte-identical to the one above until a support policy retires it.
    os.path.join(REPO_ROOT, "website", "static", "api", "model-catalog.json"),
)
CATALOG_VERSION = 1

# The built-in constant behind each name in ``hermes_cli.model_catalog.MODEL_SETS``. A name there
# with no constant here (or the reverse) fails the build: the two tables are one registry.
_BUILTIN_MODEL_SETS = {
    "openai_gpt62_contract": GPT62_MODEL_IDS,
    "bedrock_openai_responses": _BEDROCK_OPENAI_MODEL_IDS_LOWER,
    "anthropic_fast_mode": _ANTHROPIC_FAST_MODE_MODELS,
    "openai_ultrafast": _OPENAI_ULTRAFAST_MODELS,
    "openai_fast_eu": _FAST_REGION_MODELS["eu.api.openai.com"] or frozenset(),
}


def _openrouter_entry(mid: str, desc: str) -> dict:
    entry: dict = {"id": mid, "description": desc}
    if mid == PREFERRED_SILENT_DEFAULT_MODEL:
        entry["description"] = desc or "default"
        entry["default"] = True
    return entry


def _nous_entry(mid: str) -> dict:
    entry: dict = {"id": mid}
    if mid == PREFERRED_SILENT_DEFAULT_MODEL:
        entry["default"] = True
    return entry


def _picker_entry(mid: str) -> dict:
    """``{"id": mid}``, plus ``requires`` naming each model set the id cannot be driven without."""
    bare = mid.lower().rsplit("/", 1)[-1]
    requires = [name for name, required in MODEL_SETS.items() if required and bare in _BUILTIN_MODEL_SETS[name]]
    return {"id": mid, "requires": requires} if requires else {"id": mid}


def _provider_blocks() -> dict:
    """One ``{"models": [{"id": ...}]}`` block per published built-in row, in table order."""
    return {
        provider: {"models": [_picker_entry(mid) for mid in _PROVIDER_MODELS[provider]]}
        for provider in _PROVIDER_MODELS
        if provider not in OWN_LIST_ROWS and _PROVIDER_MODELS[provider]
    }


def _model_sets() -> dict:
    if set(_BUILTIN_MODEL_SETS) != set(MODEL_SETS):
        raise SystemExit(f"model sets out of step: {sorted(set(_BUILTIN_MODEL_SETS) ^ set(MODEL_SETS))}")
    return {name: sorted(_BUILTIN_MODEL_SETS[name]) for name in MODEL_SETS}


def _model_metadata() -> dict:
    """``_BUILTIN_MODEL_METADATA`` as ``{models.dev provider id: {model id: entry}}``."""
    tables: dict = {}
    for (provider, model), entry in _BUILTIN_MODEL_METADATA.items():
        tables.setdefault(provider, {})[model] = entry
    return tables


def _pricing_entry(entry) -> dict:
    """A ``PricingEntry`` as JSON: its set fields under their own names, rates as decimal strings."""
    return {
        field.name: str(value) if isinstance(value, Decimal) else value
        for field in fields(entry)
        if field.name not in ("source", "fetched_at") and (value := getattr(entry, field.name)) is not None
    }


def _pricing() -> dict:
    official: dict = {}
    for (provider, model), entry in _OFFICIAL_DOCS_PRICING.items():
        official.setdefault(provider, {})[model] = _pricing_entry(entry)
    return {
        "official_docs": official,
        "anthropic_fast_mode": {m: _pricing_entry(e) for m, e in _ANTHROPIC_FAST_MODE_PRICING.items()},
        "openai_ultrafast": {m: _pricing_entry(e) for m, e in _OPENAI_ULTRAFAST_PRICING.items()},
    }


def build_catalog() -> dict:
    return {
        "version": CATALOG_VERSION,
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metadata": {
            "source": "hermes-agent repo",
            "docs": "https://hermes-agent.nousresearch.com/docs/reference/model-catalog",
        },
        "providers": {
            "openrouter": {
                "metadata": {
                    "display_name": "OpenRouter",
                    "note": (
                        "Descriptions drive picker badges. Live /api/v1/models "
                        "filters curated ids by tool-calling support and free pricing. "
                        'The entry labeled "default": true is the model Hermes '
                        "silently lands on when the user never picked one."
                    ),
                },
                "models": [
                    _openrouter_entry(mid, desc)
                    for mid, desc in OPENROUTER_MODELS
                ],
            },
            "nous": {
                "metadata": {
                    "display_name": "Nous Portal",
                    "note": (
                        'The entry labeled "default": true is the model Hermes '
                        "silently lands on when the user never picked one."
                    ),
                },
                "models": [
                    _nous_entry(mid)
                    for mid in _PROVIDER_MODELS.get("nous", [])
                ],
            },
            **_provider_blocks(),
        },
        # Read only for a model the install has no entry or row for.
        "model_sets": _model_sets(),
        "model_metadata": _model_metadata(),
        "context_lengths": {
            "default": dict(DEFAULT_CONTEXT_LENGTHS),
            "bedrock": dict(BEDROCK_CONTEXT_LENGTHS),
            "codex_oauth": dict(_CODEX_OAUTH_CONTEXT_FALLBACK),
        },
        "pricing": _pricing(),
    }


def main() -> int:
    catalog = build_catalog()
    # Serialize once: every published copy must be the same bytes.
    payload = json.dumps(catalog, indent=2) + "\n"
    for output_path in OUTPUT_PATHS:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
        print(f"Wrote {output_path}")
    for provider, block in catalog["providers"].items():
        print(f"  {provider}: {len(block['models'])} models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
