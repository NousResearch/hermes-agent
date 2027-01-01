"""models-metadata plugin: the grammar-aware oracle for a /models response, as a tool.

A listing item may carry ``describedby`` (OCI content descriptors). The descriptor's mediaType
says what it points at: an Arazzo profile or a facts document. This plugin validates a facts
document or a listing item against the models-metadata grammar and returns warnings only: a key
outside the spec is reported, the document is returned unchanged, and nothing raises.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .catalog import live_catalog, validate_live_model
from .oracle import Grammar

_GRAMMAR_PATH = Path(__file__).with_name("grammar.v0.paths.tsv")
_GRAMMAR = Grammar.load(str(_GRAMMAR_PATH))

MODELS_METADATA_SCHEMA = {
    "name": "models_metadata",
    "description": (
        "Live model catalogs and validate /models route metadata. live_models and validate_model "
        "ask the provider's own /models API (through Hermes' provider definitions, or {base_url}/models "
        "for any endpoint) and cache the listing for 24 hours under $HERMES_HOME/models-metadata/live-models; "
        "the same 24-hour cache is wired into /model so provider listings and listing metadata (context "
        "window, modality, capabilities) reach model selection without calling this tool. "
        "validate_facts / validate_listing check a document against the models-metadata grammar "
        "(the extension a describedby descriptor points at); warnings only, never raises."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["validate_facts", "validate_listing", "grammar", "capture_check", "live_models", "validate_model"],
                "description": "live_models: list a provider's models from its /models API (24h cache; args provider or base_url, force). validate_model: check a model id against that live listing (args provider or base_url, model, force). validate_facts: one facts document. validate_listing: one listing item (only describedby is checked). grammar: the sections and members the grammar knows. capture_check: check a per-provider capture against a candidate route (provider/base_url/model pairing, credentials_required, exhausted quota windows) and return pre-emption findings.",
            },
            "document": {"type": "string", "description": "The JSON document (or listing item) to check."},
            "route": {"type": "string", "description": "For action=capture_check: JSON object {provider, base_url, model, credentials_present} — the host's resolved route to check the capture against."},
            "now": {"type": "string", "description": "For action=capture_check: ISO date-time the capture is evaluated at (default: the capture's as_of)."},
            "path": {"type": "string", "description": "A file holding the document, used when document is absent."},
            "section": {"type": "string", "description": "For action=grammar: list only this section's paths."},
            "provider": {"type": "string", "description": "For live_models / validate_model: provider id (Hermes slug or alias)."},
            "base_url": {"type": "string", "description": "For live_models / validate_model: endpoint override (any OpenAI-compatible or Anthropic-compatible base URL; not limited to hardcoded providers)."},
            "model": {"type": "string", "description": "For validate_model: the model id to look for in the live listing."},
            "force": {"type": "boolean", "description": "For live_models / validate_model: ignore the 24h cache and query the provider now."},
        },
        "required": ["action"],
    },
}


def _load(args: dict[str, Any]) -> Any:
    if isinstance(args.get("document"), str) and args["document"].strip():
        return json.loads(args["document"])
    if isinstance(args.get("path"), str) and args["path"].strip():
        return json.loads(Path(args["path"]).read_text(encoding="utf-8"))
    raise ValueError("pass document (JSON text) or path (a file)")


def _handle(args: dict[str, Any], **_: Any) -> str:
    action = args.get("action")
    if action == "grammar":
        section = args.get("section") or ""
        paths = sorted(path for path in _GRAMMAR.paths if path.startswith(section))
        return json.dumps({"count": len(paths), "paths": paths}, indent=1)
    if action == "live_models":
        return json.dumps(
            live_catalog(
                args.get("provider") or None,
                args.get("base_url") or None,
                force=bool(args.get("force")),
            ),
            indent=1,
        )
    if action == "validate_model":
        return json.dumps(
            validate_live_model(
                str(args.get("model") or ""),
                args.get("provider") or None,
                args.get("base_url") or None,
                force=bool(args.get("force")),
            ),
            indent=1,
        )
    if not isinstance(args.get("document"), str) and not isinstance(args.get("path"), str):
        return json.dumps(
            {"warnings": [{"path": "(action)", "message": f"unknown or incomplete action: {action!r}"}],
             "warning_count": 1},
            indent=1,
        )
    document = _load(args)
    if action == "capture_check":
        route = json.loads(args["route"]) if isinstance(args.get("route"), str) and args["route"].strip() else {}
        findings = _GRAMMAR.check_capture(document, route, now=args.get("now") or None)
        warnings = _GRAMMAR.check(document)
        return json.dumps(
            {"findings": findings, "finding_count": len(findings), "warnings": warnings, "warning_count": len(warnings)},
            indent=1)
    if action == "validate_listing":
        data = document.get("data") if isinstance(document, dict) else None
        items = data if isinstance(data, list) else [document]
        warnings = [warning for item in items for warning in _GRAMMAR.check_listing_item(item)]
    else:
        warnings = _GRAMMAR.check(document)
    return json.dumps({"warnings": warnings, "warning_count": len(warnings)}, indent=1)


def register(ctx) -> None:
    ctx.register_tool(
        name="models_metadata",
        toolset="models_metadata",
        schema=MODELS_METADATA_SCHEMA,
        handler=_handle,
        description="Live /models API model lists (24h cache) and models-metadata grammar validation (warnings only).",
    )
    # Registering the tool alone left /model unaware of the catalog: make the same 24h /models
    # cache the picker's catalog source and interpret each item's metadata for context and
    # capabilities. Idempotent and fail-open; a failed install leaves Hermes untouched.
    try:
        from .wire import install as _install_wiring

        _install_wiring()
    except Exception:  # health: allow BLE001 -- an install failure leaves Hermes untouched; the tool still registers
        return
