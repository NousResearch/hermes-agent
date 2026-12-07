"""Warnings for context lengths resolved without verified endpoint metadata."""

import logging

from agent import model_metadata_http
from agent.context_default_record import mark_context_defaulted

logger = logging.getLogger("agent.model_metadata")
_FALLBACK_WARNED: set = set()


@model_metadata_http.offline_skip(lambda *_args: mark_context_defaulted())
def _warn_context_length_fallback(model: str, base_url: str, fallback_context: int) -> None:
    """Warn once when detection failed and the hard default is used."""
    mark_context_defaulted()
    key = (model, base_url or "")
    if key not in _FALLBACK_WARNED:
        _FALLBACK_WARNED.add(key)
        logger.warning(
            "Could not determine context length for model %r (base_url=%s) — falling back to %s tokens. "
            "Set model.context_length in config.yaml to override.",
            model, base_url or "default", f"{fallback_context:,}",
        )


@model_metadata_http.offline_skip(lambda model, base_url, *_args: mark_context_defaulted())
def _warn_catalog_context_length_fallback(model: str, base_url: str, context_length: int, catalog_key: str) -> None:
    """Warn when an endpoint's context could not be probed and a catalog guess is used."""
    mark_context_defaulted()
    key = (model, base_url or "")
    if key not in _FALLBACK_WARNED:
        _FALLBACK_WARNED.add(key)
        logger.warning(
            "Could not verify context length for model %r at %s — using the hardcoded catalog value "
            "%s tokens (matched %r); this may not reflect the endpoint's actual context window. "
            "Set model.context_length in config.yaml to override.",
            model, base_url or "default", f"{context_length:,}", catalog_key,
        )
