"""Build custom endpoints from a confirmed, HTTPS-only gateway catalog."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from hermes_cli.web_models import CustomEndpointUpdate

Protocol = Literal["openai-chat", "openai-responses", "anthropic-messages", "gemini-generate-content"]
# Requested wire -> catalog capability, Hermes transport, API root, display suffix.
_PROTOCOLS = {
    "openai-chat": ("openai", "chat_completions", "/v1", "Chat"),
    "openai-responses": ("openai-response", "codex_responses", "/v1", "Responses"),
    "anthropic-messages": ("anthropic", "anthropic_messages", "", "Messages"),
    "gemini-generate-content": ("gemini", "gemini_generate_content", "/v1beta", "Gemini"),
}


class ProviderImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(max_length=1024)
    api_key: SecretStr
    protocols: list[Protocol] = Field(min_length=1, max_length=4)


def validate_import(body: ProviderImport) -> None:
    """Validate again at the server boundary, before making any request."""
    try:
        url = urlsplit(body.base_url)
        _ = url.port
    except ValueError:
        raise HTTPException(400, "Invalid provider address") from None
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or re.search(r"[?#\\\s\x00-\x1f]|%2f|%5c", body.base_url, re.I)
            or body.base_url.endswith("/") or not body.base_url.isascii()
            or len(set(body.protocols)) != len(body.protocols)
            or not re.fullmatch(r"[a-zA-Z0-9._~-]{1,515}", body.api_key.get_secret_value())):
        raise HTTPException(400, "Invalid provider import")


def fetch_catalog(body: ProviderImport) -> list:
    """Only query models. A redirect must never relocate a credential or select a different root."""
    validate_import(body)
    headers = {"Authorization": f"Bearer {body.api_key.get_secret_value()}", "Accept-Encoding": "identity"}
    try:
        with httpx.stream("GET", body.base_url + "/v1/models", headers=headers,
                          timeout=10, follow_redirects=False) as response:
            response.raise_for_status()
            buf = bytearray()
            for chunk in response.iter_bytes():
                buf.extend(chunk)
                if len(buf) > 4 * 1024 * 1024:
                    raise HTTPException(502, "Model catalog too large")
            catalog = json.loads(buf)
    except (httpx.HTTPError, ValueError, RecursionError):
        raise HTTPException(502, "Could not read the model catalog") from None
    if not isinstance(catalog, dict) or not isinstance(catalog.get("data"), list):
        raise HTTPException(502, "Invalid model catalog")
    return catalog["data"]


def plan_import(body: ProviderImport, catalog: list) -> list[CustomEndpointUpdate]:
    """Only advertise explicitly supported surfaces. Never infer them from model names."""
    validate_import(body)
    host = urlsplit(body.base_url).netloc
    tag = hashlib.sha256(body.base_url.encode()).hexdigest()[:12]
    plans = []
    for protocol in body.protocols:
        capability, mode, suffix, label = _PROTOCOLS[protocol]
        ids = {}
        for item in catalog:
            if not isinstance(item, dict):
                continue
            model, types = item.get("id"), item.get("supported_endpoint_types")
            if not isinstance(types, list) or capability not in types:
                continue
            if isinstance(model, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._:/+-]{0,255}", model):
                if not any(part in ("", ".", "..") for part in model.split("/")):
                    ids[model] = None
        if ids:
            plans.append(CustomEndpointUpdate(
                id=f"gateway-{tag}-{label.lower()}", name=f"{host} ({label})",
                base_url=body.base_url + suffix, api_mode=mode, api_key=body.api_key.get_secret_value(),
                model=next(iter(ids)), models=list(ids), discover_models=False, make_default=False,
            ))
    if not plans:
        raise HTTPException(422, "No compatible model capabilities found")
    return plans
