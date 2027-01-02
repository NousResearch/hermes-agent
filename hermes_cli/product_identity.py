"""Configurable product identity for white-label Hermes deployments.

Defaults preserve upstream Hermes behavior exactly. A deployment (or a
distribution) can override the customer-visible identity through the
``branding`` section of ``config.yaml`` or environment variables:

    branding:
      name: "Acme Assistant"
      short_name: "Acme"
      company: "Acme Labs"
      website: "https://acme.example"
      slug: "acme"
      user_agent_prefix: "Acme"
      bridge_name: "Acme"
      reply_prefix: "Acme\\n"
      client_tag: "acme-client"
      approval_header: "Acme needs your OK to continue"
      goal_notices:
        resume_hint: "continue it from the Work tab"

Environment variables win over config so containers and managed deployments
can brand a read-only image without editing the profile volume:
``HERMES_PRODUCT_NAME``, ``HERMES_PRODUCT_SHORT_NAME``,
``HERMES_PRODUCT_COMPANY``, ``HERMES_PRODUCT_WEBSITE``,
``HERMES_PRODUCT_SLUG``, ``HERMES_PRODUCT_UA_PREFIX``,
``HERMES_BRIDGE_NAME``, ``HERMES_REPLY_PREFIX``,
``HERMES_CLIENT_TAG``, ``HERMES_APPROVAL_HEADER``.
"""

from __future__ import annotations

import os
from typing import Any, Mapping

DEFAULT_NAME = "Hermes Agent"
DEFAULT_SHORT_NAME = "Hermes"
DEFAULT_COMPANY = "Nous Research"
DEFAULT_WEBSITE = "https://hermes-agent.nousresearch.com"
DEFAULT_SLUG = "hermes-agent"
DEFAULT_REPLY_PREFIX = "☤ *Hermes Agent*\n────────────\n"
DEFAULT_CLIENT_TAG = "hermes-client"
DEFAULT_APPROVAL_HEADER = "Hermes wants to run a command that needs your OK"


def _branding() -> Mapping[str, Any]:
    """The ``branding`` section of the active profile, or an empty mapping.

    Lazy and fail-open: identity helpers are called while building prompts and
    outbound requests, and an unreadable config must never break those paths.
    """
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly() or {}
        section = config.get("branding") if isinstance(config, Mapping) else None
        return section if isinstance(section, Mapping) else {}
    except Exception:  # noqa: BLE001 - identity defaults always remain available
        return {}


def configured(env_name: str, key: str) -> str:
    """Explicit deployment override for *key*, or ``""`` when unset."""
    raw = os.environ.get(env_name)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    value = _branding().get(key)
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _env_or_config(env_name: str, key: str, default: str) -> str:
    return configured(env_name, key) or default


def startup_label() -> str:
    """Label used by gateway startup logs/banner; defaults to upstream wording."""
    return _env_or_config("HERMES_STARTUP_LABEL", "startup_label", f"{product_short_name()} Gateway")


def product_name() -> str:
    return _env_or_config("HERMES_PRODUCT_NAME", "name", DEFAULT_NAME)


def product_short_name() -> str:
    raw = os.environ.get("HERMES_PRODUCT_SHORT_NAME")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    value = _branding().get("short_name")
    if isinstance(value, str) and value.strip():
        return value.strip()
    configured = product_name()
    return DEFAULT_SHORT_NAME if configured == DEFAULT_NAME else configured


def company_name() -> str:
    return _env_or_config("HERMES_PRODUCT_COMPANY", "company", DEFAULT_COMPANY)


def website_url() -> str:
    return _env_or_config("HERMES_PRODUCT_WEBSITE", "website", DEFAULT_WEBSITE).rstrip("/")


def docs_url() -> str:
    configured = _branding().get("docs_url")
    if isinstance(configured, str) and configured.strip():
        return configured.strip().rstrip("/")
    env = os.environ.get("HERMES_PRODUCT_DOCS_URL")
    if isinstance(env, str) and env.strip():
        return env.strip().rstrip("/")
    return f"{website_url()}/docs"


def product_slug() -> str:
    return _env_or_config("HERMES_PRODUCT_SLUG", "slug", DEFAULT_SLUG)


def product_tag() -> str:
    value = _env_or_config("HERMES_PRODUCT_TAG", "product_tag", f"product={product_slug()}")
    return value if value.startswith("product=") else f"product={value}"


def client_tag() -> str:
    return _env_or_config("HERMES_CLIENT_TAG", "client_tag", DEFAULT_CLIENT_TAG)


def user_agent_prefix(product: str = "hermes-cli") -> str:
    raw = os.environ.get("HERMES_PRODUCT_UA_PREFIX")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    value = _branding().get("user_agent_prefix")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return product


def user_agent(product: str = "hermes-cli", version: str | None = None) -> str:
    prefix = user_agent_prefix(product)
    return f"{prefix}/{version}" if version else prefix


def market_name() -> str:
    return _env_or_config(
        "HERMES_PRODUCT_MARKET_NAME", "market_name", f"{product_short_name()} Market"
    )


def web_branding() -> dict[str, str]:
    """Payload injected into the desktop/Webapp renderer as ``__HERMES_BRANDING__``."""
    return {
        "name": product_name(),
        "shortName": product_short_name(),
        "marketName": market_name(),
        "website": website_url(),
    }


def bridge_name() -> str:
    return _env_or_config("HERMES_BRIDGE_NAME", "bridge_name", DEFAULT_NAME)


def reply_prefix() -> str:
    raw_env = os.environ.get("HERMES_REPLY_PREFIX")
    if raw_env is not None and raw_env.strip():
        return raw_env.replace("\\n", "\n")
    value = _branding().get("reply_prefix")
    if isinstance(value, str) and value.strip():
        return value.replace("\\n", "\n")
    return DEFAULT_REPLY_PREFIX


def approval_header() -> str:
    return _env_or_config("HERMES_APPROVAL_HEADER", "approval_header", DEFAULT_APPROVAL_HEADER)


def goal_notice(key: str, default: str, **values: Any) -> str:
    """A goal/loop/heartbeat notice, overridable under ``branding.goal_notices``."""
    value = _branding().get("goal_notices")
    configured = value.get(key) if isinstance(value, Mapping) else None
    template = configured.strip() if isinstance(configured, str) and configured.strip() else default
    try:
        return template.format(**values) if values else template
    except (KeyError, IndexError, ValueError):
        return template
