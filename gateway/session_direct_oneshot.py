"""Strict stateless inference on a frozen, owner-resolved custom chat route.

This is not a turn and does not read history, dispatch tools, or invoke the
agent recovery ladder. Unsupported routing features are refused before inference.
"""
from __future__ import annotations

import time
from urllib.parse import urlsplit

from gateway.session_policy import route_launch_key
from gateway.session_worker_construct import route_runtime

MAX_OUTPUT = 64
HARD_MAX_OUTPUT = 512
MAX_INPUT = 12000


def _receipt(status, *, calls=0, model=None, provider=None, started=None, usage=None, text=""):
    def tokens(name):
        value = getattr(usage, name, None)
        return value if type(value) is int and value >= 0 else None

    return {"text": text, "direct_receipt": {
        "status": status, "api_calls": calls, "model": model, "provider": provider,
        "input_tokens": tokens("prompt_tokens"), "output_tokens": tokens("completion_tokens"),
        "total_tokens": tokens("total_tokens"), "cost_status": "unknown",
        "estimated_cost_usd": None, "elapsed_ms": int((time.monotonic() - started) * 1000) if started else None}}


def _qualify(policy, authority):
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    from hermes_cli.config_providers import get_custom_provider_tls_settings

    config, model = policy.effective(authority)
    cfg = config.get("model") or {}
    provider = cfg.get("provider")
    if (not isinstance(provider, str) or not provider.startswith("custom:") or not isinstance(model, str)
            or not model or policy.follows_profile or policy.ignore_user_config or policy.skills_prompt):
        return None
    entry = _get_named_custom_provider(provider, config=config, resolve_credentials=False)
    if not entry or entry.get("api_mode") not in (None, "", "chat_completions"):
        return None
    # Never silently drop the route's required body, TLS or reasoning policy.
    agent = config.get("agent") or {}
    if (cfg.get("extra_body") or entry.get("extra_body") or config.get("provider_routing")
            or agent.get("service_tier") or agent.get("reasoning_effort") or agent.get("reasoning_overrides")
            or cfg.get("reasoning_effort") or entry.get("session_affinity_header")):
        return None
    base = str(entry.get("base_url") or "").rstrip("/")
    parts = urlsplit(base)
    if (not parts.hostname or parts.username or parts.password or parts.query or parts.fragment
            or not (parts.scheme == "https" or
                    (parts.scheme == "http" and parts.hostname in {"127.0.0.1", "::1", "localhost"}))):
        return None
    tls = get_custom_provider_tls_settings(base, config=config)
    if tls.get("ssl_ca_cert") or tls.get("ssl_verify") is False:
        return None
    runtime, fallback = route_runtime(policy, config, model, route_launch_key(authority, policy, config), fallback=False)
    key = runtime.get("api_key")
    if (fallback or runtime.get("provider") != "custom" or runtime.get("api_mode") != "chat_completions"
            or str(runtime.get("base_url") or "").rstrip("/") != base or runtime.get("request_overrides")
            or not isinstance(key, str) or not key.strip() or key == "no-key-required"):
        return None
    from hermes_cli.config_providers import normalize_extra_headers
    headers = {**normalize_extra_headers(cfg.get("default_headers")),
               **normalize_extra_headers(cfg.get("extra_headers")),
               **normalize_extra_headers(runtime.get("extra_headers"))}
    return model, provider, base, key, headers


def _send(prompt, model, base, key, headers, max_tokens=MAX_OUTPUT):
    # Same transport factory as the agent and aux clients; no SDK retry or redirect.
    from agent.process_bootstrap import build_keepalive_http_client
    from agent.ssl_verify import platform_ssl_context
    from openai import OpenAI

    transport = build_keepalive_http_client(base, verify=platform_ssl_context())
    if transport is None:
        raise RuntimeError("direct transport unavailable")
    with transport:
        transport.follow_redirects = False
        with OpenAI(api_key=key, base_url=base, default_headers=headers,
                    http_client=transport, max_retries=0, timeout=20.0) as client:
            return client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                  max_tokens=max_tokens, stream=False)


def run_direct(authority, policy, prompt, max_tokens=MAX_OUTPUT):
    from hermes_cli.model_selection_guards import selection_warnings

    if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_INPUT
            or type(max_tokens) is not int or not 1 <= max_tokens <= HARD_MAX_OUTPUT):
        return _receipt("invalid_input")
    started = time.monotonic()
    try:
        with policy.client_env_scope():
            route = _qualify(policy, authority)
            if route is None:
                return _receipt("unsupported")
            model, provider, base, key, headers = route
            if selection_warnings(model, provider=provider, base_url=base, api_key=key):
                return _receipt("selection_refused", model=model, provider=provider)
            try:
                response = _send(prompt, model, base, key, headers, max_tokens)
            except Exception:  # an attempted request can have billed; never retry or leak endpoint errors
                return _receipt("failed", calls=1, model=model, provider=provider, started=started)
    except Exception:
        return _receipt("route_failed")
    choices = getattr(response, "choices", None) or []
    usage = getattr(response, "usage", None)
    if len(choices) != 1:
        return _receipt("failed", calls=1, model=model, provider=provider, started=started, usage=usage)
    choice = choices[0]
    message = getattr(choice, "message", None)
    text = getattr(message, "content", None)
    ok = getattr(choice, "finish_reason", None) == "stop" and not getattr(message, "tool_calls", None) and isinstance(text, str) and bool(text.strip())
    return _receipt("completed" if ok else "incomplete", calls=1, model=model, provider=provider,
                    started=started, usage=usage, text=text if ok else "")
