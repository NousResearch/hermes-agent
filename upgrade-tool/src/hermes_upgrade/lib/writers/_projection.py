"""Full-save projection, independent of the YAML emitter. Never consult the host environment."""

import re
from copy import deepcopy

from ..release_data import defaults, literal
from . import since


def merged(target: str, raw: dict) -> dict:
    """Overlay raw settings on the target schema in declaration order, before normalization."""

    def overlay(dst, src):
        for k, v in src.items():
            if isinstance(dst.get(k), dict):
                if v is None:
                    continue
                if isinstance(v, dict):
                    overlay(dst[k], v)
                    continue
            dst[k] = deepcopy(v)

    result = defaults(target)
    overlay(result, raw)
    return result


# Copied from hermes-agent v1.0.2 hermes_cli/config_model_section.py:36-103; changes: gate earlier variants.
# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:2777-2858; changes: combine max turns and model.
def canonical(target, data):
    cfg = dict(data)
    agent = cfg.get("agent") or {}
    agent = dict(agent) if isinstance(agent, dict) or not since(target, "1.0.1") else {}
    if "max_turns" in cfg:
        agent.setdefault("max_turns", cfg.pop("max_turns"))
    if agent or "agent" in cfg or not since(target, "0.21.5"):
        cfg["agent"] = agent
    original = cfg.get("model")
    model = dict(original) if isinstance(original, dict) else {"default": original} if original else {}
    roots = ("provider", "base_url", "context_length")
    ids = ("default", "model", "name")
    flatten = since(target, "0.20.2")
    coerce = since(target, "0.21.4")
    if not (
        any(cfg.get(k) for k in (*roots, "api_base"))
        or any(model.get(k) for k in ("api_base", "name", "model"))
        or (flatten and any(isinstance(model.get(k), dict) for k in ids))
        or (coerce and model.get("provider") is not None and not isinstance(model["provider"], str))
    ):
        return cfg
    cfg["model"] = model
    for k in ids:
        nested = model.get(k)
        if flatten and isinstance(nested, dict):
            model[k] = str(nested.get("model") or nested.get("default") or "").strip()
            provider = str(nested.get("provider") or "").strip()
            if provider and str(model.get("provider") or "").strip() in ("", "auto"):
                model["provider"] = provider
    for k in roots:
        value = cfg.pop(k, None)
        if value and not model.get(k):
            model[k] = value
    if coerce and model.get("provider") is not None:
        model["provider"] = str(model["provider"]).strip()
    for value in (cfg.pop("api_base", None), model.pop("api_base", None)):
        if value and not model.get("base_url"):
            model["base_url"] = value
    alias = model.get("model") or model.get("name")
    if not model.get("default") and alias:
        model["default"] = alias
    if model.get("default"):
        model.pop("model", None)
        model.pop("name", None)
    return cfg


def _index(items):
    if isinstance(items, list):
        named = {x["name"]: x for x in items if isinstance(x, dict) and isinstance(x.get("name"), str)}
        if len(named) == len(items):
            return named
    return None


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:1449-1485; changes: caller supplies expansion evidence.
def _restore(value, raw, loaded, env):
    if isinstance(value, str) and isinstance(raw, str) and re.search(r"\${([^}]+)}", raw):

        def expand(match):
            ref = match[1].strip()
            if not ref.startswith("env:") and re.match(r"^[a-z][a-z0-9_-]*:", ref):
                return match[0]
            name = ref.removeprefix("env:").strip()
            return env.get(name, match[0]) if name else match[0]

        if value == loaded or re.sub(r"\${([^}]+)}", expand, raw) == value:
            return raw
    if isinstance(value, dict) and isinstance(raw, dict):
        prior = loaded if isinstance(loaded, dict) else {}
        return {k: _restore(v, raw.get(k), prior.get(k), env) for k, v in value.items()}
    if isinstance(value, list) and isinstance(raw, list):
        by_name = _index(raw)
        if _index(value) is not None and by_name is not None:
            prior = _index(loaded) or {}
            return [_restore(v, by_name.get(v["name"]), prior.get(v["name"]), env) for v in value]
        prior = loaded if isinstance(loaded, list) else []
        return [
            _restore(v, raw[i] if i < len(raw) else None, prior[i] if i < len(prior) else None, env)
            for i, v in enumerate(value)
        ]
    return value


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:1488-1525; changes: combine walks, gate null sentinel.
def project(target, data, original, *, managed, preserve, loaded, env):
    data = deepcopy(data)
    for dotted in managed:
        *parents, key = dotted.split(".")
        node = data
        for segment in parents:
            node = node.get(segment) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(key, None)
    candidate = canonical(target, data)
    if original:
        candidate = _restore(candidate, canonical(target, original), loaded, env)
    dropped = object() if since(target, "0.21.5") else None
    missing = object()

    def strip(value, default, raw, path):
        explicit = raw is not missing and not isinstance(raw, dict)
        if since(target, "1.0.1") and isinstance(default, dict):
            explicit = False
        if explicit or path in preserve or path == ("_config_version",):
            return deepcopy(value)
        if isinstance(value, dict) and value:
            schema = default if isinstance(default, dict) else {}
            before = raw if isinstance(raw, dict) else {}
            result = {}
            for k, v in value.items():
                child = strip(v, schema.get(k), before.get(k, missing), (*path, k))
                if child is not dropped:
                    result[k] = child
            return result or dropped
        return dropped if value == default else deepcopy(value)

    result = strip(candidate, defaults(target), original, ())
    if result is dropped:
        return {}
    assert isinstance(result, dict)
    return result


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:2126-2135; changes: select literals by target.
def help_text(target, data):
    text = ""
    if (data.get("security") or {}).get("redact_secrets") is None:
        text += literal(target, "_SECURITY_COMMENT")
    fb = data.get("fallback_model")
    entries = fb if isinstance(fb, list) else [fb]
    if not any(isinstance(e, dict) and e.get("provider") and e.get("model") for e in entries):
        text += literal(target, "_FALLBACK_COMMENT")
    return text
