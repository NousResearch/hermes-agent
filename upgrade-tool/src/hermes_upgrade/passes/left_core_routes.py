"""Left-core inference rows from 0.22.6: the routes a home configures and whether one selects a provider
or host whose plugin left core (GitHub Copilot from 0.22.6, Google from 1.0.0). Never loads a plugin.

The route predicates are one body at every later target: by `ast` comparison of each function's source
(SK01 HANDOFF.md, "route helpers"), v0.22.6..v1.0.2 hermes_cli/left_core_migration.py:241-346 /
left_core_migration/provider_use.py:15-128 (`_route_slots`, `_provider_choices`, `routes_at_hosts`,
`providers_selected`, `_names_custom_endpoint`, `copilot_in_use`), moa_config.py `normalize_moa_config`,
`_normalize_preset`, `_clean_slot`, `_reference_slots`, config_providers.py
`get_compatible_custom_providers`, `_normalize_custom_provider_entry`, `_pick_provider_base_url`,
`is_provider_enabled`, providers.py `custom_provider_aliases`, utils(.urls) `base_url_host_matches`
are identical. Version changes: runtime_provider_custom.py `_select_named_custom_provider` (v0.23.2
:258-290 keeps a built-in name's own `providers:` key), fallback_config.py (v1.0.0 :125-225, same
accepted entries), and the Google row (v1.0.0 left_core_migration/rows.py:229-238, provider_use.py
:124-188).

An unresolved `${VAR}` leaf is a string the release reads with unknown content. Structural checks
(dict, list) are exact; a check on its content is unknown. A proved positive wins; a negative with an
unknown witness or veto raises Unknown (no conversion).
"""

import json
import re
from urllib.parse import urlparse

from hermes_upgrade.lib import effective_config as effective
from hermes_upgrade.lib.writers import since

_UNKNOWN = (effective.UNRESOLVED, effective.NOT_REPRODUCIBLE)


class Unknown(Exception):
    """Raised by text() on an unresolved leaf; aliased by left_core_memory.Unknown."""


def text(value) -> str:
    if value in _UNKNOWN:
        raise Unknown
    return str(value or "").strip()


def block(value) -> dict:
    return value if isinstance(value, dict) else {}


# The gateway loader's view (`config_loader.read_yaml_layers`, v0.22.6 gateway/config_loader.py:487-514;
# v1.0.2 :520-542): config.yaml as read (no defaults, no main-loader model promotion, no
# ignore-user-config switch, r4 #1/#19) with `${VAR}` expanded, then the managed overlay
# (v1.0.2 hermes_cli/managed_scope.py:181-203: managed side normalized, merged per leaf).
# Original: reuses lib/effective_config's file reading, expansion and overlay merge.
def gateway_view(target: str, home, machine) -> dict | object:
    policy = effective._POLICIES[target]
    user = home.read_bytes("config.yaml") if home.is_file("config.yaml") else None
    managed = machine.managed_file("config.yaml")
    env = effective._environment(target, home, machine, user, managed)
    if not effective._file_backend(policy, env):
        return effective.NOT_REPRODUCIBLE
    config = effective._expand(effective._mapping(user, policy), env)
    overlay = effective._mapping(managed, policy, managed=True)
    if not overlay:
        return config
    if policy.managed_models:
        overlay = effective._model(overlay, policy)
        if isinstance(overlay.get("model"), str):
            overlay["model"] = {"default": overlay["model"]}
    model = config.get("model")
    if (
        policy.preserve_user_model
        and isinstance(overlay.get("model"), dict)
        and (isinstance(model, str) or model is effective.UNRESOLVED)
    ):
        config["model"] = {"default": model}
    return effective._deep_merge(config, effective._expand(overlay, env))


class _Flag:
    """Collects whether an unknown leaf was met; positives are evaluated regardless."""

    def __init__(self):
        self.unknown = False

    def text(self, value) -> str | None:
        try:
            return text(value)
        except Unknown:
            self.unknown = True
            return None


# Copied from hermes-agent v1.0.2 hermes_cli/fallback_config.py:125-225 (v0.22.6 :97-142 accepts the
# same entries); changes: `normalize_provider`'s plugin alias graph is not available offline, so
# identities fold case only (an alias pair names one backend, so existential membership is the same).
def fallback_chain(config: dict, flag: _Flag) -> list[dict]:
    chain, seen = [], set()
    for key in ("fallback_providers", "fallback_model"):
        raw = config.get(key)
        for entry in [raw] if isinstance(raw, dict) else raw if isinstance(raw, list) else []:
            if not isinstance(entry, dict):
                continue
            provider, model = flag.text(entry.get("provider")), flag.text(entry.get("model"))
            if not provider or not model:
                continue
            normalized = {**entry, "provider": provider, "model": model}
            url = _base(entry.get("base_url"))
            if url:
                normalized["base_url"] = url
            identity = (provider.lower(), model.lower(), url.lower())
            if identity not in seen:
                seen.add(identity)
                chain.append(normalized)
    return chain


def _base(value) -> str:
    return value.strip().rstrip("/") if isinstance(value, str) else ""


_DEFAULT_REFS = ({"provider": "openai-codex", "model": "-"}, {"provider": "openrouter", "model": "-"})
_DEFAULT_AGGREGATOR = {"provider": "openrouter", "model": "-"}


# Copied from hermes-agent v1.0.2 hermes_cli/moa_config.py:125-171,212-222,272-285; changes: only the
# provider/model fields the route checks read (defaults name no left-core provider; models elided).
def moa_presets(raw, flag: _Flag) -> list[dict]:
    raw = block(raw)
    presets = {}
    for name, preset in block(raw.get("presets")).items():
        if clean := str(name or "").strip():
            presets[clean] = _preset(preset, flag)
    if not presets:
        presets["default"] = _preset(raw, flag)
    return list(presets.values())


def _preset(raw, flag: _Flag) -> dict:
    raw = block(raw)
    refs = raw.get("reference_models")
    if refs in _UNKNOWN:
        flag.unknown, refs = True, []
    elif isinstance(refs, str):
        try:
            refs = json.loads(refs)
        except ValueError:
            refs = []
    if not isinstance(refs, list):
        refs = [refs] if isinstance(refs, dict) else []
    cleaned = [s for s in (_slot(r, flag) for r in refs) if s is not None]
    return {
        "reference_models": cleaned or list(_DEFAULT_REFS),
        "aggregator": _slot(raw.get("aggregator"), flag) or dict(_DEFAULT_AGGREGATOR),
    }


def _slot(slot, flag: _Flag) -> dict | None:
    if not isinstance(slot, dict):
        return None
    provider, model = flag.text(slot.get("provider")), flag.text(slot.get("model"))
    if not provider or not model or provider.lower() == "moa":
        return None
    return {"provider": provider, "model": model}


_CAMEL = {
    "apiKey": "api_key",
    "baseUrl": "base_url",
    "apiMode": "api_mode",
    "keyEnv": "key_env",
    "apiKeyEnv": "key_env",
    "defaultModel": "default_model",
}
_FALSE = frozenset({"false", "0", "no", "off"})


# Copied from hermes-agent v1.0.2 hermes_cli/config_providers.py:311-321 (v0.22.6 :604-615);
# changes: an unresolved flag is unknown (None).
def enabled(entry) -> bool | None:
    if not isinstance(entry, dict):
        return True
    flag = entry.get("enabled", True)
    if flag in _UNKNOWN:
        return None
    if isinstance(flag, bool):
        return flag
    if isinstance(flag, str):
        return flag.strip().lower() not in _FALSE
    return bool(flag)


# Copied from hermes-agent v0.22.6 hermes_cli/config_providers.py:125-152; changes: None when an
# address field the release would try is unresolved before a usable one is found.
def _pick_url(entry: dict) -> str | None:
    for key in ("base_url", "url", "api"):
        raw = entry.get(key)
        if raw in _UNKNOWN:
            return None
        if not (isinstance(raw, str) and raw.strip()):
            continue
        candidate = raw.strip()
        if re.search(r"\{[^}]+\}", candidate):
            return candidate
        try:
            parsed = urlparse(candidate)
        except ValueError:
            parsed = None
        if parsed and parsed.scheme and parsed.netloc:
            return candidate
    return ""


# Copied from hermes-agent v0.22.6 hermes_cli/config_providers.py:189-223; changes: the fields the
# route checks read; None for an entry whose inclusion or identity is unresolved.
def _normalize(entry, provider_key: str = "") -> dict | bool | None:
    if not isinstance(entry, dict):
        return False
    entry = dict(entry)
    if "api_key_env" in entry and "key_env" not in entry:
        entry["key_env"] = entry["api_key_env"]
    for camel, snake in _CAMEL.items():
        if camel in entry and snake not in entry:
            entry[snake] = entry[camel]
    url = _pick_url(entry)
    if url is None or entry.get("name") in _UNKNOWN:
        return None
    name = ("" if entry.get("name") is None else str(entry.get("name")).strip()) or provider_key
    if not url or not name:
        return False
    model = next((v for k in ("model", "default_model") if (v := entry.get(k))), None)
    if model in _UNKNOWN:
        model = f"\x00{id(entry)}"  # only the view's de-duplication reads it: never equal to another
    normalized = {"name": name, "base_url": url, "model": model.strip() if isinstance(model, str) else ""}
    if provider_key:
        normalized["provider_key"] = provider_key
    return normalized


# Copied from hermes-agent v0.22.6 hermes_cli/config_providers.py:306-365 (same through v1.0.2
# :311-370); changes: an unresolved candidate is returned as None in its position (it may or may not be
# in the view; callers treat it as unknown).
def compatible(config: dict) -> list[dict | None]:
    legacy = config.get("custom_providers")
    legacy = legacy if isinstance(legacy, list) else []
    candidates = [_normalize(e) for e in legacy]
    providers = config.get("providers")
    for key, entry in providers.items() if isinstance(providers, dict) else ():
        key = "" if key is None else str(key).strip()
        state = enabled(entry) if isinstance(entry, dict) else True
        if state is False:
            continue
        normalized = _normalize(entry, key)
        candidates.append(None if state is None and normalized is not False else normalized)
    view, keys, pairs = [], set(), set()
    for entry in candidates:
        if entry is False:
            continue
        if entry is None:
            view.append(None)
            continue
        key = str(entry.get("provider_key") or "").strip().lower()
        name = entry["name"].lower()
        url = entry["base_url"].strip().rstrip("/").lower()
        pair = (name, url, entry["model"].lower())
        if (key and key in keys) or (name and url and pair in pairs):
            continue
        view.append(entry)
        if key:
            keys.add(key)
        if name and url:
            pairs.add(pair)
    return view


# Copied from hermes-agent v0.22.6 hermes_cli/providers.py:513-536 (identical through v1.0.2).
def aliases(display_name, provider_key="") -> frozenset[str]:
    found = set()
    for value in (display_name, provider_key):
        raw = str(value or "").strip().lower()
        if not raw:
            continue
        normalized = raw.replace(" ", "-")
        found.update(
            {raw, normalized, normalized if normalized.startswith("custom:") else "custom:" + normalized}
        )
        if normalized.startswith("custom:") and (suffix := normalized.split(":", 1)[1]):
            found.update({suffix, "custom:" + normalized})
    return frozenset(found)


def _or(a, b):
    return True if True in (a, b) else None if None in (a, b) else False


# Copied from hermes-agent v0.22.6 hermes_cli/runtime_provider_custom.py:139-170 `_match_new_style_provider`;
# changes: three-valued; a non-string address raises in the release (`.strip()`), which
# `_names_custom_endpoint` catches as "no endpoint" (False), stopping the scan.
def _keyed(requested: str, providers: dict):
    result = False
    for key, entry in providers.items():
        if not isinstance(entry, dict):
            continue
        state = enabled(entry)
        if state is False:
            continue
        name = entry.get("name", "")
        match = None if name in _UNKNOWN else requested in aliases(str(name or key), str(key))
        if match is False:
            continue
        url = next((v for k in ("api", "url", "base_url") if (v := entry.get(k))), "")
        if url in _UNKNOWN:
            result = _or(result, None)
            continue
        if not url:
            continue
        if state is None or match is None:
            result = _or(result, None)
            continue
        return True if isinstance(url, str) else (None if result is None else False)
    return result


# Copied from hermes-agent v0.22.6 hermes_cli/runtime_provider_custom.py:172-186
# `_match_legacy_custom_provider`; changes: an unresolved view entry is unknown.
def _legacy(requested: str, view: list):
    result = False
    for entry in view:
        if entry is None:
            result = _or(result, None)
        elif requested in aliases(entry["name"], entry.get("provider_key", "")):
            return True
    return result


# Copied from hermes-agent v0.23.2 hermes_cli/runtime_provider_custom.py:258-290 (v0.22.6 :238-257
# without the built-in key rule); changes: `_shadowed_by_builtin` asks the live provider registry
# (plugin profiles), so for a name a left-core plugin may register as canonical both branches are
# evaluated and a disagreement is unknown (r4 "custom canonicality"). True: the name is the user's
# own endpoint; False: it is not; None: unknown.
def names_custom_endpoint(name: str, config: dict, target: str, canonical: frozenset[str]):
    requested = name.strip().lower().replace(" ", "-")
    if not requested or requested == "auto":
        return False
    outcomes = {
        _select(requested, config, target, shadowed)
        for shadowed in ((False, True) if requested in canonical else (False,))
    }
    return outcomes.pop() if len(outcomes) == 1 else None


def _select(requested: str, config: dict, target: str, shadowed: bool):
    keep = since(target, "0.23.2")
    if shadowed and not keep:
        return False
    providers = config.get("providers")
    if shadowed and isinstance(providers, dict):
        providers = {
            k: v
            for k, v in providers.items()
            if isinstance(k, str) and k.strip().lower().replace(" ", "-") == requested
        }
    found = _keyed(requested, providers) if isinstance(providers, dict) else False
    if found is True or shadowed or isinstance(config.get("custom_providers"), dict):
        return found
    return _or(found, _legacy(requested, compatible(config)))


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/provider_use.py:15-52 (v0.22.6
# hermes_cli/left_core_migration.py:241-278); changes: cron jobs supplied by the caller, flag unknowns.
def route_slots(config: dict, jobs, flag: _Flag) -> list[dict]:
    def chain(slot):
        return [slot, *fallback_chain({"fallback_providers": slot.get("fallback_providers")}, flag)]

    delegation = block(config.get("delegation"))
    cron = config.get("cron")
    slots = [
        block(config.get("model")),
        *fallback_chain(config, flag),
        *map(block, block(config.get("auxiliary")).values()),
        *chain(delegation),
        {"provider": cron.get("model_provider") if isinstance(cron, dict) else ""},
    ]
    for preset in moa_presets(config.get("moa"), flag):
        slots += [*preset["reference_models"], preset["aggregator"]]
    backends = delegation.get("backends")
    for backend in backends.values() if isinstance(backends, dict) else ():
        options = block(backend).get("options")
        for option in options if isinstance(options, list) else ():
            if isinstance(option, dict):
                slots += chain(option)
    for entry in compatible(config):
        if entry is None:
            flag.unknown = True
        else:
            slots.append({"base_url": entry["base_url"]})
    return slots + ([block(job) for job in jobs] if isinstance(jobs, list) else [])


# Copied from hermes-agent v0.23.5 utils/urls.py:6-13,62-70 (v0.22.6 utils.py:813-820,866-874);
# changes: none. A URL urlparse rejects is at no host (provider_use.py:63-77).
def at_host(url: str, domain: str) -> bool:
    raw = url.strip()
    try:
        host = (
            (urlparse(raw if "://" in raw else f"//{raw}").hostname or "").lower().rstrip(".") if raw else ""
        )
    except ValueError:
        return False
    return bool(host) and (host == domain or host.endswith("." + domain))


# Copied from hermes-agent v1.0.2 agent/gemini_urls.py:24-30,62-67; changes: none.
def native(url: str) -> bool:
    normalized = url.strip().rstrip("/").lower()
    if normalized.endswith("/openai"):
        return False
    return "generativelanguage.googleapis.com" in normalized or (
        "aiplatform.googleapis.com" in normalized and "/endpoints/" not in normalized
    )


_PLACEHOLDERS = {
    "*",
    "**",
    "***",
    "changeme",
    "your_api_key",
    "your_api_key_here",
    "your-api-key",
    "placeholder",
    "example",
    "dummy",
    "null",
    "none",
}


# Copied from hermes-agent v1.0.2 hermes_cli/auth.py:280-312; changes: none (length before lowercasing,
# r4 #17).
def usable(value) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if len(cleaned) < 4 or cleaned.lower() in _PLACEHOLDERS:
        return False
    lowered = cleaned.lower()
    if lowered.startswith("your_") and lowered.endswith("_here"):
        return False
    for prefix in ("sk-", "ghp_", "hf_"):
        tail = lowered[len(prefix) :] if lowered.startswith(prefix) else ""
        if tail and set(tail) == {"x"}:
            return False
    stripped = lowered.replace(" ", "").replace("-", "").replace("_", "")
    return not (stripped and set(stripped) == {"x"})


COPILOT = (
    "copilot",
    "github-copilot",
    "github-models",
    "github-model",
    "github",
    "copilot-acp",
    "github-copilot-acp",
    "copilot-acp-agent",
)
# Copilot's plugin registers `copilot` and `copilot-acp` as profile names (v0.22.5
# plugins/model-providers/copilot/__init__.py:39, copilot-acp/__init__.py:51); the rest are aliases,
# which `_shadowed_by_builtin` never treats as canonical. Google's plugin names are not in any tag
# from 1.0.0, so every Google name may be canonical.
_COPILOT_IDS = frozenset({"copilot", "copilot-acp"})
GOOGLE = (
    "gemini",
    "google",
    "google-gemini",
    "google-ai-studio",
    "google-ai-ultra",
    "google-account",
    "solstice",
    "solstice-oauth",
)


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/provider_use.py:55-60,90-128,131-188;
# changes: offline inputs (gateway view, the home's auth.json and cron/jobs.json, its dotenv layers).
# Returns True/False or raises Unknown.
def in_use(name: str, config: dict, auth: dict, jobs, env, target: str) -> bool:
    flag = _Flag()
    slots = route_slots(config, jobs, flag)
    names, canonical = (COPILOT, _COPILOT_IDS) if name == "github-copilot" else (GOOGLE, frozenset(GOOGLE))
    chosen = {flag.text(s.get("provider")) for s in slots}
    chosen.add(flag.text(auth.get("active_provider")))
    chosen.add(flag.text(env("HERMES_INFERENCE_PROVIDER")))
    for selected in sorted({c.lower() for c in chosen if c} & set(names)):
        shadow = names_custom_endpoint(selected, config, target, canonical)
        if shadow is False:
            return True
        flag.unknown |= shadow is None
    urls = [flag.text(s.get("base_url")) for s in slots]
    if name == "github-copilot":
        if any(url and at_host(url, d) for url in urls for d in ("githubcopilot.com", "models.github.ai")):
            return True
    else:
        if any(url and native(url) for url in urls):
            return True
        if _google_vetoed(config, auth, env, flag):
            if flag.unknown:
                raise Unknown
            return False
        keys = [flag.text(env(k)) for k in ("GOOGLE_API_KEY", "GEMINI_API_KEY")]
        if any(usable(k) for k in keys):
            return True
    if flag.unknown:
        raise Unknown
    return False


# v1.0.2 hermes_cli/left_core_migration/provider_use.py:142-170,183-188: an explicit main route, a usable
# OpenRouter pool row or a preempting key wins `resolve_provider("auto")` over a Google key.
def _google_vetoed(config: dict, auth: dict, env, flag: _Flag) -> bool:
    primary = flag.text(env("HERMES_INFERENCE_PROVIDER"))
    if primary and primary.lower() != "auto":
        return True
    model = block(config.get("model"))
    provider = flag.text(model.get("provider"))
    if (provider and provider.lower() != "auto") or flag.text(model.get("base_url")):
        return True
    pool = block(auth.get("credential_pool")).get("openrouter")
    if isinstance(pool, list) and any(
        isinstance(row, dict)
        and any(usable(str(row.get(k) or "")) for k in ("api_key", "access_token", "agent_key"))
        for row in pool
    ):
        return True
    return any(usable(flag.text(env(k))) for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"))
