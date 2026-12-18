"""Multi-provider model fallback heuristics and dynamic criteria resolution.

Allows specifying fallback criteria rather than hardcoded models — supporting both
ephemeral free models and paid cross-provider quota failover — by dynamically
selecting candidate models using heuristics such as:
- largest parameter count (``largest_parameter_count``, ``min_params``, ``max_params``)
- greatest context window (``greatest_context``, ``min_context``, ``max_context``)
- lowest blended USD cost per 1M tokens (``cheapest``, ``max_cost``, ``paid_only``, ``free_only``)
- smallest / most efficient model (``smallest``)
- latest release or latest flash tier (``latest``, ``latest_flash``, ``flash_only``)
- explicit provider preference & cross-provider diversity (``providers``, ``provider_preference``,
  ``one_per_provider``, ``exclude_primary_provider``, ``allow_provider_switch``,
  ``prefer_current_provider``)

Blends verified multi-tier metadata without inventing synthetic free catalogs or
unverified capabilities:
1. Live & cached provider API metadata (OpenRouter /v1/models context, pricing, created, tools)
2. Nous Research Portal catalog & pricing tables
3. ``models.dev`` registry (context_window, release_date, cost, tool_call)
4. Positive context resolution via ``agent.model_metadata``
5. Model name heuristics (parameter extraction, context extraction, version/date parsing, tier words)
"""

from __future__ import annotations

import datetime
import fnmatch
import inspect
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_constants import get_hermes_home, hermes_home_key

logger = logging.getLogger(__name__)

# ─── Provider Tokens & Constants ────────────────────────────────────────────

MULTI_PROVIDER_TOKENS: frozenset[str] = frozenset({"auto", "existing", "any", "all", "*"})

DEFAULT_PROVIDER_ORDER: tuple[str, ...] = (
    "anthropic",
    "openai-codex",
    "openai",
    "openrouter",
    "nous",
    "gemini",
    "deepseek",
    "zai",
    "kimi-coding",
    "minimax",
    "xai",
    "nvidia",
    "copilot",
    "bedrock",
    "vertex",
    "alibaba",
    "qwen-oauth",
    "alibaba-coding-plan",
    "deepinfra",
    "fireworks",
    "nebius-token-factory",
    "novita",
    "huggingface",
    "opencode-zen",
    "opencode-go",
    "ai-gateway",
    "upstage",
    "stepfun",
    "arcee",
    "azure-foundry",
    "tencent-tokenhub",
    "commandcode",
    "minimax-cn",
    "xiaomi",
    "kilocode",
    "ollama-cloud",
    "ollama",
    "lmstudio",
)

# Providers that are primarily paid unless ``free_only`` is explicitly requested
PAID_FIRST_PROVIDERS: frozenset[str] = frozenset(
    {
        "anthropic",
        "openai",
        "openai-codex",
        "gemini",
        "deepseek",
        "zai",
        "kimi-coding",
        "minimax",
        "minimax-cn",
        "xai",
        "copilot",
        "bedrock",
        "vertex",
        "alibaba",
        "qwen-oauth",
        "alibaba-coding-plan",
        "deepinfra",
        "fireworks",
        "novita",
        "nebius-token-factory",
        "upstage",
        "stepfun",
        "azure-foundry",
        "xiaomi",
        "ai-gateway",
        "opencode-go",
        "ollama-cloud",
    }
)

# Precompiled regular expressions for high-throughput model name parsing
_RE_MOE_PARAM = re.compile(r"(?:^|[-_/ ])(\d+)x(\d+(?:\.\d+)?)[bB](?:[-_/ :]|$)", re.IGNORECASE)
_RE_MOE_ACTIVE_PARAM = re.compile(r"(?:^|[-_/ ])(\d+(?:\.\d+)?)[bB]-a\d+[bB](?:[-_/ :]|$)", re.IGNORECASE)
_RE_B_PARAM = re.compile(r"(?:^|[-_/ ])(\d+(?:\.\d+)?)[bB](?:[-_/ :]|$)", re.IGNORECASE)
_RE_CTX_MILLION = re.compile(r"(?:^|[-_/ ])(\d+(?:\.\d+)?)[mM](?:[-_/ :]|$)", re.IGNORECASE)
_RE_CTX_THOUSAND = re.compile(r"(?:^|[-_/ ])(\d+)[kK](?:[-_/ :]|$)", re.IGNORECASE)
_RE_VERSION_MULTI = re.compile(r"(?:^|[-_/v])(\d+(?:\.\d+)+)(?:[-_/:]|$)")
_RE_VERSION_SINGLE = re.compile(r"(?:^|[-_/v])(\d+)(?:[-_/:]|$)")
_RE_DATE_FULL = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")
_RE_DATE_MONTH_DAY = re.compile(r"(?:^|[-_])(0[1-9]|1[0-2])([0-3]\d)(?:[-_:]|$)")
_RE_SHORTHAND_SPLIT = re.compile(r"[:_,\s-]+")
_RE_QUALITATIVE_TIERS = re.compile(
    r"\b(nano|xs|micro|mini|haiku|small|lite|medium|plus|sonnet|pro|large|max|opus|ultra|super)\b|(-s-)",
    re.IGNORECASE,
)

# Known qualitative size tiers mapped to estimated parameter size in Billions
_QUALITATIVE_TIER_DICT: dict[str, float] = {
    "nano": 0.5,
    "xs": 1.0,
    "micro": 1.0,
    "mini": 3.0,
    "haiku": 7.0,
    "small": 7.0,
    "-s-": 7.0,
    "lite": 8.0,
    "medium": 14.0,
    "plus": 50.0,
    "sonnet": 70.0,
    "pro": 70.0,
    "large": 70.0,
    "max": 100.0,
    "opus": 100.0,
    "ultra": 200.0,
    "super": 300.0,
}
_QUALITATIVE_SIZE_TIERS: list[tuple[str, float]] = list(_QUALITATIVE_TIER_DICT.items())

_DESCRIBE_SORT_BY: dict[str, str] = {
    "largest_parameter_count": "largest parameter count",
    "largest": "largest parameter count",
    "params": "largest parameter count",
    "greatest_context": "greatest context",
    "largest_context": "greatest context",
    "context": "greatest context",
    "smallest": "smallest model",
    "latest": "latest model",
    "recency": "latest model",
    "latest_flash": "latest flash model",
    "provider_preference": "provider preference",
    "provider": "provider preference",
    "preferred_provider": "provider preference",
    "cheapest": "cheapest cost",
    "lowest_cost": "cheapest cost",
    "cost": "cheapest cost",
    "budget": "cheapest cost",
    "price": "cheapest cost",
}

_K_POWER_OF_TWO: dict[int, int] = {
    4: 4096,
    8: 8192,
    16: 16384,
    32: 32768,
    64: 65536,
    128: 131072,
    256: 262144,
    512: 524288,
}

_EXTRA_PROVIDER_ALIASES: dict[str, str] = {
    "or": "openrouter",
    "claude": "anthropic",
    "gpt": "openai",
    "google": "gemini",
    "google-gemini": "gemini",
    "ai-studio": "gemini",
    "aistudio": "gemini",
    "glm": "zai",
    "zhipu": "zai",
    "moonshot": "kimi-coding",
    "grok": "xai",
    "hf": "huggingface",
    "nim": "nvidia",
    "nvidia-nim": "nvidia",
    "nous-portal": "nous",
    "nousresearch": "nous",
    "nous_portal": "nous",
    "kilo": "kilocode",
    "vercel": "ai-gateway",
    "aigw": "ai-gateway",
    "dashscope": "alibaba",
    "mimo": "xiaomi",
    "aws": "bedrock",
    "aws-bedrock": "bedrock",
    "vertex-ai": "vertex",
    "google-vertex": "vertex",
    "lm-studio": "lmstudio",
    "github-copilot": "copilot",
}

_SHORTHAND_PROVIDER_PREFIXES: frozenset[str] = (
    frozenset(DEFAULT_PROVIDER_ORDER)
    | frozenset(_EXTRA_PROVIDER_ALIASES)
    | frozenset({"existing", "any", "auto"})
)


# ─── Provider Normalization & Authenticated Provider Discovery ──────────────


def normalize_provider_name(provider: Any) -> str:
    """Normalize a provider ID or alias via Hermes Core's provider registry."""
    raw = str(provider or "").strip().lower()
    if not raw:
        return ""
    if raw in MULTI_PROVIDER_TOKENS or raw.startswith("custom:"):
        return raw
    if raw in _EXTRA_PROVIDER_ALIASES:
        raw = _EXTRA_PROVIDER_ALIASES[raw]
    try:
        from hermes_cli.providers import normalize_provider

        return normalize_provider(raw)
    except Exception:
        logger.debug("Provider normalization fallback for %s", raw, exc_info=True)
        return raw


def parse_provider_list(raw: Any) -> tuple[str, ...]:
    """Parse a comma/pipe/semicolon-separated string or iterable of providers."""
    if not raw:
        return ()
    items = re.split(r"[,|;]+", raw) if isinstance(raw, str) else list(raw) if isinstance(raw, (list, tuple, set)) else [str(raw)]
    seen: list[str] = []
    for item in items:
        norm = normalize_provider_name(item)
        if norm and norm not in seen:
            seen.append(norm)
    return tuple(seen)


def _discover_from_switch_providers(add_fn: Callable[[Any], None]) -> None:
    """Collect authenticated provider slugs via Hermes Core's model_switch_providers."""
    try:
        from hermes_cli.model_switch_providers import list_authenticated_providers

        sig = inspect.signature(list_authenticated_providers)
        kwargs: dict[str, Any] = {}
        if "allow_network" in sig.parameters:
            kwargs["allow_network"] = False
        if "include_models" in sig.parameters:
            kwargs["include_models"] = False
        rows = list_authenticated_providers(**kwargs) or []
        for row in rows:
            if isinstance(row, dict):
                add_fn(row.get("slug") or row.get("provider") or row.get("id"))
            else:
                add_fn(getattr(row, "slug", None) or getattr(row, "provider", None) or getattr(row, "id", None))
    except Exception:
        logger.debug("list_authenticated_providers discovery skipped", exc_info=True)


def _discover_from_auth_status(add_fn: Callable[[Any], None]) -> None:
    """Collect authenticated provider IDs from hermes_cli.auth.get_auth_status."""
    try:
        from hermes_cli.auth import get_auth_status

        status = get_auth_status() or {}
        if not isinstance(status, dict):
            return
        for prov_id, info in status.items():
            if isinstance(info, dict) and (info.get("logged_in") or info.get("configured") or info.get("authenticated")):
                add_fn(prov_id)
    except Exception:
        logger.debug("get_auth_status discovery skipped", exc_info=True)


def _discover_from_config(cfg: dict[str, Any], add_fn: Callable[[Any], None]) -> str:
    """Collect configured/custom providers from config.yaml; return normalized primary provider."""
    primary_provider = ""
    model_cfg = cfg.get("model")
    if isinstance(model_cfg, dict):
        primary_provider = normalize_provider_name(model_cfg.get("provider"))
        if primary_provider and primary_provider not in MULTI_PROVIDER_TOKENS:
            add_fn(primary_provider)

    custom_list = cfg.get("custom_providers")
    if isinstance(custom_list, list):
        for item in custom_list:
            if isinstance(item, dict):
                cname = str(item.get("name") or "").strip().lower()
                if cname:
                    add_fn(cname if cname.startswith("custom:") else f"custom:{cname}")

    from agent.secret_scope import get_secret

    for fb_key in ("fallback_providers", "fallback_model"):
        raw_fb = cfg.get(fb_key)
        fb_list = [raw_fb] if isinstance(raw_fb, dict) else raw_fb if isinstance(raw_fb, list) else []
        for fb_entry in fb_list:
            if not isinstance(fb_entry, dict):
                continue
            fp = normalize_provider_name(fb_entry.get("provider") or fb_entry.get("model_provider"))
            key_env = str(fb_entry.get("key_env") or fb_entry.get("api_key_env") or "").strip()
            if fp and (
                fb_entry.get("api_key")
                or (key_env and (get_secret(key_env) or "").strip())
                or fp in ("ollama", "lmstudio", "vllm")
            ):
                add_fn(fp)
    return primary_provider


def discover_existing_providers(config: Optional[dict[str, Any]] = None) -> list[str]:
    """Discover currently authenticated/configured providers without making an LLM call."""
    discovered: list[str] = []

    def _add(raw_p: Any) -> None:
        norm = normalize_provider_name(raw_p)
        if norm and norm not in MULTI_PROVIDER_TOKENS and norm not in discovered:
            discovered.append(norm)

    _discover_from_switch_providers(_add)
    _discover_from_auth_status(_add)

    cfg = config
    if cfg is None:
        try:
            from hermes_cli.config import load_config_readonly

            cfg = load_config_readonly() or {}
        except Exception:
            logger.debug("Config load skipped during provider discovery", exc_info=True)
            cfg = {}

    primary_provider = _discover_from_config(cfg, _add) if isinstance(cfg, dict) else ""
    if primary_provider and primary_provider in discovered:
        discovered.remove(primary_provider)
        discovered.insert(0, primary_provider)
    return discovered


# ─── Data Structures ────────────────────────────────────────────────────────


@dataclass
class FallbackCriteria:
    """Parsed criteria for dynamic fallback model resolution across one or more providers."""

    sort_by: str = "largest_parameter_count"
    provider: str = "nous"
    providers: tuple[str, ...] = ()
    exclude_providers: tuple[str, ...] = ()
    exclude_models: tuple[str, ...] = ()
    allow_provider_switch: bool = True
    prefer_current_provider: bool = False
    current_provider: Optional[str] = None
    free_only: bool = True
    paid_only: bool = False
    max_cost: float = 0.0
    one_per_provider: bool = False
    exclude_primary_provider: bool = False
    require_tools: bool = True
    flash_only: bool = False
    name_filter: str = ""
    vendor: str = ""
    min_context: int = 0
    max_context: int = 0
    min_params: float = 0.0
    max_params: float = 0.0
    reasoning_effort: Optional[str] = None
    max_candidates: int = 3
    raw_heuristic: str = ""

    def __post_init__(self) -> None:
        if self.paid_only:
            self.free_only = False

    @property
    def model_provider(self) -> str:
        """Alias for provider."""
        return self.provider

    @model_provider.setter
    def model_provider(self, val: str) -> None:
        self.provider = val

    def describe(self) -> str:
        """User-friendly summary of the criteria."""
        parts: list[str] = []
        if self.providers:
            parts.append(f"providers:{','.join(self.providers)}")
        elif self.provider and self.provider != "nous":
            parts.append(f"provider:{self.provider}")
        if self.exclude_providers:
            parts.append(f"exclude_providers:{','.join(self.exclude_providers)}")
        if self.exclude_primary_provider:
            parts.append("exclude_primary_provider")
        if self.one_per_provider:
            parts.append("one_per_provider")
        if not self.allow_provider_switch:
            parts.append("no_provider_switch")
        if self.flash_only:
            parts.append("flash")
        if self.vendor:
            parts.append(f"vendor:{self.vendor}")
        if self.name_filter:
            parts.append(f"filter:{self.name_filter}")
        if self.reasoning_effort and self.reasoning_effort != "default":
            parts.append(f"reasoning:{self.reasoning_effort}")

        parts.append(_DESCRIBE_SORT_BY.get(self.sort_by, self.sort_by))

        if self.free_only:
            parts.append("free")
        elif self.paid_only:
            parts.append("paid_only")
        if self.max_cost > 0:
            parts.append(f"max_cost:${self.max_cost:g}/M")
        if self.min_context:
            parts.append(f"min_ctx:{self.min_context}")
        if self.max_context:
            parts.append(f"max_ctx:{self.max_context}")
        if self.min_params:
            parts.append(f"min_params:{self.min_params:g}b")
        if self.max_params:
            parts.append(f"max_params:{self.max_params:g}b")
        return " ".join(parts) or "default"

    def to_dict(self) -> dict[str, Any]:
        """Serializable dict representation."""
        data = asdict(self)
        data["providers"] = list(self.providers)
        data["exclude_providers"] = list(self.exclude_providers)
        data["exclude_models"] = list(self.exclude_models)
        return data


@dataclass
class ModelCandidateMetadata:
    """Enriched metadata for a model candidate evaluated against fallback criteria."""

    id: str
    name: str = ""
    provider: str = ""
    is_free: bool = False
    input_cost_per_m: Optional[float] = None
    output_cost_per_m: Optional[float] = None
    context_window: int = 0
    param_size_b: Optional[float] = None
    release_date: str = ""
    created_ts: float = 0.0
    date_snapshot: float = 0.0
    version_tuple: tuple[int, ...] = (0,)
    supports_tools: bool = False
    is_flash: bool = False
    vendor: str = ""
    source: str = "heuristic"

    def __post_init__(self):
        if not self.name:
            self.name = self.id

    @property
    def blended_cost_per_m(self) -> Optional[float]:
        """Effective USD cost per 1M tokens (3:1 input:output weighted for agentic tool loops)."""
        if self.is_free:
            return 0.0
        inp, out = self.input_cost_per_m, self.output_cost_per_m
        if inp is not None and out is not None:
            return round((3.0 * inp + out) / 4.0, 6)
        if inp is not None:
            return round(inp, 6)
        if out is not None:
            return round(out, 6)
        return None


# ─── Regex & Spec Extractors ────────────────────────────────────────────────


def is_free_model_slug(model_id: str) -> bool:
    """Detect if model identifier indicates a free tier model."""
    lower = model_id.lower()
    return (
        lower.endswith(":free")
        or "/free" in lower
        or "-free" in lower
        or ":free" in lower
        or lower.startswith("free-")
        or "free/" in lower
        or "stealth/union-alpha" in lower
    )


def is_flash_model(model_id: str, name: str = "") -> bool:
    """Detect if model is in the 'flash' / high-speed tier."""
    lower = f"{model_id} {name}".lower()
    return "flash" in lower or "haiku" in lower or "speed" in lower or "turbo" in lower


def extract_vendor(model_id: str) -> str:
    """Extract vendor/creator prefix from a model slug like 'google/gemini-2.5-flash'."""
    if "/" in model_id:
        return model_id.split("/", 1)[0].lower().strip()
    lower = model_id.lower()
    for prefix, vendor in (
        ("claude", "anthropic"),
        ("gpt-", "openai"),
        ("o1", "openai"),
        ("o3", "openai"),
        ("o4", "openai"),
        ("gemini", "google"),
        ("deepseek", "deepseek"),
        ("glm-", "z-ai"),
        ("kimi", "moonshotai"),
        ("minimax", "minimax"),
        ("grok", "xai"),
        ("qwen", "qwen"),
        ("llama", "meta-llama"),
        ("mistral", "mistralai"),
        ("mimo", "xiaomi"),
    ):
        if lower.startswith(prefix):
            return vendor
    return ""


def extract_param_size_b(model_id: str, name: str = "") -> Optional[float]:
    """Extract parameter size in billions from model slug or display name."""
    text = f" {model_id} {name} "

    m = _RE_MOE_PARAM.search(text)
    if m:
        try:
            return round(int(m.group(1)) * float(m.group(2)), 1)
        except (ValueError, TypeError):
            logger.debug("Failed parsing MoE param size from %s", model_id)

    for pattern in (_RE_MOE_ACTIVE_PARAM, _RE_B_PARAM):
        m = pattern.search(text)
        if m:
            try:
                return float(m.group(1))
            except (ValueError, TypeError):
                logger.debug("Failed parsing B param size from %s", model_id)

    m = _RE_QUALITATIVE_TIERS.search(text)
    if m:
        matched_term = (m.group(1) or m.group(2) or "").lower()
        if matched_term in _QUALITATIVE_TIER_DICT:
            return _QUALITATIVE_TIER_DICT[matched_term]

    return None


def extract_context_window_from_name(model_id: str, default: int = 0) -> int:
    """Extract context window in tokens from model slug."""
    text = f" {model_id} "
    m = _RE_CTX_MILLION.search(text)
    if m:
        try:
            val = float(m.group(1))
            if 0.1 <= val <= 32.0:
                return int(val * 1_000_000)
        except (ValueError, TypeError):
            logger.debug("Failed parsing M context from %s", model_id)

    m = _RE_CTX_THOUSAND.search(text)
    if m:
        try:
            val = int(m.group(1))
            if val in _K_POWER_OF_TWO:
                return _K_POWER_OF_TWO[val]
            if 4 <= val <= 2048:
                return val * 1000
        except (ValueError, TypeError):
            logger.debug("Failed parsing K context from %s", model_id)

    return default


def extract_version_tuple(model_id: str) -> tuple[int, ...]:
    """Extract version numbers (e.g. 3.3 or 2.5 or 1.5) from model ID."""
    m = _RE_VERSION_MULTI.search(model_id)
    if m:
        try:
            return tuple(int(p) for p in m.group(1).split("."))
        except (ValueError, TypeError):
            logger.debug("Failed parsing multi-part version from %s", model_id)
    m = _RE_VERSION_SINGLE.search(model_id)
    if m:
        try:
            return (int(m.group(1)),)
        except (ValueError, TypeError):
            logger.debug("Failed parsing single version from %s", model_id)
    return (0,)


def extract_date_snapshot(model_id: str) -> float:
    """Extract date snapshot from model ID (e.g. 20241022 or 0813)."""
    m = _RE_DATE_FULL.search(model_id)
    if m:
        try:
            return float(m.group(1) + m.group(2) + m.group(3))
        except (ValueError, TypeError):
            logger.debug("Failed parsing full date snapshot from %s", model_id)
    m = _RE_DATE_MONTH_DAY.search(model_id)
    if m:
        try:
            return 20240000.0 + float(m.group(1) + m.group(2))
        except (ValueError, TypeError):
            logger.debug("Failed parsing month/day snapshot from %s", model_id)
    return 0.0


def _parse_token_count_spec(raw_val: Any) -> int:
    """Parse context window values like 128000, '128k', '1m', '200000'."""
    if isinstance(raw_val, bool):
        return 0
    if isinstance(raw_val, (int, float)):
        return max(0, int(raw_val))
    s = str(raw_val or "").strip().lower()
    if not s:
        return 0
    if s.endswith("m"):
        try:
            return max(0, int(float(s[:-1]) * 1_000_000))
        except ValueError:
            return 0
    if s.endswith("k"):
        try:
            val = float(s[:-1])
            if int(val) in _K_POWER_OF_TWO and val == int(val):
                return _K_POWER_OF_TWO[int(val)]
            return max(0, int(val * 1000))
        except ValueError:
            return 0
    try:
        return max(0, int(float(s)))
    except ValueError:
        return 0


def _parse_param_size_spec(raw_val: Any) -> float:
    """Parse parameter size values like 70, '70b', '0.5B', 32.0."""
    if isinstance(raw_val, bool):
        return 0.0
    if isinstance(raw_val, (int, float)):
        return max(0.0, float(raw_val))
    s = str(raw_val or "").strip().lower()
    if not s:
        return 0.0
    if s.endswith("b"):
        s = s[:-1].strip()
    try:
        return max(0.0, float(s))
    except ValueError:
        return 0.0


def _parse_cost_spec(raw_val: Any) -> float:
    """Parse USD cost per 1M tokens such as 5, '5.0', '$2.50', '2.5/m', '3/1m'."""
    if isinstance(raw_val, bool):
        return 0.0
    if isinstance(raw_val, (int, float)):
        return max(0.0, float(raw_val))
    s = str(raw_val or "").strip().lower()
    if not s:
        return 0.0
    s = s.lstrip("$").strip()
    s = re.sub(r"\s*/\s*(?:1\s*m|1m|m|million|mtok)$", "", s).strip()
    s = s.rstrip("$").strip()
    try:
        return max(0.0, float(s))
    except ValueError:
        return 0.0


# ─── Criteria Parsing ───────────────────────────────────────────────────────


def _first_present(sources: tuple[dict[str, Any], ...], keys: tuple[str, ...]) -> tuple[bool, Any]:
    """Return ``(True, value)`` for the first key present in *sources*."""
    for src in sources:
        for key in keys:
            if key in src and src[key] is not None:
                return True, src[key]
    return False, None


def _apply_provider_dict_fields(
    criteria: FallbackCriteria, raw: dict[str, Any], raw_dict: dict[str, Any]
) -> None:
    """Apply provider, providers, exclude_providers, exclude_models, and switching flags."""
    sources = (raw_dict, raw)
    found, provider = _first_present(sources, ("model_provider", "provider"))
    if found and provider:
        if isinstance(provider, (list, tuple)):
            parsed = parse_provider_list(provider)
            if parsed:
                criteria.providers = parsed
                criteria.provider = parsed[0]
        else:
            prov_str = str(provider).strip().lower()
            if "," in prov_str or "|" in prov_str:
                parsed = parse_provider_list(prov_str)
                if len(parsed) > 1:
                    criteria.providers = parsed
                    criteria.provider = parsed[0]
                elif len(parsed) == 1:
                    criteria.provider = parsed[0]
            else:
                criteria.provider = normalize_provider_name(prov_str) or prov_str

    found_provs, provs_val = _first_present(sources, ("providers",))
    if found_provs and provs_val:
        parsed = parse_provider_list(provs_val)
        if parsed:
            criteria.providers = parsed
            if criteria.provider == "nous" and not provider:
                criteria.provider = parsed[0]

    found_excl, excl_val = _first_present(sources, ("exclude_providers", "exclude_provider"))
    if found_excl and excl_val:
        criteria.exclude_providers = parse_provider_list(excl_val)

    found_em, em_val = _first_present(sources, ("exclude_models", "exclude_model"))
    if found_em and em_val:
        if isinstance(em_val, str):
            criteria.exclude_models = tuple(m.strip() for m in re.split(r"[,|;]+", em_val) if m.strip())
        elif isinstance(em_val, (list, tuple, set)):
            criteria.exclude_models = tuple(str(m).strip() for m in em_val if str(m).strip())

    for attr, keys in (
        ("allow_provider_switch", ("allow_provider_switch", "switch_provider", "provider_switch")),
        ("prefer_current_provider", ("prefer_current_provider", "stay_on_current_provider")),
        ("one_per_provider", ("one_per_provider", "unique_providers", "diversify_providers")),
        ("exclude_primary_provider", ("exclude_primary_provider", "different_provider", "cross_provider_only")),
    ):
        ok, val = _first_present(sources, keys)
        if ok:
            setattr(criteria, attr, bool(val))

    ok_cur, cur_val = _first_present(sources, ("current_provider",))
    if ok_cur and cur_val:
        criteria.current_provider = normalize_provider_name(cur_val)


def _apply_filter_dict_fields(
    criteria: FallbackCriteria,
    raw: dict[str, Any],
    raw_dict: dict[str, Any],
    explicit_free_ref: list[bool],
) -> None:
    """Apply tier, cost, tool, flash, vendor, name_filter, context, param, and limit fields."""
    sources = (raw_dict, raw)
    if "sort_by" in raw_dict and raw_dict["sort_by"] is not None:
        criteria.sort_by = str(raw_dict["sort_by"]).strip().lower()

    ok_free, free_val = _first_present(sources, ("free", "free_only"))
    if ok_free:
        criteria.free_only = bool(free_val)
        explicit_free_ref[0] = True

    ok_paid, paid_val = _first_present(sources, ("paid_only", "exclude_free"))
    if ok_paid:
        criteria.paid_only = bool(paid_val)
        if criteria.paid_only:
            criteria.free_only = False
            explicit_free_ref[0] = True

    ok_cost, cost_val = _first_present(sources, ("max_cost", "max_price", "max_cost_per_m", "budget"))
    if ok_cost:
        criteria.max_cost = _parse_cost_spec(cost_val)

    ok_tools, tools_val = _first_present(sources, ("require_tools",))
    if ok_tools:
        criteria.require_tools = bool(tools_val)

    ok_flash, flash_val = _first_present((raw_dict,), ("flash", "flash_only"))
    if ok_flash:
        criteria.flash_only = bool(flash_val)

    ok_filter, nf_val = _first_present((raw_dict,), ("filter", "name_filter", "pattern"))
    if ok_filter and nf_val:
        criteria.name_filter = str(nf_val).strip().lower()

    ok_vendor, v_val = _first_present((raw_dict,), ("vendor", "lab"))
    if ok_vendor and v_val:
        criteria.vendor = str(v_val).strip().lower()

    for attr, keys, parser in (
        ("min_context", ("min_context", "min_ctx", "min_context_window"), _parse_token_count_spec),
        ("max_context", ("max_context", "max_ctx", "max_context_window"), _parse_token_count_spec),
        ("min_params", ("min_params", "min_params_b", "min_parameter_count"), _parse_param_size_spec),
        ("max_params", ("max_params", "max_params_b", "max_parameter_count"), _parse_param_size_spec),
    ):
        ok, val = _first_present(sources, keys)
        if ok:
            setattr(criteria, attr, parser(val))

    ok_lim, lim_val = _first_present(sources, ("max_candidates", "limit"))
    if ok_lim:
        try:
            criteria.max_candidates = max(1, int(lim_val))
        except (ValueError, TypeError):
            logger.debug("Invalid max_candidates value %r ignored", lim_val)


def _apply_dict_reasoning_effort(
    criteria: FallbackCriteria, raw: dict[str, Any], raw_dict: dict[str, Any]
) -> None:
    """Extract and assign reasoning effort setting from dictionary, preserving False and None."""
    found, reasoning = _first_present((raw_dict, raw), ("reasoning_effort", "thinking", "thinking_effort", "reasoning"))
    if not found:
        return
    if isinstance(reasoning, bool):
        criteria.reasoning_effort = "none" if not reasoning else "default"
    elif isinstance(reasoning, str):
        criteria.reasoning_effort = reasoning.strip().lower()


def _apply_dict_fields(
    criteria: FallbackCriteria,
    raw: dict[str, Any],
    raw_dict: dict[str, Any],
    explicit_free_ref: list[bool],
) -> None:
    """Apply dictionary fields to criteria object."""
    _apply_provider_dict_fields(criteria, raw, raw_dict)
    _apply_filter_dict_fields(criteria, raw, raw_dict, explicit_free_ref)
    _apply_dict_reasoning_effort(criteria, raw, raw_dict)


def _apply_shorthand_sort(criteria: FallbackCriteria, cleaned: str, parts: set[str]) -> None:
    """Resolve primary sort_by strategy from shorthand tokens."""
    if any(k in cleaned for k in ("greatest_context", "largest_context", "max_context_window", "longest_context")) or (
        "max_context" in cleaned and not re.search(r"max_context[:=]\d", cleaned)
    ):
        criteria.sort_by = "greatest_context"
    elif any(k in cleaned for k in ("smallest", "smallest_model", "fewest_parameters")) or (
        "min_params" in cleaned and not re.search(r"min_params[:=]\d", cleaned)
    ):
        criteria.sort_by = "smallest"
    elif any(k in cleaned for k in ("cheapest", "lowest_cost", "lowest_price", "min_cost")) or ("budget" in parts):
        criteria.sort_by = "cheapest"
    elif any(k in cleaned for k in ("latest_flash", "newest_flash")):
        criteria.sort_by = "latest_flash"
        criteria.flash_only = True
    elif any(k in cleaned for k in ("latest", "newest", "recent", "most_recent")):
        criteria.sort_by = "latest"
    elif any(k in cleaned for k in ("provider_preference", "preferred_provider", "by_provider")):
        criteria.sort_by = "provider_preference"
    elif any(
        k in cleaned
        for k in (
            "largest_parameter_count", "largest_parameters", "largest_params",
            "largest_param", "largest", "largest_model", "largest_size",
        )
    ) or ("max_params" in cleaned and not re.search(r"max_params[:=]\d", cleaned)):
        criteria.sort_by = "largest_parameter_count"
    elif criteria.flash_only:
        criteria.sort_by = "latest_flash"


def _apply_shorthand_tokens(
    criteria: FallbackCriteria, cleaned: str, explicit_free_ref: list[bool]
) -> None:
    """Parse shorthand tokens after key-value specifiers have been extracted."""
    parts = set(_RE_SHORTHAND_SPLIT.split(cleaned))

    if "free" in parts:
        criteria.free_only = True
        explicit_free_ref[0] = True
    elif "paid_fallback" in cleaned:
        criteria.paid_only = True
        criteria.free_only = False
        criteria.exclude_primary_provider = True
        criteria.one_per_provider = True
        explicit_free_ref[0] = True
    elif "paid_only" in cleaned or "exclude_free" in cleaned:
        criteria.paid_only = True
        criteria.free_only = False
        explicit_free_ref[0] = True
    elif "paid" in parts or "any_tier" in parts or "all_tiers" in parts:
        criteria.free_only = False
        explicit_free_ref[0] = True

    if "one_per_provider" in cleaned or "unique_providers" in cleaned:
        criteria.one_per_provider = True
    if any(k in cleaned for k in ("exclude_primary_provider", "different_provider", "cross_provider_only")):
        criteria.exclude_primary_provider = True
    if "flash" in parts:
        criteria.flash_only = True
    if "tools" in parts or "require_tools" in parts:
        criteria.require_tools = True
    elif "no_tools" in parts:
        criteria.require_tools = False

    _apply_shorthand_sort(criteria, cleaned, parts)


def _strip_regex_match(text: str, pattern: str) -> tuple[str, Optional[re.Match[str]]]:
    """Search *pattern* in *text*; if matched, replace it with a space and return the match."""
    m = re.search(pattern, text)
    if not m:
        return text, None
    return text[: m.start()] + " " + text[m.end() :], m


def _apply_shorthand_provider_kvs(criteria: FallbackCriteria, cleaned: str) -> str:
    """Extract provider-related key:value pairs from shorthand text."""
    cleaned, m = _strip_regex_match(cleaned, r"(?:model_providers|providers)[:=]([a-zA-Z0-9_,\-|]+)")
    if m:
        provs = parse_provider_list(m.group(1))
        if provs:
            criteria.providers = provs
            criteria.provider = provs[0]

    cleaned, m = _strip_regex_match(cleaned, r"(?<![a-z_])(?:model_provider|provider)[:=]([a-zA-Z0-9_,\-|:]+)")
    if m:
        raw_p = m.group(1).strip().rstrip(",|")
        if "," in raw_p or "|" in raw_p:
            provs = parse_provider_list(raw_p)
            if len(provs) > 1:
                criteria.providers = provs
                criteria.provider = provs[0]
            elif len(provs) == 1:
                criteria.provider = provs[0]
        else:
            criteria.provider = normalize_provider_name(raw_p) or raw_p

    cleaned, m = _strip_regex_match(cleaned, r"(?:exclude_providers|exclude_provider)[:=]([a-zA-Z0-9_,\-|]+)")
    if m:
        criteria.exclude_providers = parse_provider_list(m.group(1))

    for attr, pat in (
        ("allow_provider_switch", r"(?:switch_provider|allow_provider_switch)[:=](true|false|yes|no|1|0)"),
        ("prefer_current_provider", r"(?:prefer_current_provider)[:=](true|false|yes|no|1|0)"),
        ("one_per_provider", r"(?:one_per_provider|unique_providers|diversify_providers)[:=](true|false|yes|no|1|0)"),
        ("exclude_primary_provider", r"(?:exclude_primary_provider|different_provider|cross_provider_only)[:=](true|false|yes|no|1|0)"),
    ):
        cleaned, m = _strip_regex_match(cleaned, pat)
        if m:
            setattr(criteria, attr, m.group(1) in ("true", "yes", "1"))
    return cleaned


def _apply_shorthand_string(
    criteria: FallbackCriteria, token: str, explicit_free_ref: list[bool]
) -> None:
    """Parse shorthand strings like 'largest_parameter_count_free' or 'provider:anthropic,openai cheapest'."""
    cleaned = _apply_shorthand_provider_kvs(criteria, token.lower().strip())

    cleaned, m = _strip_regex_match(cleaned, r"(?:free_only|free)[:=](true|false|yes|no|1|0)")
    if m:
        criteria.free_only = m.group(1) in ("true", "yes", "1")
        explicit_free_ref[0] = True

    cleaned, m = _strip_regex_match(cleaned, r"(?:paid_only|exclude_free)[:=](true|false|yes|no|1|0)")
    if m:
        val = m.group(1) in ("true", "yes", "1")
        criteria.paid_only = val
        if val:
            criteria.free_only = False
            explicit_free_ref[0] = True

    cleaned, m = _strip_regex_match(
        cleaned,
        r"(?:max_cost_per_m|max_cost|max_price|budget)[:=]\$?([0-9]+(?:\.[0-9]+)?)(?:\s*/\s*(?:1\s*m|1m|m|million|mtok))?",
    )
    if m:
        criteria.max_cost = _parse_cost_spec(m.group(1))

    cleaned, m = _strip_regex_match(cleaned, r"(?:require_tools|tools)[:=](true|false|yes|no|1|0)")
    if m:
        criteria.require_tools = m.group(1) in ("true", "yes", "1")

    for attr, pat, fn in (
        ("vendor", r"(?:vendor|lab)[:=]([a-zA-Z0-9_\-]+)", lambda s: s.lower().strip()),
        ("name_filter", r"(?:filter|pattern|name_filter)[:=]([a-zA-Z0-9_\-\.\*]+)", lambda s: s.lower().strip()),
        ("min_context", r"(?:min_ctx|min_context)[:=]([0-9]+(?:\.[0-9]+)?[kmKM]?)", _parse_token_count_spec),
        ("max_context", r"(?:max_ctx|max_context)[:=]([0-9]+(?:\.[0-9]+)?[kmKM]?)", _parse_token_count_spec),
        ("min_params", r"(?:min_params|min_param)[:=]([0-9]+(?:\.[0-9]+)?[bB]?)", _parse_param_size_spec),
        ("max_params", r"(?:max_params|max_param)[:=]([0-9]+(?:\.[0-9]+)?[bB]?)", _parse_param_size_spec),
        ("reasoning_effort", r"(?:reasoning_effort|reasoning|thinking)[:=]([a-zA-Z0-9_\-]+)", lambda s: s.lower().strip()),
    ):
        cleaned, m = _strip_regex_match(cleaned, pat)
        if m:
            setattr(criteria, attr, fn(m.group(1)))

    prefix_match = re.match(r"^([a-z0-9\-]+)[:_](.+)$", cleaned.strip())
    if prefix_match and prefix_match.group(1) in _SHORTHAND_PROVIDER_PREFIXES:
        cand_prefix = prefix_match.group(1)
        criteria.provider = normalize_provider_name(cand_prefix) or cand_prefix
        cleaned = prefix_match.group(2).strip()

    _apply_shorthand_tokens(criteria, cleaned, explicit_free_ref)


def _apply_paid_first_default(criteria: FallbackCriteria, explicit_free: bool) -> None:
    """Allow paid models by default when targeting paid-first or multi-provider pools without explicit 'free'."""
    if explicit_free:
        return
    norm_prov = normalize_provider_name(criteria.provider)
    if norm_prov in PAID_FIRST_PROVIDERS or norm_prov in MULTI_PROVIDER_TOKENS or bool(criteria.providers):
        criteria.free_only = False


def parse_fallback_criteria(raw: Any) -> FallbackCriteria:
    """Parse FallbackCriteria from dict, string, or entry.

    Supports single-provider rules (defaulting to Nous free models), multi-provider lists
    (``providers: [anthropic, openai, gemini]`` or ``provider: existing``), paid/cost filters
    (``paid_only``, ``max_cost``, ``sort_by: cheapest``), and cross-provider diversity
    (``one_per_provider``, ``exclude_primary_provider``).
    """
    if isinstance(raw, FallbackCriteria):
        return raw

    criteria = FallbackCriteria()
    explicit_free_ref = [False]

    if isinstance(raw, dict):
        raw_dict = raw.get("criteria") if isinstance(raw.get("criteria"), dict) else raw
        raw_heuristic = str(
            raw.get("heuristic")
            or (raw.get("criteria") if isinstance(raw.get("criteria"), str) else "")
            or raw_dict.get("sort_by")
            or ""
        ).strip()
        criteria.raw_heuristic = raw_heuristic

        if raw_heuristic:
            _apply_shorthand_string(criteria, raw_heuristic, explicit_free_ref)

        _apply_dict_fields(criteria, raw, raw_dict, explicit_free_ref)

        model_str = str(raw.get("model") or "").strip()
        if model_str.startswith(("auto:", "heuristic:", "criteria:")):
            _apply_shorthand_string(criteria, model_str, explicit_free_ref)

        _apply_paid_first_default(criteria, explicit_free_ref[0])
        return criteria

    if isinstance(raw, str):
        criteria.raw_heuristic = raw
        _apply_shorthand_string(criteria, raw, explicit_free_ref)
        _apply_paid_first_default(criteria, explicit_free_ref[0])
        return criteria

    return criteria


# ─── Verified Metadata Enrichment (Preserving N3, N5, F10) ──────────────────


def _apply_openrouter_pricing(meta: ModelCandidateMetadata, pricing: Any) -> None:
    """Populate per-1M token costs and free flag from OpenRouter per-token pricing dict."""
    if not isinstance(pricing, dict):
        return
    try:
        raw_p = pricing.get("prompt")
        raw_c = pricing.get("completion")
        p_val = float(raw_p) if raw_p is not None and raw_p != "" else None
        c_val = float(raw_c) if raw_c is not None and raw_c != "" else None
        if p_val is not None and p_val >= 0:
            meta.input_cost_per_m = round(p_val * 1_000_000.0, 6)
        if c_val is not None and c_val >= 0:
            meta.output_cost_per_m = round(c_val * 1_000_000.0, 6)
        if p_val is not None and c_val is not None and p_val == 0.0 and c_val == 0.0:
            meta.is_free = True
    except (ValueError, TypeError):
        logger.debug("OpenRouter pricing parse skipped for %s", meta.id)


def _enrich_from_raw_item(meta: ModelCandidateMetadata, model_id: str, raw_item: dict[str, Any]) -> None:
    """Extract metadata from raw OpenRouter API payload."""
    meta.name = str(raw_item.get("name") or model_id)
    if raw_item.get("context_length"):
        try:
            meta.context_window = int(raw_item["context_length"])
        except (ValueError, TypeError):
            logger.debug("Invalid context_length on %s", model_id)
    if raw_item.get("created"):
        try:
            meta.created_ts = float(raw_item["created"])
        except (ValueError, TypeError):
            logger.debug("Invalid created timestamp on %s", model_id)
    _apply_openrouter_pricing(meta, raw_item.get("pricing"))
    params = raw_item.get("supported_parameters")
    if isinstance(params, list):
        meta.supports_tools = "tools" in params
    if is_flash_model(model_id, meta.name):
        meta.is_flash = True
    if not meta.param_size_b:
        meta.param_size_b = extract_param_size_b(model_id, meta.name)
    meta.source = "openrouter_api"


def _enrich_from_openrouter_cache(meta: ModelCandidateMetadata, model_id: str) -> None:
    """Query cached OpenRouter metadata catalog."""
    try:
        from agent.model_metadata import fetch_model_metadata

        catalog = fetch_model_metadata()
        entry = catalog.get(model_id) or catalog.get(model_id.split("/", 1)[-1])
        if not isinstance(entry, dict):
            return
        meta.name = str(entry.get("name") or model_id)
        if entry.get("context_length"):
            try:
                meta.context_window = int(entry["context_length"])
            except (ValueError, TypeError):
                logger.debug("Invalid cached context_length on %s", model_id)
        _apply_openrouter_pricing(meta, entry.get("pricing"))
        params = entry.get("supported_parameters")
        if isinstance(params, list):
            meta.supports_tools = "tools" in params
        elif entry.get("tools") is not None:
            meta.supports_tools = bool(entry.get("tools"))
        meta.source = "openrouter_cache"
    except Exception as exc:
        logger.debug("OpenRouter cache lookup failed for %s: %s", model_id, exc, exc_info=True)


def _enrich_from_nous_pricing(meta: ModelCandidateMetadata, model_id: str) -> None:
    """Query Nous Portal pricing tables."""
    try:
        from hermes_cli import models_pricing as mp
        from hermes_cli.models import _is_model_free

        pricing = mp.get_pricing_for_provider("nous") or {}
        entry = pricing.get(model_id)
        if isinstance(entry, dict):
            if (
                entry.get("tools") is not False
                and not entry.get("generation")
                and not model_id.startswith(
                    ("voyageai/", "sentence-transformers/", "thenlper/", "baai/", "intfloat/")
                )
            ):
                meta.supports_tools = True
            for dst, key in (("input_cost_per_m", "input"), ("output_cost_per_m", "output")):
                if getattr(meta, dst) is None and entry.get(key) is not None:
                    try:
                        val = float(entry[key])
                        if val >= 0:
                            setattr(meta, dst, round(val, 6))
                    except (ValueError, TypeError):
                        logger.debug("Non-numeric Nous %s price for %s", key, model_id)
            meta.source = "nous_pricing"
        if _is_model_free(model_id, pricing):
            meta.is_free = True
    except Exception as exc:
        logger.debug("Nous pricing lookup failed for %s: %s", model_id, exc, exc_info=True)


def _parse_release_date_ts(release_date: str) -> float:
    """Convert YYYY-MM-DD release date to UTC POSIX timestamp, or 0.0 on failure."""
    try:
        parts = [int(p) for p in release_date.split("-") if p.isdigit()]
        if len(parts) >= 3:
            return datetime.datetime(parts[0], parts[1], parts[2], tzinfo=datetime.UTC).timestamp()
    except (ValueError, TypeError):
        logger.debug("Unparseable release_date %r", release_date)
    return 0.0


def _enrich_from_models_dev(meta: ModelCandidateMetadata, model_id: str, provider: str) -> None:
    """Query models.dev static registry for context, release date, cost, and tool support."""
    try:
        from agent.models_dev import get_model_info

        m_info = get_model_info(provider, model_id)
        if m_info is None:
            return
        if m_info.name:
            meta.name = m_info.name
        if m_info.context_window and m_info.context_window > meta.context_window:
            meta.context_window = m_info.context_window
        if m_info.release_date:
            meta.release_date = m_info.release_date
            ts = _parse_release_date_ts(m_info.release_date)
            if ts:
                meta.created_ts = ts
        if m_info.has_cost_data():
            if m_info.cost_input >= 0 and meta.input_cost_per_m is None:
                meta.input_cost_per_m = round(float(m_info.cost_input), 6)
            if m_info.cost_output >= 0 and meta.output_cost_per_m is None:
                meta.output_cost_per_m = round(float(m_info.cost_output), 6)
            if m_info.cost_input == 0 and m_info.cost_output == 0:
                meta.is_free = True
        if m_info.tool_call is not None:
            meta.supports_tools = m_info.tool_call
        if meta.source == "heuristic":
            meta.source = "models_dev"
    except Exception as exc:
        logger.debug("models.dev lookup failed for %s: %s", model_id, exc, exc_info=True)


def _resolve_positive_context_window(model_id: str, provider: str, base_url: str) -> int:
    """Resolve verified context window via agent.model_metadata without synthetic 8k/256k guesses."""
    try:
        from agent.model_metadata import (
            DEFAULT_CONTEXT_LENGTHS,
            _config_override_context_length,
            _longest_key_match,
            _resolve_endpoint_context_length,
            _resolve_provider_aware_context_length,
        )

        ctx = _config_override_context_length(model_id, base_url, provider, None)
        if ctx is None and base_url:
            ctx = _resolve_endpoint_context_length(model_id, base_url)
        if ctx is None:
            ctx = _resolve_provider_aware_context_length(model_id, base_url, "", provider, provider)
        if ctx is None:
            hit = _longest_key_match(DEFAULT_CONTEXT_LENGTHS, model_id.lower())
            if hit:
                ctx = hit[1]
        return int(ctx) if ctx and ctx > 0 else 0
    except Exception as exc:
        logger.debug("Context length positive resolution failed for %s (%s): %s", model_id, provider, exc, exc_info=True)
        return 0


def enrich_model_metadata(
    model_id: str,
    provider: str = "openrouter",
    raw_item: Optional[dict[str, Any]] = None,
    base_url: str = "",
) -> ModelCandidateMetadata:
    """Gather multi-tier metadata for a model candidate from verified API, registry, and heuristics."""
    provider_norm = normalize_provider_name(provider) or provider
    meta = ModelCandidateMetadata(id=model_id, provider=provider_norm)

    meta.vendor = extract_vendor(model_id) or provider_norm
    meta.is_flash = is_flash_model(model_id)
    meta.param_size_b = extract_param_size_b(model_id)
    meta.context_window = extract_context_window_from_name(model_id, default=0)
    meta.version_tuple = extract_version_tuple(model_id)
    meta.date_snapshot = extract_date_snapshot(model_id)
    meta.is_free = is_free_model_slug(model_id)

    if isinstance(raw_item, dict):
        _enrich_from_raw_item(meta, model_id, raw_item)
        if meta.is_free:
            meta.input_cost_per_m = 0.0
            meta.output_cost_per_m = 0.0
        return meta

    if provider_norm == "openrouter":
        _enrich_from_openrouter_cache(meta, model_id)
    elif provider_norm in ("nous", "nousresearch", "nous-portal"):
        _enrich_from_nous_pricing(meta, model_id)

    _enrich_from_models_dev(meta, model_id, provider_norm)

    if meta.context_window <= 0:
        ctx = _resolve_positive_context_window(model_id, provider_norm, base_url)
        if ctx > 0:
            meta.context_window = ctx

    if meta.is_free:
        meta.input_cost_per_m = 0.0
        meta.output_cost_per_m = 0.0

    return meta


# ─── Candidate Gathering and Caching (Profile-Scoped F8 + Negative N8) ──────


_CANDIDATE_CACHE: dict[tuple[str, str, str], tuple[float, list[ModelCandidateMetadata]]] = {}
_CANDIDATE_CACHE_TTL = 300.0  # 5 minutes
_CANDIDATE_NEGATIVE_CACHE_TTL = 30.0  # 30 seconds for empty results


def clear_candidate_cache() -> None:
    """Clear the candidate models in-memory cache (for testing or manual refresh)."""
    _CANDIDATE_CACHE.clear()


def _gather_nous_candidates(provider_norm: str, force_refresh: bool = False) -> dict[str, ModelCandidateMetadata]:
    """Gather candidates for Nous Research Portal."""
    candidates_by_id: dict[str, ModelCandidateMetadata] = {}
    try:
        from hermes_cli import models_pricing as mp
        from hermes_cli.models import _is_model_free, provider_model_ids

        mids = list(provider_model_ids("nous", force_refresh=force_refresh) or [])
        pricing = mp.get_pricing_for_provider("nous") or {}
        for mid in pricing:
            if mid not in mids and _is_model_free(mid, pricing):
                mids.append(mid)
        for mid in mids:
            cand = enrich_model_metadata(mid, provider="nous")
            if _is_model_free(mid, pricing):
                cand.is_free = True
                cand.input_cost_per_m = 0.0
                cand.output_cost_per_m = 0.0
            candidates_by_id[mid] = cand
    except Exception as exc:
        logger.debug("Nous catalog probe failed in fallback heuristics: %s", exc, exc_info=True)
    return candidates_by_id


def _load_openrouter_live_catalog(provider_norm: str) -> dict[str, ModelCandidateMetadata]:
    candidates_by_id: dict[str, ModelCandidateMetadata] = {}
    try:
        from hermes_cli.models import (
            _OPENROUTER_CATALOG_URL,
            _fetch_live_catalog_index,
            _urlopen_model_catalog_request,
        )

        live = _fetch_live_catalog_index(_OPENROUTER_CATALOG_URL, 6.0, _urlopen_model_catalog_request)
        if live is not None:
            live_items, _ = live
            for item in live_items:
                if isinstance(item, dict):
                    mid = str(item.get("id") or "").strip()
                    if mid:
                        candidates_by_id[mid] = enrich_model_metadata(mid, provider=provider_norm, raw_item=item)
    except Exception as exc:
        logger.debug("Live OpenRouter catalog probe failed: %s", exc, exc_info=True)
    return candidates_by_id


def _load_openrouter_static_catalog(provider_norm: str) -> dict[str, ModelCandidateMetadata]:
    candidates_by_id: dict[str, ModelCandidateMetadata] = {}
    try:
        from hermes_cli.models_catalog_static import OPENROUTER_MODELS

        for mid, desc in OPENROUTER_MODELS:
            cand = enrich_model_metadata(mid, provider=provider_norm)
            if desc == "free" or mid.endswith(":free"):
                cand.is_free = True
                cand.input_cost_per_m = 0.0
                cand.output_cost_per_m = 0.0
            candidates_by_id[mid] = cand
    except Exception as exc:
        logger.debug("Static OpenRouter catalog probe failed: %s", exc, exc_info=True)
    return candidates_by_id


def _load_openrouter_disk_catalog(provider_norm: str) -> dict[str, ModelCandidateMetadata]:
    candidates_by_id: dict[str, ModelCandidateMetadata] = {}
    try:
        from hermes_cli._startup_fast import project_root_str

        for p in (
            Path(project_root_str()) / "website" / "static" / "api" / "model-catalog.json",
            get_hermes_home() / "cache" / "model_catalog.json",
        ):
            if not p.is_file():
                continue
            with open(p, "r", encoding="utf-8-sig") as fh:
                data = json.load(fh)
            m_list = data.get("providers", {}).get("openrouter", {}).get("models", [])
            for item in m_list:
                mid = str(item.get("id") or "").strip()
                if mid and mid not in candidates_by_id:
                    cand = enrich_model_metadata(mid, provider=provider_norm)
                    if ":free" in mid or "free" in str(item.get("description") or "").lower():
                        cand.is_free = True
                        cand.input_cost_per_m = 0.0
                        cand.output_cost_per_m = 0.0
                    candidates_by_id[mid] = cand
            if candidates_by_id:
                break
    except Exception as exc:
        logger.debug("OpenRouter disk catalog load failed: %s", exc, exc_info=True)
    return candidates_by_id


def _gather_openrouter_candidates(provider_norm: str, force_refresh: bool = False) -> dict[str, ModelCandidateMetadata]:
    """Gather candidates for OpenRouter through live API, verified static catalog, or disk cache (no synthetic fallback)."""
    candidates_by_id = _load_openrouter_live_catalog(provider_norm)
    if not candidates_by_id:
        candidates_by_id = _load_openrouter_static_catalog(provider_norm)
    if not candidates_by_id:
        candidates_by_id = _load_openrouter_disk_catalog(provider_norm)
    return candidates_by_id


def _gather_generic_candidates(
    provider_norm: str, base_url: str = "", force_refresh: bool = False
) -> dict[str, ModelCandidateMetadata]:
    """Gather candidate models for an arbitrary or custom provider via Hermes registries."""
    candidates_by_id: dict[str, ModelCandidateMetadata] = {}
    try:
        from hermes_cli.models import provider_model_ids

        model_ids = provider_model_ids(provider_norm, force_refresh=force_refresh) or []
        for mid in model_ids:
            if mid and mid not in candidates_by_id:
                candidates_by_id[mid] = enrich_model_metadata(mid, provider=provider_norm, base_url=base_url)
    except Exception as exc:
        logger.debug("Generic provider model probe failed: %s", exc, exc_info=True)

    if not candidates_by_id:
        try:
            from hermes_cli.models_catalog_static import _PROVIDER_MODELS

            for mid in _PROVIDER_MODELS.get(provider_norm, []):
                if mid and mid not in candidates_by_id:
                    candidates_by_id[mid] = enrich_model_metadata(mid, provider=provider_norm, base_url=base_url)
        except Exception as exc:
            logger.debug("Static provider model fallback failed: %s", exc, exc_info=True)

    return candidates_by_id


def get_candidate_models(
    provider: str = "nous",
    base_url: str | None = "",
    force_refresh: bool = False,
    *,
    config: Optional[dict[str, Any]] = None,
    providers: Optional[tuple[str, ...] | list[str]] = None,
) -> list[ModelCandidateMetadata]:
    """Gather candidate models for one or more providers, enriched with metadata. Defaults to 'nous'."""
    provider_raw = (provider or "nous").strip().lower()
    provider_norm = normalize_provider_name(provider_raw) or provider_raw

    target_providers: list[str] = []
    if providers:
        target_providers = list(parse_provider_list(providers))
    elif "," in provider_raw or "|" in provider_raw:
        target_providers = list(parse_provider_list(provider_raw))
    elif provider_norm in MULTI_PROVIDER_TOKENS:
        target_providers = discover_existing_providers(config=config)

    if len(target_providers) > 1 or (provider_norm in MULTI_PROVIDER_TOKENS):
        combined: list[ModelCandidateMetadata] = []
        for tprov in target_providers:
            combined.extend(
                get_candidate_models(provider=tprov, base_url=base_url, force_refresh=force_refresh, config=config)
            )
        return combined

    if len(target_providers) == 1:
        provider_norm = target_providers[0]

    home_key = hermes_home_key()
    base_url_norm = (base_url or "").strip()
    cache_key = (home_key, provider_norm, base_url_norm)
    now = time.monotonic()

    if not force_refresh and cache_key in _CANDIDATE_CACHE:
        cached_ts, cached_candidates = _CANDIDATE_CACHE[cache_key]
        ttl = _CANDIDATE_CACHE_TTL if cached_candidates else _CANDIDATE_NEGATIVE_CACHE_TTL
        if now - cached_ts < ttl:
            return cached_candidates

    candidates_by_id: dict[str, ModelCandidateMetadata] = {}
    if provider_norm in ("nous", "nousresearch", "nous-portal"):
        candidates_by_id.update(_gather_nous_candidates(provider_norm, force_refresh))
    elif provider_norm == "openrouter":
        candidates_by_id.update(_gather_openrouter_candidates(provider_norm, force_refresh))
    else:
        candidates_by_id.update(_gather_generic_candidates(provider_norm, base_url_norm, force_refresh))

    res = list(candidates_by_id.values())
    _CANDIDATE_CACHE[cache_key] = (now, res)
    return res


# ─── Candidate Ranking and Sorting ──────────────────────────────────────────


def _key_largest_params(c: ModelCandidateMetadata) -> tuple[Any, ...]:
    size_val = c.param_size_b if c.param_size_b is not None else 1.0
    return (size_val, c.context_window, c.created_ts, c.date_snapshot, c.version_tuple)


def _key_greatest_context(c: ModelCandidateMetadata) -> tuple[Any, ...]:
    return (
        c.context_window,
        c.param_size_b if c.param_size_b is not None else 1.0,
        c.created_ts,
        c.date_snapshot,
        c.version_tuple,
    )


def _key_smallest(c: ModelCandidateMetadata) -> tuple[Any, ...]:
    return (
        -(c.param_size_b if c.param_size_b is not None and c.param_size_b > 0 else 999999.0),
        -c.context_window,
    )


def _key_latest(c: ModelCandidateMetadata) -> tuple[Any, ...]:
    has_date = bool(c.created_ts or c.date_snapshot)
    return (
        c.created_ts,
        c.date_snapshot,
        c.version_tuple if has_date else (0,),
        c.param_size_b if c.param_size_b is not None else 1.0,
        c.context_window,
    )


def _key_latest_flash(c: ModelCandidateMetadata) -> tuple[Any, ...]:
    has_date = bool(c.created_ts or c.date_snapshot)
    return (
        1 if c.is_flash else 0,
        c.created_ts,
        c.date_snapshot,
        c.version_tuple if has_date else (0,),
        c.param_size_b if c.param_size_b is not None else 1.0,
        c.context_window,
    )


def _key_cheapest(c: ModelCandidateMetadata) -> tuple[Any, ...]:
    cost = c.blended_cost_per_m
    return (
        1 if cost is not None else 0,
        -cost if cost is not None else -999999.0,
        c.param_size_b if c.param_size_b is not None else 1.0,
        c.context_window,
        c.created_ts,
    )


_SORT_KEY_DISPATCH: dict[str, Callable[[ModelCandidateMetadata], tuple[Any, ...]]] = {
    "largest_parameter_count": _key_largest_params,
    "largest_parameters": _key_largest_params,
    "largest_params": _key_largest_params,
    "largest": _key_largest_params,
    "largest_size": _key_largest_params,
    "max_params": _key_largest_params,
    "params": _key_largest_params,
    "greatest_context": _key_greatest_context,
    "largest_context": _key_greatest_context,
    "max_context": _key_greatest_context,
    "longest_context": _key_greatest_context,
    "context": _key_greatest_context,
    "smallest": _key_smallest,
    "smallest_parameters": _key_smallest,
    "smallest_size": _key_smallest,
    "min_params": _key_smallest,
    "latest": _key_latest,
    "newest": _key_latest,
    "most_recent": _key_latest,
    "recency": _key_latest,
    "latest_flash": _key_latest_flash,
    "provider_preference": _key_largest_params,
    "provider": _key_largest_params,
    "preferred_provider": _key_largest_params,
    "cheapest": _key_cheapest,
    "lowest_cost": _key_cheapest,
    "cost": _key_cheapest,
    "budget": _key_cheapest,
    "price": _key_cheapest,
}


def _provider_preference_score(cand: ModelCandidateMetadata, criteria: FallbackCriteria) -> int:
    """Compute a higher-is-better score for a candidate's provider based on criteria.providers or default order."""
    c_prov = normalize_provider_name(cand.provider)
    if not c_prov:
        return 0
    order = criteria.providers if criteria.providers else DEFAULT_PROVIDER_ORDER
    return len(order) - order.index(c_prov) if c_prov in order else 0


def _candidate_matches_provider_filters(
    cand: ModelCandidateMetadata,
    criteria: FallbackCriteria,
    allowed_provs: set[str],
    excluded_provs: set[str],
    excluded_models: set[str],
    current_prov_norm: str,
) -> bool:
    """Return True if *cand* passes provider, primary-exclusion, and excluded-model filters."""
    cand_prov = normalize_provider_name(cand.provider)
    if cand_prov:
        if excluded_provs and cand_prov in excluded_provs:
            return False
        if criteria.exclude_primary_provider and current_prov_norm and cand_prov == current_prov_norm:
            return False
        if not criteria.allow_provider_switch and current_prov_norm and cand_prov != current_prov_norm:
            return False
        if allowed_provs and cand_prov not in allowed_provs:
            return False
    if excluded_models:
        cid_lower = cand.id.lower()
        qualified_lower = f"{cand_prov}/{cid_lower}" if cand_prov else cid_lower
        for pat in excluded_models:
            if cid_lower == pat or qualified_lower == pat or fnmatch.fnmatch(cid_lower, pat) or fnmatch.fnmatch(qualified_lower, pat):
                return False
    return True


def _candidate_matches_capability_filters(
    cand: ModelCandidateMetadata, criteria: FallbackCriteria
) -> bool:
    """Return True if *cand* passes tier, cost, tool, flash, vendor, name, context, and param filters."""
    if criteria.free_only and not cand.is_free:
        return False
    if criteria.paid_only and cand.is_free:
        return False
    if criteria.max_cost > 0:
        blended_cost = cand.blended_cost_per_m
        if blended_cost is None or blended_cost > criteria.max_cost:
            return False
    if criteria.require_tools and not cand.supports_tools:
        return False
    if criteria.flash_only and not cand.is_flash:
        return False
    if criteria.vendor and criteria.vendor.lower() != cand.vendor.lower():
        return False
    if criteria.name_filter:
        name_lower = f"{cand.id} {cand.name}".lower()
        if not fnmatch.fnmatch(name_lower, f"*{criteria.name_filter.lower()}*"):
            return False
    if criteria.min_context > 0 and cand.context_window < criteria.min_context:
        return False
    if criteria.max_context > 0 and cand.context_window > criteria.max_context:
        return False
    if criteria.min_params > 0 and (cand.param_size_b is None or cand.param_size_b < criteria.min_params):
        return False
    if criteria.max_params > 0 and (cand.param_size_b is None or cand.param_size_b > criteria.max_params):
        return False
    return True


def filter_and_rank_candidates(
    candidates: list[ModelCandidateMetadata],
    criteria: FallbackCriteria,
) -> list[ModelCandidateMetadata]:
    """Filter candidate models and sort them by the specified heuristic (including provider parameters)."""
    allowed_provs = (
        {p for p in criteria.providers if p not in MULTI_PROVIDER_TOKENS}
        if criteria.providers
        else set()
    )
    excluded_provs = set(criteria.exclude_providers) if criteria.exclude_providers else set()
    excluded_models = {m.lower() for m in criteria.exclude_models} if criteria.exclude_models else set()
    current_prov_norm = normalize_provider_name(criteria.current_provider)

    filtered = [
        cand
        for cand in candidates
        if _candidate_matches_provider_filters(
            cand, criteria, allowed_provs, excluded_provs, excluded_models, current_prov_norm
        )
        and _candidate_matches_capability_filters(cand, criteria)
    ]
    if not filtered:
        return []

    sort_by = criteria.sort_by.lower().strip()
    base_sort_fn = _SORT_KEY_DISPATCH.get(sort_by, _key_largest_params)

    def _composite_key(c: ModelCandidateMetadata) -> tuple[Any, ...]:
        c_prov = normalize_provider_name(c.provider)
        is_current = 1 if (criteria.prefer_current_provider and current_prov_norm and c_prov == current_prov_norm) else 0
        prov_score = _provider_preference_score(c, criteria)
        base_key = base_sort_fn(c)
        if sort_by in ("provider_preference", "provider", "preferred_provider"):
            return (is_current, prov_score, *base_key)
        return (is_current, *base_key, prov_score)

    filtered.sort(key=_composite_key, reverse=True)
    return filtered


# ─── Public Resolver & Provider-Diverse Selection ───────────────────────────


def _resolve_target_providers(
    criteria: FallbackCriteria,
    explicit_provider: str = "",
    config: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Resolve the list of providers to query for a heuristic criteria object."""
    if criteria.providers:
        provs: list[str] = []
        for item in criteria.providers:
            if item in MULTI_PROVIDER_TOKENS:
                for disc in discover_existing_providers(config=config):
                    if disc not in provs:
                        provs.append(disc)
            elif item not in provs:
                provs.append(item)
    else:
        raw_p = (explicit_provider or criteria.provider or "nous").strip().lower()
        if "," in raw_p or "|" in raw_p:
            provs = list(parse_provider_list(raw_p))
        else:
            norm_p = normalize_provider_name(raw_p) or raw_p
            provs = discover_existing_providers(config=config) if norm_p in MULTI_PROVIDER_TOKENS else [norm_p]

    if criteria.exclude_providers:
        excluded = set(criteria.exclude_providers)
        provs = [p for p in provs if p not in excluded]

    if criteria.exclude_primary_provider and criteria.current_provider:
        cur = normalize_provider_name(criteria.current_provider)
        if cur:
            provs = [p for p in provs if p != cur]

    if not criteria.allow_provider_switch and criteria.current_provider:
        cur = normalize_provider_name(criteria.current_provider)
        if cur:
            provs = [p for p in provs if p == cur]

    return provs


def select_top_candidates(
    ranked: list[ModelCandidateMetadata],
    criteria: FallbackCriteria,
    limit: int,
) -> list[ModelCandidateMetadata]:
    """Select top candidates, optionally capped to one highest-ranked model per provider."""
    if not ranked or limit <= 0:
        return []
    distinct_providers = {
        normalize_provider_name(c.provider) or c.provider.lower()
        for c in ranked
        if c.provider
    }
    if not criteria.one_per_provider or len(distinct_providers) <= 1:
        return ranked[:limit]

    selected: list[ModelCandidateMetadata] = []
    seen_providers: set[str] = set()
    for cand in ranked:
        c_prov = normalize_provider_name(cand.provider) or cand.provider.lower()
        if c_prov and c_prov in seen_providers:
            continue
        if c_prov:
            seen_providers.add(c_prov)
        selected.append(cand)
        if len(selected) >= limit:
            break
    return selected


def resolve_fallback_candidates(
    provider: str,
    criteria: FallbackCriteria | dict[str, Any] | str,
    base_url: str = "",
    max_candidates: Optional[int] = None,
    config: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Resolve model IDs matching the criteria for one or more providers."""
    parsed_criteria = parse_fallback_criteria(criteria)
    entry = {"provider": provider, "base_url": base_url, "criteria": parsed_criteria.to_dict()}
    resolved = resolve_fallback_entry(entry, max_candidates=max_candidates, config=config)
    return [r["model"] for r in resolved if r.get("model")]


def _materialize_resolved_entries(
    entry: dict[str, Any],
    selected: list[ModelCandidateMetadata],
    criteria: FallbackCriteria,
    total_matched: int,
    fallback_provider: str,
) -> list[dict[str, Any]]:
    """Build concrete fallback_providers dicts from selected heuristic candidates (preserving F3/F4/F5)."""
    entry_effort = None
    for key in ("reasoning_effort", "thinking_effort", "thinking", "reasoning"):
        if entry.get(key) is not None:
            entry_effort = entry[key]
            break
    if entry_effort is None and criteria.reasoning_effort is not None:
        entry_effort = criteria.reasoning_effort

    resolved: list[dict[str, Any]] = []
    for rank, cand in enumerate(selected):
        cand_provider = normalize_provider_name(cand.provider) or fallback_provider
        resolved_entry = {
            **entry,
            "provider": cand_provider,
            "model": cand.id,
            "criteria_matched": criteria.describe(),
            "criteria_rank": rank + 1,
            "criteria_total_matched": total_matched,
            "_is_heuristic": True,
            "_resolved_criteria": criteria.to_dict(),
        }
        for drop_key in ("criteria", "heuristic", "providers", "exclude_providers", "exclude_models", "_exclude_routes"):
            resolved_entry.pop(drop_key, None)
        if entry_effort is not None:
            resolved_entry["reasoning_effort"] = entry_effort
        else:
            resolved_entry.pop("reasoning_effort", None)
        resolved.append(resolved_entry)
    return resolved


def resolve_fallback_entry(
    entry: dict[str, Any],
    max_candidates: Optional[int] = None,
    config: Optional[dict[str, Any]] = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Resolve a raw fallback entry into one or more concrete fallback entries.

    - Static entries without criteria/heuristic/providers are returned unchanged as ``[entry]``.
    - Heuristic entries resolve across single provider, explicit ``providers`` list, or
      ``provider: "existing"`` / ``"auto"`` and materialize concrete routes.
    - Hard filters never relax; empty matches return ``[]``.
    """
    if not isinstance(entry, dict):
        return []

    provider_raw = str(entry.get("provider") or entry.get("model_provider") or "").strip()
    model = str(entry.get("model") or "").strip()
    has_criteria = bool(entry.get("criteria") or entry.get("heuristic") or entry.get("providers")) or (
        model.startswith(("auto:", "heuristic:", "criteria:"))
    )
    if not has_criteria and model:
        return [entry]

    criteria = parse_fallback_criteria(entry)
    target_providers = _resolve_target_providers(criteria, explicit_provider=provider_raw, config=config)
    if not target_providers:
        return []

    base_url = str(entry.get("base_url") or "").strip()
    limit = max_candidates or criteria.max_candidates or 3

    fetch_kwargs: dict[str, Any] = {"base_url": base_url}
    if force_refresh:
        fetch_kwargs["force_refresh"] = True
    if config is not None:
        fetch_kwargs["config"] = config

    if len(target_providers) == 1:
        candidates = get_candidate_models(provider=target_providers[0], **fetch_kwargs)
    else:
        candidates = []
        for tprov in target_providers:
            candidates.extend(get_candidate_models(provider=tprov, **fetch_kwargs))
    if not criteria.providers or any(p in MULTI_PROVIDER_TOKENS for p in criteria.providers):
        criteria.providers = tuple(target_providers) if len(target_providers) > 1 else ()

    ranked = filter_and_rank_candidates(candidates, criteria)

    exclude_routes = entry.get("_exclude_routes")
    if ranked and exclude_routes:
        route_set = {
            (normalize_provider_name(p) or str(p).lower(), str(m).strip().lower())
            for p, m in exclude_routes
        }
        ranked = [
            c
            for c in ranked
            if (normalize_provider_name(c.provider) or c.provider.lower(), c.id.lower()) not in route_set
        ]

    if not ranked:
        logger.warning(
            "No models found matching criteria %s for provider(s) %s",
            criteria.describe(),
            ",".join(target_providers),
        )
        return []

    selected = select_top_candidates(ranked, criteria, limit)
    resolved = _materialize_resolved_entries(entry, selected, criteria, len(ranked), target_providers[0])
    logger.info(
        "Resolved heuristic fallback for %s (%s): %s",
        ",".join(target_providers),
        criteria.describe(),
        " -> ".join(f"{r['provider']}/{r['model']} (#{r['criteria_rank']})" for r in resolved),
    )
    return resolved


# Public convenience aliases
parse_context_length = _parse_token_count_spec
parse_param_size = _parse_param_size_spec
parse_cost_spec = _parse_cost_spec
