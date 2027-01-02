from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone, UTC
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Dict, Literal, Optional

from agent.model_metadata import fetch_endpoint_model_metadata, fetch_model_metadata, strip_codex_context_variant_suffix
from agent.reasoning_effort import GPT62_MODEL_IDS
from utils import base_url_host_matches, base_url_hostname, base_url_origin

logger = logging.getLogger(__name__)

_ZERO = Decimal(0)
_ONE_MILLION = Decimal(1000000)
_NOUS_DEFAULT_BASE_URL = "https://inference-api.nousresearch.com/v1"
# Pay-per-token first-party APIs whose models.dev rate card is the vendor's own
# list price, keyed by billing-route provider -> API domain. A model missing from
# the snapshot below is priced from models.dev only on HTTPS:443 to that domain
# (or with no base URL, i.e. the provider default): a proxy, relay or custom
# endpoint serving the same model id may bill differently, and subscription
# routes (openai-codex, xai-oauth) keep their own policy.
_MODELS_DEV_DIRECT_HOSTS = {
    "openai": "openai.com", "xai": "x.ai", "anthropic": "anthropic.com", "google": "googleapis.com",
    "deepseek": "deepseek.com", "xiaomi": "xiaomimimo.com",
}

# Below $0.01, render at 4 dp so cheap-model costs never display as $0.00.
# Sub-cent cost threshold: below $0.01, render at 4 decimal places so the display is non-zero (e.g. $0.0046
# instead of $0.00). See #79220.
_SUBCENT_THRESHOLD = Decimal("0.01")

# Attached to every CostResult with status="included" so consumers can
# distinguish "free because subscription" from "free because $0 pricing".
_INCLUDED_NOTE = "subscription-included; no provider invoice for usage"


def format_cost_label(amount: Decimal) -> str:
    """Cost display label: zero → "$0.00"; sub-cent → "~$0.0046" (4 dp, or
    "~$<0.0001" when it rounds to 0.0000 so the label never reads as zero);
    else "~$1.23". Shared by per-response labels and insights cost buckets.

    This fixes #79220 where sub-cent per-turn costs on cheap models (DeepSeek, etc.) rendered as "$0.00"
    despite amount_usd carrying full Decimal precision.
    """
    if amount == _ZERO:
        return "$0.00"
    if amount < _SUBCENT_THRESHOLD:
        label = f"~${amount:.4f}"
        # Compare the rendered label: a naive `< 0.00005` threshold misses
        # the exact boundary under ROUND_HALF_EVEN.
        # A positive amount that rounds to 0.0000 at 4 dp would render "~$0.0000" — a zero-looking label,
        # the exact #79220 dishonesty.
        return label if label != "~$0.0000" else "~$<0.0001"
    return f"~${amount:.2f}"

CostStatus = Literal["actual", "estimated", "included", "unknown"]
CostSource = Literal[
    "provider_cost_api", "provider_generation_api", "provider_models_api", "official_docs_snapshot",
    "user_override", "custom_contract", "none",
]


@dataclass(frozen=True)
class CanonicalUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    request_count: int = 1
    raw_usage: Optional[dict[str, Any]] = None
    # Granted cache tier per written token, when the response names it: Anthropic (and Kimi's
    # Messages wire) ``cache_creation.ephemeral_5m/1h_input_tokens``, OpenAI Responses
    # ``cache_write_tokens_details.ttl_30m/12h_tokens``. ``(("1h", 4096),)``; empty = not reported.
    cache_write_by_ttl: tuple[tuple[str, int], ...] = ()
    # The reply named a cache READ counter, zero included (``cache_usage_reported``): an explicit
    # ``cached_tokens: 0`` is a cold read, a reply without it cannot tell a hit from a miss (a write counter
    # alone says nothing about reads). ``cache_write_reported`` is the same for the write counter.
    cache_reported: bool = field(default=False, compare=False)
    cache_write_reported: bool = field(default=False, compare=False)
    # ``prompt_tokens`` is the whole prompt as the provider counted it: the reply named its prompt total,
    # and that total cannot leave out an unreported write (``prompt_size_reported``).
    prompt_reported: bool = field(default=False, compare=False)

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    def __add__(self, other: CanonicalUsage) -> CanonicalUsage:
        """Sum two usage buckets. ``raw_usage`` and ``cache_write_by_ttl`` (single-response
        detail) are dropped; ``request_count`` adds so callers see how many API calls a
        combined figure covers."""
        if not isinstance(other, CanonicalUsage):
            return NotImplemented
        return CanonicalUsage(**{
            f.name: getattr(self, f.name) + getattr(other, f.name)
            for f in fields(CanonicalUsage) if f.name not in _PER_RESPONSE_FIELDS
        })


_PER_RESPONSE_FIELDS = frozenset({"raw_usage", "cache_write_by_ttl", "cache_reported", "cache_write_reported",
                                  "prompt_reported"})


@dataclass(frozen=True)
class BillingRoute:
    provider: str
    model: str
    base_url: str = ""
    billing_mode: str = "unknown"


@dataclass(frozen=True)
class PricingEntry:
    input_cost_per_million: Optional[Decimal] = None
    output_cost_per_million: Optional[Decimal] = None
    cache_read_cost_per_million: Optional[Decimal] = None
    cache_write_cost_per_million: Optional[Decimal] = None
    #: A catalog's own 1-hour write rate (``input_cache_write_1h``); see ``_cache_write_buckets``.
    cache_write_1h_cost_per_million: Optional[Decimal] = None
    request_cost: Optional[Decimal] = None
    source: CostSource = "none"
    source_url: Optional[str] = None
    pricing_version: Optional[str] = None
    fetched_at: Optional[datetime] = None
    # Context-tiered pricing (e.g. Gemini Pro above 200k prompt tokens): when
    # ``usage.prompt_tokens`` exceeds ``tier_threshold_tokens`` the ``*_above``
    # rates replace the base rates for the WHOLE request (Google's semantics,
    # not marginal brackets). A None ``*_above`` falls back to its base rate.
    tier_threshold_tokens: Optional[int] = None
    input_cost_per_million_above: Optional[Decimal] = None
    output_cost_per_million_above: Optional[Decimal] = None
    cache_read_cost_per_million_above: Optional[Decimal] = None
    cache_write_cost_per_million_above: Optional[Decimal] = None


@dataclass(frozen=True)
class CostResult:
    amount_usd: Optional[Decimal]
    status: CostStatus
    source: CostSource
    label: str
    fetched_at: Optional[datetime] = None
    pricing_version: Optional[str] = None
    notes: tuple[str, ...] = ()
    #: ``(kind, dollars)`` per kind of token used, summing to ``amount_usd``; empty when not priced by token.
    breakdown: tuple[tuple[str, Decimal], ...] = ()


_UTC_NOW = lambda: datetime.now(UTC)
_INCLUDED_ENTRY = PricingEntry(
    input_cost_per_million=_ZERO, output_cost_per_million=_ZERO, cache_read_cost_per_million=_ZERO,
    cache_write_cost_per_million=_ZERO, source="none", pricing_version="included-route",
)


def _snap(
    inp: str, out: str, cache_read: Optional[str] = None, cache_write: Optional[str] = None, *,
    version: str, url: Optional[str] = None, **tiers: Any,
) -> PricingEntry:
    """Build an official-docs snapshot entry from per-million USD rate strings."""
    return PricingEntry(
        input_cost_per_million=Decimal(inp), output_cost_per_million=Decimal(out),
        cache_read_cost_per_million=Decimal(cache_read) if cache_read is not None else None,
        cache_write_cost_per_million=Decimal(cache_write) if cache_write is not None else None,
        source="official_docs_snapshot", source_url=url, pricing_version=version, **tiers,
    )


# Official docs snapshot: models whose published pricing and cache semantics are
# stable enough to encode exactly. Each snapshot is (provider, source_url,
# pricing_version, {model-or-models: per-1M rates (input, output[, cache_read[,
# cache_write]])}); a tuple key shares one rate row across several model ids.
_BEDROCK_URL = "https://aws.amazon.com/bedrock/pricing/"
_ANTHROPIC_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
_GOOGLE_URL = "https://ai.google.dev/pricing"
_OPUS = ("5.00", "25.00", "0.50", "6.25")
_SONNET = ("3.00", "15.00", "0.30", "3.75")
_OPUS_5_5 = ("4.00", "20.00", "0.20", "5.00")
_SONNET_5_6 = ("2.00", "10.00", "0.10", "2.50")
_FABLE_5_2 = ("8.00", "40.00", "0.20", "10.00")
_SNAPSHOTS: tuple[tuple[str, Optional[str], str, dict], ...] = (
    # OpenAI GPT-5.6 (Sol/Terra/Luna). Cache write = 1.25x input, cache read =
    # 0.10x input. "-pro" high-effort modes bill at the same per-token rates
    # (aliased below); "Sol Fast mode" is a separate tier, not covered.
    ("openai", "https://openai.com/index/previewing-gpt-5-6-sol/", "openai-gpt-5.6-2026-07", {
        "gpt-5.6-sol": ("5.00", "30.00", "0.50", "6.25"), "gpt-5.6-terra": ("2.50", "15.00", "0.25", "3.125"),
        "gpt-5.6-luna": ("1.00", "6.00", "0.10", "1.25"),
    }),
    # Claude 4.5/4.6/4.7/4.8 Opus share $5/$25 (new tokenizer, up to 35% more tokens).
    ("anthropic", _ANTHROPIC_URL, "anthropic-pricing-2026-05", {
        ("claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-7-20250507", "claude-opus-4-6",
         "claude-opus-4-6-20250414", "claude-opus-4-5"): _OPUS,
        ("claude-sonnet-4-6", "claude-sonnet-4-6-20250414", "claude-sonnet-4-5", "claude-sonnet-4-20250514",
         "claude-3-5-sonnet-20241022"): _SONNET,
        "claude-haiku-4-5": ("1.00", "5.00", "0.10", "1.25"),
        ("claude-opus-4-20250514", "claude-3-opus-20240229"): ("15.00", "75.00", "1.50", "18.75"),
        "claude-3-5-haiku-20241022": ("0.80", "4.00", "0.08", "1.00"),
        "claude-3-haiku-20240307": ("0.25", "1.25", "0.03", "0.30"),
    }),
    # Fast mode is a separate model id at a 2x premium.
    ("anthropic", "https://openrouter.ai/anthropic/claude-opus-4.8-fast", "anthropic-pricing-2026-05", {
        "claude-opus-4-8-fast": ("10.00", "50.00", "1.00", "12.50"),
    }),
    # Claude Sonnet 5: introductory $2/$10 through 2026-08-31, then $3/$15
    # (matching Sonnet 4.6). Update this entry when the intro window closes.
    ("anthropic", _ANTHROPIC_URL, "anthropic-pricing-2026-06-intro", {
        "claude-sonnet-5": ("2.00", "10.00", "0.20", "2.50"),
    }),
    # Opus 5.5 cache hits are 0.05x input (every other Opus: 0.1x).
    ("anthropic", _ANTHROPIC_URL, "anthropic-pricing-2026-09", {
        "claude-opus-5": _OPUS,
        "claude-opus-5-5": _OPUS_5_5,
    }),
    # Fable 5.2 and Mythos 5.2 share rates; cache hits are 0.025x input.
    ("anthropic", _ANTHROPIC_URL, "anthropic-pricing-2026-11", {
        ("claude-fable-5-2", "claude-mythos-5-2"): _FABLE_5_2,
    }),
    # Opus 5.6 and Sonnet 5.6 cache hits are 0.05x input (1h cache writes are 2x via _cache_write_buckets).
    ("anthropic", _ANTHROPIC_URL, "anthropic-pricing-2026-12", {
        "claude-opus-5-6": _OPUS_5_5,
        "claude-sonnet-5-6": _SONNET_5_6,
    }),
    ("openai", "https://openai.com/api/pricing/", "openai-pricing-2026-03-16", {
        "gpt-4o": ("2.50", "10.00", "1.25"), "gpt-4o-mini": ("0.15", "0.60", "0.075"),
        "gpt-4.1": ("2.00", "8.00", "0.50"), "gpt-4.1-mini": ("0.40", "1.60", "0.10"),
        "gpt-4.1-nano": ("0.10", "0.40", "0.025"), "o3": ("10.00", "40.00", "2.50"),
        "o3-mini": ("1.10", "4.40", "0.55"),
    }),
    # Off-peak USD rates (peak = 2x, Mon-Fri 01-04 + 06-10 UTC). ``deepseek-v4-flash`` and the
    # retired deepseek-chat / deepseek-reasoner aliases are served by V4.1-Flash at the Flash price.
    ("deepseek", "https://api-docs.deepseek.com/quick_start/pricing", "deepseek-pricing-2026-09-10", {
        ("deepseek-flash", "deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"): ("0.15", "0.60", "0.003"),
        "deepseek-v4-pro": ("0.66", "1.98", "0.022"),
    }),
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-12-18", {
        ("gemini-helium", "gemini-4-helium"): ("1.50", "7.50", "0.075"),
    }),
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-11-18", {
        "gemini-4-neon": ("3.00", "15.00", "0.15"),
    }),
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-11-12", {
        "gemini-4-hydrogen": ("1.50", "7.50", "0.075"),
    }),
    # Gemini 4 introductory rates through 2026-11-30; from 2026-12-01 they double ($4 / $20 / $0.20).
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-11-10", {
        "gemini-4-carbon": ("2.00", "10.00", "0.10"),
    }),
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-10-13", {
        "gemini-4-argon": ("2.00", "10.00", "0.10"),
    }),
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-09-02", {
        ("gemini-3.8-flash", "gemini-3.7-flash"): ("0.75", "3.75", "0.075"),
    }),
    ("google", "https://ai.google.dev/gemini-api/docs/pricing", "google-pricing-2026-07-28", {
        "gemini-3.6-flash": ("1.50", "7.50", "0.15"), "gemini-3.5-flash-lite": ("0.30", "2.50", "0.03"),
    }),
    ("google", _GOOGLE_URL, "google-pricing-2026-07-07", {
        "gemini-3.5-flash": ("1.50", "9.00", "0.15"), "gemini-3.1-flash-lite": ("0.25", "1.50", "0.025"),
        "gemini-3-pro-preview": ("2.00", "12.00", "0.20"), "gemini-3-flash-preview": ("0.50", "3.00", "0.05"),
        "gemini-2.5-flash": ("0.15", "0.60", "0.015"), "gemini-2.0-flash": ("0.10", "0.40", "0.01"),
    }),
    # AWS Bedrock on-demand: same per-token rates as the model provider, billed
    # through AWS. Current-gen Claude rows are commercial-list snapshots (the AWS
    # Price List API had not published these SKUs machine-readably).
    ("bedrock", _BEDROCK_URL, "anthropic-list-2026-07", {
        ("anthropic.claude-opus-4-8", "anthropic.claude-opus-4-7", "anthropic.claude-opus-4-6"): _OPUS,
    }),
    ("bedrock", _BEDROCK_URL, "anthropic-list-2026-09", {
        "anthropic.claude-opus-5": _OPUS, "anthropic.claude-opus-5-5": _OPUS_5_5,
    }),
    ("bedrock", _BEDROCK_URL, "anthropic-list-2026-11", {
        "anthropic.claude-fable-5-2": _FABLE_5_2,
    }),
    ("bedrock", _BEDROCK_URL, "anthropic-list-2026-12", {
        "anthropic.claude-opus-5-6": _OPUS_5_5,
        "anthropic.claude-sonnet-5-6": _SONNET_5_6,
    }),
    # AWS Price List API, global cross-Region on-demand SKUs (eu-central-1 = us-east-1 = us-west-2).
    ("bedrock", _BEDROCK_URL, "bedrock-pricing-2026-12", {
        "anthropic.claude-sonnet-5-5": ("2.00", "10.00", "0.10", "2.50"),
        "anthropic.claude-fable-5": ("10.00", "50.00", "1.00", "12.50"),
        "anthropic.claude-fable-5-1": ("10.00", "50.00", "0.25", "12.50"),
    }),
    ("bedrock", _BEDROCK_URL, "bedrock-pricing-2026-06", {"anthropic.claude-sonnet-5": _SONNET}),
    ("bedrock", _BEDROCK_URL, "bedrock-pricing-2026-04", {
        ("anthropic.claude-sonnet-4-6", "anthropic.claude-sonnet-4-5"): _SONNET,
        "anthropic.claude-haiku-4-5": ("0.80", "4.00", "0.08", "1.00"),
        "amazon.nova-pro": ("0.80", "3.20"), "amazon.nova-lite": ("0.06", "0.24"), "amazon.nova-micro": ("0.035", "0.14"),
    }),
    ("minimax", None, "minimax-pricing-2026-04", {"minimax-m2.7": ("0.30", "1.20")}),
    ("minimax-cn", None, "minimax-pricing-2026-04", {"minimax-m2.7": ("0.30", "1.20")}),
    # Fireworks AI serverless (Standard tier) publishes a per-model cached_input
    # rate (→ cache_read) but no separate cache_write rate. Fast/turbo tiers are
    # exposed as accounts/fireworks/routers/<name>, so rsplit("/", 1) yields
    # these distinct ids with their own (higher) rates.
    ("fireworks", "https://docs.fireworks.ai/serverless/pricing", "fireworks-pricing-2026-07", {
        "kimi-k2p6": ("0.95", "4.00", "0.16"), "kimi-k2p7-code": ("0.95", "4.00", "0.19"),
        "glm-5p2": ("1.40", "4.40", "0.14"), "deepseek-v4-pro": ("1.74", "3.48", "0.145"),
        "deepseek-v4-flash": ("0.14", "0.28", "0.028"), "qwen3p7-plus": ("0.40", "1.60", "0.08"),
        "minimax-m3": ("0.30", "1.20", "0.06"), "gpt-oss-120b": ("0.15", "0.60", "0.015"),
        "gpt-oss-20b": ("0.07", "0.30", "0.035"), "glm-5p1": ("1.40", "4.40", "0.26"),
        "minimax-m2p7": ("0.30", "1.20", "0.06"),
        ("kimi-k2p6-fast", "kimi-k2p6-turbo"): ("2.00", "8.00", "0.30"),
        "kimi-k2p7-code-fast": ("1.90", "8.00", "0.38"), "glm-5p2-fast": ("2.10", "6.60", "0.21"),
        "glm-5p1-fast": ("2.80", "8.80", "0.52"),
    }),
)

_OFFICIAL_DOCS_PRICING: dict[tuple[str, str], PricingEntry] = {}
for _provider, _url, _version, _rows in _SNAPSHOTS:
    for _models, _rates in _rows.items():
        _entry = _snap(*_rates, version=_version, url=_url)
        for _model in ((_models,) if isinstance(_models, str) else _models):
            _OFFICIAL_DOCS_PRICING[(_provider, _model)] = _entry
del _SNAPSHOTS, _provider, _url, _version, _rows, _models, _rates, _entry, _model

# GPT-6 Astra uses whole-request pricing above the 272K prompt tier.  Keep this
# account-gated model out of generic static catalogs, but retain published billing
# metadata for an explicitly selected route.
_OFFICIAL_DOCS_PRICING[("openai", "gpt-6-astra")] = _snap(
    "10.00", "50.00", "1.00", "12.50",
    url="https://developers.openai.com/api/docs/models/gpt-6-astra",
    version="openai-gpt-6-astra-2026-09",
    tier_threshold_tokens=272_000,
    input_cost_per_million_above=Decimal("20.00"),
    output_cost_per_million_above=Decimal("75.00"),
    cache_read_cost_per_million_above=Decimal("2.00"),
    cache_write_cost_per_million_above=Decimal("25.00"),
)

# GPT-6 Sol / Luna (the 5.6 Sol/Luna successors): same 272K whole-request tier as Astra
# (2x input + cache, 1.5x output). Cache write = 1.25x input, cache read = 0.10x input.
# Terra has no published model page yet, so it deliberately has no row.
for _slug, _inp, _out, _read, _write, _inp_above, _out_above, _read_above, _write_above in (
    ("gpt-6-sol", "2.00", "10.00", "0.20", "2.50", "4.00", "15.00", "0.40", "5.00"),
    # 6.1 Sol: same input/output as 6 Sol, but cached input is 0.05x input (not 0.10x).
    ("gpt-6.1-sol", "2.00", "10.00", "0.10", "2.50", "4.00", "15.00", "0.20", "5.00"),
    ("gpt-6-luna", "0.10", "0.50", "0.01", "0.125", "0.20", "0.75", "0.02", "0.25"),
):
    _OFFICIAL_DOCS_PRICING[("openai", _slug)] = _snap(
        _inp, _out, _read, _write,
        url=f"https://developers.openai.com/api/docs/models/{_slug}",
        version="openai-gpt-6-tiers-2026-09",
        tier_threshold_tokens=272_000,
        input_cost_per_million_above=Decimal(_inp_above),
        output_cost_per_million_above=Decimal(_out_above),
        cache_read_cost_per_million_above=Decimal(_read_above),
        cache_write_cost_per_million_above=Decimal(_write_above),
    )
del _slug, _inp, _out, _read, _write, _inp_above, _out_above, _read_above, _write_above

# https://developers.openai.com/api/docs/models/gpt-6.2-astra (and gpt-6.2-sol).
for _slug, (_inp, _out, _read, _write) in {
    "gpt-6.2-astra": ("8.00", "40.00", "0.40", "10.00"),
    "gpt-6.2-sol": ("2.00", "10.00", "0.10", "2.50"),
}.items():
    _OFFICIAL_DOCS_PRICING[("openai", _slug)] = _snap(
        _inp, _out, _read, _write, url=f"https://developers.openai.com/api/docs/models/{_slug}",
        version="openai-gpt-6.2-2026-11", tier_threshold_tokens=272_000,
        input_cost_per_million_above=Decimal(_inp) * 2,
        output_cost_per_million_above=Decimal(_out) * Decimal("1.5"),
        cache_read_cost_per_million_above=Decimal(_read) * 2,
        cache_write_cost_per_million_above=Decimal(_write) * 2,
    )
del _slug, _inp, _out, _read, _write

# Bedrock ids whose AWS row differs from the native row: GPT-5.6 Terra and Luna bill below OpenAI's own
# rates, GPT-5.6 Sol bills OpenAI's rates plus a 272K long-context tier its native row lacks, and GPT-6.1
# Terra, GPT-6.3 Astra and Claude Haiku 5.5 have no native row. AWS Price List API, global cross-Region on-demand SKUs,
# identical in eu-central-1, us-east-1 and us-west-2 (publication 2026-12-22); the OpenAI cache
# write is the 30-minute SKU. Above the threshold the long-context rates bill the whole request: 272K
# for OpenAI, 100K for Haiku 5.5 (Anthropic's threshold; AWS lists the SKUs without it). The native-row
# borrowing below never replaces these.
for _model, _threshold, _inp, _out, _read, _write, _inp_above, _out_above, _read_above, _write_above in (
    ("openai.gpt-5.6-sol", 272_000, "5.00", "30.00", "0.50", "6.25", "10.00", "45.00", "1.00", "12.50"),
    ("openai.gpt-5.6-terra", 272_000, "2.00", "12.00", "0.20", "2.50", "4.00", "18.00", "0.40", "5.00"),
    ("openai.gpt-5.6-luna", 272_000, "0.20", "1.20", "0.02", "0.25", "0.40", "1.80", "0.04", "0.50"),
    ("openai.gpt-6.1-terra", 272_000, "1.00", "5.00", "0.05", "1.25", "2.00", "7.50", "0.10", "2.50"),
    ("openai.gpt-6.3-astra", 272_000, "8.00", "40.00", "0.40", "10.00", "16.00", "60.00", "0.80", "20.00"),
    ("anthropic.claude-haiku-5-5", 100_000, "0.10", "0.50", "0.01", "0.125", "0.50", "2.50", "0.05", "0.625"),
):
    _OFFICIAL_DOCS_PRICING[("bedrock", _model)] = _snap(
        _inp, _out, _read, _write, url=_BEDROCK_URL, version="bedrock-pricing-2026-12",
        tier_threshold_tokens=_threshold,
        input_cost_per_million_above=Decimal(_inp_above),
        output_cost_per_million_above=Decimal(_out_above),
        cache_read_cost_per_million_above=Decimal(_read_above),
        cache_write_cost_per_million_above=Decimal(_write_above),
    )
del _model, _threshold, _inp, _out, _read, _write, _inp_above, _out_above, _read_above, _write_above

# OpenAI Ultrafast (``service_tier: "ultrafast"``): 6x Standard on every bucket, same 272K
# whole-request tier. Selected by the tier the response reports it was SERVED at (a request asking
# for Ultrafast can be served at ``default``, and is then billed at Standard).
_OPENAI_ULTRAFAST_PRICING: dict[str, PricingEntry] = {
    "gpt-6-astra": _snap(
        "60.00", "300.00", "6.00", "75.00",
        url="https://developers.openai.com/api/docs/pricing?latest-pricing=ultrafast",
        version="openai-ultrafast-2026-09",
        tier_threshold_tokens=272_000,
        input_cost_per_million_above=Decimal("120.00"),
        output_cost_per_million_above=Decimal("450.00"),
        cache_read_cost_per_million_above=Decimal("12.00"),
        cache_write_cost_per_million_above=Decimal("150.00"),
    ),
    "gpt-6.1-sol": _snap(
        "12.00", "60.00", "0.60", "15.00",
        url="https://developers.openai.com/api/docs/pricing?latest-pricing=ultrafast",
        version="openai-ultrafast-2026-10-08",
        tier_threshold_tokens=272_000,
        input_cost_per_million_above=Decimal("24.00"),
        output_cost_per_million_above=Decimal("90.00"),
        cache_read_cost_per_million_above=Decimal("1.20"),
        cache_write_cost_per_million_above=Decimal("30.00"),
    ),
}

# Context-tiered Gemini Pro: above 200k prompt tokens the *_above rates apply to
# the whole request (see PricingEntry).
_OFFICIAL_DOCS_PRICING[("google", "gemini-3.1-pro")] = _snap(
    "2.00", "12.00", "0.20", url=_GOOGLE_URL, version="google-pricing-2026-07-07",
    tier_threshold_tokens=200_000, input_cost_per_million_above=Decimal("4.00"),
    output_cost_per_million_above=Decimal("18.00"), cache_read_cost_per_million_above=Decimal("0.40"),
)
_OFFICIAL_DOCS_PRICING[("google", "gemini-2.5-pro")] = _snap(
    "1.25", "10.00", "0.125", url=_GOOGLE_URL, version="google-pricing-2026-07-07",
    tier_threshold_tokens=200_000, input_cost_per_million_above=Decimal("2.50"),
    output_cost_per_million_above=Decimal("15.00"),
)
# Anthropic fast mode (``speed: "fast"``): a premium on the whole context window, with the
# prompt-caching multipliers applied on top. Selected per response by ``usage.speed``.
_ANTHROPIC_FAST_MODE_PRICING: dict[str, PricingEntry] = {
    _model: _snap(*_rates, version="anthropic-fast-mode-2026-09", url=f"{_ANTHROPIC_URL}#fast-mode-pricing")
    for _models, _rates in (
        (("claude-opus-4-8", "claude-opus-5"), ("10.00", "50.00", "1.00", "12.50")),
        (("claude-opus-5-5",), ("8.00", "40.00", "0.40", "10.00")),
        (("claude-fable-5-2", "claude-mythos-5-2"), ("16.00", "80.00", "0.40", "20.00")),
    )
    for _model in _models
}
del _BEDROCK_URL, _ANTHROPIC_URL, _GOOGLE_URL, _OPUS, _SONNET, _OPUS_5_5, _SONNET_5_6, _FABLE_5_2

# GPT-5.6 / GPT-6 tier "-pro" high-effort variants bill at the base tier's per-token
# rates (more tokens per task, not a higher rate); the Hermes-side "-900k" Codex
# picker variants are the same model with the suffix stripped on the wire.
# The direct Gemini provider emits preview IDs for two models; key the snapshot
# by both the documented stable name and the emitted ID.
for _provider, _alias, _canonical in (
    *(("openai", f"{m}-{suffix}", m)
       for m in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol")
       for suffix in ("pro", "900k")),
    ("google", "gemini-3.1-pro-preview", "gemini-3.1-pro"),
    ("google", "gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite"),
):
    _OFFICIAL_DOCS_PRICING[(_provider, _alias)] = _OFFICIAL_DOCS_PRICING[(_provider, _canonical)]
del _provider, _alias, _canonical

# Bedrock on-demand mostly bills the native provider's per-token rates. Ids that are
# not already in the bedrock rows above borrow that row, vendor prefix included
# (``anthropic.claude-opus-5-5``, ``openai.gpt-6-sol``). setdefault leaves a
# bedrock-specific row alone — sonnet-5 stays at the post-intro price, not the
# cheaper native introductory rate.
for (_native_provider, _native_model), _native_entry in list(_OFFICIAL_DOCS_PRICING.items()):
    if _native_provider not in {"anthropic", "openai"}:
        continue
    _OFFICIAL_DOCS_PRICING.setdefault(
        ("bedrock", f"{_native_provider}.{_native_model}"), _native_entry)
del _native_provider, _native_model, _native_entry


def _to_decimal(value: Any) -> Optional[Decimal]:
    try:
        return None if value is None else Decimal(str(value))
    except Exception:
        return None


def _usage_field(obj: Any, *path: str) -> int:
    """Non-negative int at ``obj.path[0].path[1]...``; 0 if any hop is falsy or
    non-numeric. Hops read dicts and attribute objects alike (the Responses API
    returns either); negative counters from providers are clamped so they cannot
    corrupt session accounting."""
    for hop in path:
        if not obj:
            return 0
        obj = obj.get(hop, 0) if isinstance(obj, dict) else getattr(obj, hop, 0)
    try:
        return max(0, int(obj or 0))
    except Exception:
        return 0


def _first_nonzero(obj: Any, *paths: tuple[str, ...]) -> int:
    """First non-zero ``_usage_field`` across candidate paths, else 0."""
    return next((v for v in (_usage_field(obj, *path) for path in paths) if v), 0)


# Picker slugs → snapshot provider key ("openai-api" is the slug for direct
# api.openai.com). Google and Fireworks are matched by name OR host below.
_SNAPSHOT_PROVIDER_ALIASES = {
    "anthropic": "anthropic", "openai": "openai", "openai-api": "openai", "minimax": "minimax", "minimax-cn": "minimax-cn",
}
# AI Studio and Vertex host the same Gemini models (the Vertex "google/" vendor
# prefix is stripped with the rest of the path).
_GOOGLE_PROVIDER_NAMES = {"google", "gemini", "vertex", "google-gemini", "google-ai-studio", "google-vertex", "vertex-ai"}


def resolve_billing_route(
    model_name: str, provider: Optional[str] = None, base_url: Optional[str] = None
) -> BillingRoute:
    provider_name = (provider or "").strip().lower()
    base = (base_url or "").strip().lower()
    model = (model_name or "").strip()
    if not provider_name and "/" in model:
        inferred_provider, bare_model = model.split("/", 1)
        if inferred_provider in {"anthropic", "openai", "google"}:
            provider_name = inferred_provider
            model = bare_model

    url = base_url or ""
    # Fireworks ids look like accounts/fireworks/models/<name>; keys use <name>.
    # Every other snapshot provider keys on the last path segment as well.
    bare = model.split("/")[-1]

    def host(name: str) -> bool:
        return base_url_host_matches(url, name)

    if provider_name == "openai-codex":
        return BillingRoute(provider="openai-codex", model=model, base_url=url, billing_mode="subscription_included")
    if provider_name == "openrouter" or host("openrouter.ai"):
        return BillingRoute(provider="openrouter", model=model, base_url=url, billing_mode="official_models_api")
    if provider_name == "nous" or host("inference-api.nousresearch.com"):
        return BillingRoute(provider="nous", model=model, base_url=base_url or _NOUS_DEFAULT_BASE_URL, billing_mode="official_models_api")
    snapshot_provider = _SNAPSHOT_PROVIDER_ALIASES.get(provider_name)
    if snapshot_provider is None:
        if (
            provider_name in _GOOGLE_PROVIDER_NAMES
            or host("aiplatform.googleapis.com") or host("generativelanguage.googleapis.com")
        ):
            snapshot_provider = "google"
        elif provider_name == "fireworks" or host("api.fireworks.ai"):
            snapshot_provider = "fireworks"
    if snapshot_provider:
        if snapshot_provider == "openai" and (not url or host("api.openai.com")):
            bare = strip_codex_context_variant_suffix(bare)
        return BillingRoute(provider=snapshot_provider, model=bare, base_url=url, billing_mode="official_docs_snapshot")
    if provider_name in {"custom", "local"} or (base and base_url_hostname(base) in ("localhost", "127.0.0.1")):
        return BillingRoute(provider=provider_name or "custom", model=model, base_url=url, billing_mode="unknown")
    return BillingRoute(provider=provider_name or "unknown", model=bare if model else "", base_url=url, billing_mode="unknown")


_BEDROCK_REGION_PREFIXES = ("global.", "us.", "eu.", "apac.", "ap.", "au.", "jp.", "ca.", "sa.", "me.", "af.")
# Bedrock ids end in documented date/revision/profile components (``-20250514-v1:0``).
_BEDROCK_TRAILERS = (r":\d+$", r"-v\d+$", r"-\d{8}$")


def _strip_prefix(name: str, prefixes: tuple[str, ...]) -> str:
    """Drop the first matching prefix (at most one), else return ``name`` unchanged."""
    return next((name[len(p):] for p in prefixes if name.startswith(p)), name)


def _normalize_bedrock_model_name(model: str) -> str:
    """Bare foundation-model id: strip the cross-region inference-profile scope
    (``us.``/``global.``/...), map Anthropic dotted versions (``4.7`` → ``4-7``),
    then strip the trailing date/revision/profile components.

    OpenAI ids keep their dots (``gpt-5.6-sol``). Rewriting those misses the
    native rate row."""
    name = _strip_prefix(model.lower().strip(), _BEDROCK_REGION_PREFIXES)
    if not name.startswith("openai."):
        name = re.sub(r"(\d+)\.(\d+)", r"\1-\2", name)
    for pattern in _BEDROCK_TRAILERS:
        name = re.sub(pattern, "", name)
    return name


def _normalize_anthropic_model_name(model: str) -> str:
    """Strip an ``anthropic/`` prefix and map dotted versions (4.7 → 4-7)."""
    return re.sub(r"(\d+)\.(\d+)", r"\1-\2", _strip_prefix(model.lower().strip(), ("anthropic/",)))


# Anthropic dot-notation (opus-4.7) and Bedrock region-prefixed ids need
# normalizing before a second lookup.
_MODEL_NORMALIZERS = {"anthropic": _normalize_anthropic_model_name, "bedrock": _normalize_bedrock_model_name}


def _lookup_official_docs_pricing(route: BillingRoute) -> Optional[PricingEntry]:
    model = route.model.lower()
    entry = _OFFICIAL_DOCS_PRICING.get((route.provider, model))
    if entry:
        return entry
    normalize = _MODEL_NORMALIZERS.get(route.provider)
    normalized = normalize(model) if normalize else model
    return _OFFICIAL_DOCS_PRICING.get((route.provider, normalized)) if normalized != model else None


def with_served_service_tier(usage: CanonicalUsage, response: Any) -> CanonicalUsage:
    """``usage`` with the response's served ``service_tier`` folded into ``raw_usage``. OpenAI reports
    the tier on the response, not inside ``usage``, and pricing reads it from ``raw_usage``."""
    tier = getattr(response, "service_tier", None)
    if not isinstance(tier, str) or not tier.strip():
        return usage
    return replace(usage, raw_usage={**(usage.raw_usage or {}), "service_tier": tier.strip().lower()})


def _served_openai_tier(usage: CanonicalUsage) -> Optional[str]:
    return usage.raw_usage.get("service_tier") if isinstance(usage.raw_usage, dict) else None


def _openai_served_tier_entry(model: str, tier: Optional[str]) -> Optional[PricingEntry]:
    """GPT-6.2's launch Ultrafast discount expires March 1, 2027, Pacific time; older tiers stay fixed."""
    if model not in GPT62_MODEL_IDS:
        return _OPENAI_ULTRAFAST_PRICING.get(model) if tier == "ultrafast" else None
    entry = _OFFICIAL_DOCS_PRICING[("openai", model)]
    multiplier = 2 if tier == "priority" else (
        3 if _UTC_NOW() < datetime(2027, 3, 1, 8, tzinfo=UTC) else 6)
    rates = {field.name: value * multiplier for field in fields(PricingEntry)
             if "cost_per_million" in field.name and (value := getattr(entry, field.name)) is not None}
    return replace(entry, **rates, pricing_version=f"{entry.pricing_version}-{tier}-{multiplier}x")


def _served_fast(usage: CanonicalUsage) -> bool:
    """Anthropic names the speed that served a fast-mode request in ``usage.speed``."""
    return isinstance(usage.raw_usage, dict) and usage.raw_usage.get("speed") == "fast"


def _anthropic_fast_mode_entry(model: str) -> Optional[PricingEntry]:
    name = model.lower()
    return _ANTHROPIC_FAST_MODE_PRICING.get(name) or _ANTHROPIC_FAST_MODE_PRICING.get(
        _normalize_anthropic_model_name(name))


def _openrouter_pricing_entry(route: BillingRoute) -> Optional[PricingEntry]:
    return _pricing_entry_from_metadata(
        fetch_model_metadata(), route.model,
        source_url="https://openrouter.ai/docs/api/api-reference/models/get-models",
        pricing_version="openrouter-models-api",
    )


def _pricing_entry_from_metadata(
    metadata: dict[str, dict[str, Any]], model_id: str, *, source_url: str, pricing_version: str
) -> Optional[PricingEntry]:
    if model_id not in metadata:
        return None
    pricing = metadata[model_id].get("pricing")
    if not isinstance(pricing, Mapping):  # catalogs cache ``pricing`` verbatim; a non-object is no price
        pricing = {}
    rejected: set[str] = set()

    def rate(key: str, *aliases: str) -> Optional[Decimal]:
        raw = pricing.get(key)
        for alias in aliases:  # alias chain is truthiness-based (``a or b or c``)
            raw = raw or pricing.get(alias)
        value = _to_decimal(raw)
        # A negative rate is a "pricing varies" sentinel (OpenRouter publishes "-1" for
        # openrouter/auto), not a price: priced through, it books huge negative session costs.
        # NaN raises in the cost sum and Infinity books an infinite cost, so neither is a price.
        if value is not None and (not value.is_finite() or value < 0):
            logger.debug("Ignoring unusable %s rate %s for %s (variable-pricing sentinel)", key, raw, model_id)
            rejected.add(key)
            return None
        return value

    def per_million(key: str, *aliases: str) -> Optional[Decimal]:
        value = rate(key, *aliases)
        return None if value is None else value * _ONE_MILLION

    prompt = per_million("prompt")
    completion = per_million("completion")
    request = rate("request")
    # A missing request rate means "no per-request fee"; a sentinel one means the fee is unknown,
    # and dropping it would under-count, so the whole entry is unknown.
    if "request" in rejected or (prompt is None and completion is None and request is None):
        return None
    return PricingEntry(
        input_cost_per_million=prompt, output_cost_per_million=completion,
        cache_read_cost_per_million=per_million("cache_read", "cached_prompt", "input_cache_read"),
        cache_write_cost_per_million=per_million("cache_write", "cache_creation", "input_cache_write"),
        cache_write_1h_cost_per_million=per_million("cache_write_1h", "input_cache_write_1h"),
        request_cost=request, source="provider_models_api", source_url=source_url,
        pricing_version=pricing_version, fetched_at=_UTC_NOW(),
    )



def _models_dev_pricing_entry(route: BillingRoute) -> Optional[PricingEntry]:
    """models.dev list price for a direct first-party route (see ``_MODELS_DEV_DIRECT_HOSTS``)."""
    domain = _MODELS_DEV_DIRECT_HOSTS.get(route.provider)
    if not domain or not route.model:
        return None
    if route.base_url:
        scheme, host, port = base_url_origin(route.base_url)
        if (scheme, port) != ("https", 443) or not (host == domain or host.endswith("." + domain)):
            return None
    from agent.models_dev import get_model_info

    model_info = get_model_info(route.provider, route.model)
    if model_info is None or not model_info.has_cost_data():
        return None
    return PricingEntry(
        input_cost_per_million=_to_decimal(model_info.cost_input),
        output_cost_per_million=_to_decimal(model_info.cost_output),
        cache_read_cost_per_million=_to_decimal(model_info.cost_cache_read),
        cache_write_cost_per_million=_to_decimal(model_info.cost_cache_write),
        source="provider_models_api", source_url="https://models.dev", pricing_version="models.dev",
        fetched_at=_UTC_NOW(),
    )


def get_pricing_entry(
    model_name: str, provider: Optional[str] = None, base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[PricingEntry]:
    route = resolve_billing_route(model_name, provider=provider, base_url=base_url)
    if route.billing_mode == "subscription_included":
        return _INCLUDED_ENTRY
    if route.provider == "openrouter":
        return _openrouter_pricing_entry(route)

    bundled_entry = _lookup_official_docs_pricing(route)
    if bundled_entry:
        return bundled_entry
    if route.base_url:
        entry = _pricing_entry_from_metadata(
            fetch_endpoint_model_metadata(route.base_url, api_key=api_key or ""), route.model,
            source_url=f"{route.base_url.rstrip('/')}/models",
            pricing_version="openai-compatible-models-api",
        )
        if entry:
            return entry
    return _models_dev_pricing_entry(route)


# Usage-field candidate paths per API shape: (input/prompt total, output, cache
# read, cache write); the first non-zero path wins.
_ANTHROPIC_USAGE_SHAPE = (
    (("input_tokens",),), (("output_tokens",),), (("cache_read_input_tokens",),), (("cache_creation_input_tokens",),)
)
# OpenAI's documented GPT-5.6+ field is `cache_write_tokens` (billed at 1.25x);
# `cache_creation_tokens` is a fallback for older endpoints.
_CODEX_USAGE_SHAPE = (
    (("input_tokens",),), (("output_tokens",),), (("input_tokens_details", "cached_tokens"),),
    (("input_tokens_details", "cache_write_tokens"), ("input_tokens_details", "cache_creation_tokens")),
)
# OpenAI-style names first, then Anthropic-style: local OpenAI-compatible
# servers (e.g. mlx_vlm.server) emit input_tokens/output_tokens and the OpenAI
# client preserves them as extra attributes. Cache reads: nested OpenAI shape,
# then Anthropic-style top-level fields exposed by proxies routing Claude
# (OpenRouter, Vercel AI Gateway, Cline), then DeepSeek's prompt_cache_hit_tokens,
# then Kimi/Moonshot's cached_tokens — without these, direct sessions show 0
# hits and bill hits at the full input rate.
_CHAT_USAGE_SHAPE = (
    (("prompt_tokens",), ("input_tokens",)),
    (("completion_tokens",), ("output_tokens",)),
    (("prompt_tokens_details", "cached_tokens"), ("cache_read_input_tokens",), ("prompt_cache_hit_tokens",), ("cached_tokens",)),
    (("prompt_tokens_details", "cache_write_tokens"), ("prompt_tokens_details", "cache_creation_input_tokens"),
     ("cache_creation_input_tokens",), ("cache_write_tokens",)),
)


def has_chat_usage_counts(usage: Any) -> bool:
    """A Chat usage snapshot: some prompt/completion counter ``normalize_usage`` reads (alias or explicit
    zero) is present, and every present one is a non-negative int. A parsed ``{}`` is no snapshot."""
    counts = [n for paths in _CHAT_USAGE_SHAPE[:2] for (key,) in paths
              if (n := usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)) is not None]
    return bool(counts) and all(type(n) is int and n >= 0 for n in counts)


def first_counted_usage(*places: Any) -> Any:
    """The first of the *places* a provider may report usage in that holds real counts, else the first one
    unchanged: an empty report in the usual spot never hides counts in another. The SDK leaves an unusual
    spot as a plain dict, so it is handed back with attributes like the usual one."""
    if has_chat_usage_counts(places[0]):
        return places[0]
    counted = next((usage for usage in places[1:] if has_chat_usage_counts(usage)), None)
    if counted is None:
        return places[0]
    return json.loads(json.dumps(counted), object_hook=lambda d: SimpleNamespace(**d)) if isinstance(counted, dict) else counted


def hoist_choice_usage(response: Any) -> Any:
    """*response* (a chat completion or stream chunk) with usage reported only inside ``choices[0]``
    (Moonshot/Kimi and gateways copying them) moved to ``.usage``, where every reader looks."""
    choices, top = getattr(response, "choices", None), getattr(response, "usage", None)
    inner = getattr(choices[0], "usage", None) if isinstance(choices, list) and choices else None
    if has_chat_usage_counts(inner) and not has_chat_usage_counts(top):
        from openai.types.completion_usage import CompletionUsage
        response.usage = CompletionUsage.construct(**inner) if isinstance(inner, dict) else inner
    return response


# Where each wire reports the tier a cache write was granted at: (tier, path).
_CACHE_WRITE_TIER_PATHS = (
    ("5m", ("cache_creation", "ephemeral_5m_input_tokens")),
    ("1h", ("cache_creation", "ephemeral_1h_input_tokens")),
    ("30m", ("input_tokens_details", "cache_write_tokens_details", "ttl_30m_tokens")),
    ("12h", ("input_tokens_details", "cache_write_tokens_details", "ttl_12h_tokens")),
)


def cache_write_tiers(response_usage: Any) -> tuple[tuple[str, int], ...]:
    """Non-zero ``(tier, tokens)`` pairs the response proved for its cache writes."""
    return tuple((tier, n) for tier, path in _CACHE_WRITE_TIER_PATHS if (n := _usage_field(response_usage, *path)))


def _usage_shape(provider: Optional[str], api_mode: Optional[str]) -> tuple:
    if (api_mode or "").strip().lower() == "anthropic_messages" or (provider or "").strip().lower() == "anthropic":
        return _ANTHROPIC_USAGE_SHAPE
    return _CODEX_USAGE_SHAPE if (api_mode or "").strip().lower() == "codex_responses" else _CHAT_USAGE_SHAPE


def _field_present(obj: Any, path: tuple[str, ...]) -> bool:
    for hop in path:
        obj = obj.get(hop) if isinstance(obj, dict) else getattr(obj, hop, None)
        if obj is None:
            return False
    return isinstance(obj, (int, float)) and not isinstance(obj, bool)


def cache_usage_reported(response_usage: Any, *, provider: Optional[str] = None, api_mode: Optional[str] = None,
                         writes: bool = False) -> bool:
    """The reply names a cache read counter (``writes=True``: a write counter) at all, zero included: an
    explicit ``cached_tokens: 0`` is a cold read, while a reply with no such field cannot tell a hit from a
    miss."""
    _, _, read_paths, write_paths = _usage_shape(provider, api_mode)
    paths = write_paths if writes else read_paths
    return bool(response_usage) and any(_field_present(response_usage, path) for path in paths)


def prompt_size_reported(response_usage: Any, *, provider: Optional[str] = None,
                         api_mode: Optional[str] = None) -> bool:
    """The reply proves its whole prompt size. Chat Completions and Responses totals already include cached
    reads and writes, so their total field is enough; Anthropic's ``input_tokens`` excludes both, so the
    size is known only once the read and write counters are named too. An absent total is unknown, never 0."""
    shape = _usage_shape(provider, api_mode)
    if not response_usage or not any(_field_present(response_usage, path) for path in shape[0]):
        return False
    return shape is not _ANTHROPIC_USAGE_SHAPE or (
        cache_usage_reported(response_usage, provider=provider, api_mode=api_mode)
        and cache_usage_reported(response_usage, provider=provider, api_mode=api_mode, writes=True))


def normalize_usage(
    response_usage: Any, *, provider: Optional[str] = None, api_mode: Optional[str] = None
) -> CanonicalUsage:
    """Normalize raw API response usage into canonical token buckets (Anthropic,
    Codex Responses, or OpenAI Chat Completions shape)."""
    if not response_usage:
        return CanonicalUsage()

    provider_name = (provider or "").strip().lower()
    mode = (api_mode or "").strip().lower()
    u = response_usage
    shape = _usage_shape(provider, api_mode)
    prompt_total, output_tokens, cache_read_tokens, cache_write_tokens = (
        _first_nonzero(u, *paths) for paths in shape
    )
    # Anthropic reports uncached input directly; Codex/Chat totals INCLUDE
    # cached tokens, so the cache buckets are subtracted back out.
    input_tokens = prompt_total if shape is _ANTHROPIC_USAGE_SHAPE else max(
        0, prompt_total - cache_read_tokens - cache_write_tokens
    )

    # Responses API: output_tokens_details.reasoning_tokens. Chat Completions
    # (OpenAI, OpenRouter, DeepSeek, ...): completion_tokens_details.reasoning_tokens.
    # Anthropic Messages: output_tokens_details.thinking_tokens (the full thinking, not the summary).
    # Hidden thinking dominates output spend on reasoning models, so read all three.
    reasoning_tokens = _first_nonzero(
        u, ("output_tokens_details", "reasoning_tokens"), ("completion_tokens_details", "reasoning_tokens"),
        ("output_tokens_details", "thinking_tokens"),
    )

    # Some gateways (Portkey) send Chat ``prompt_tokens`` WITHOUT the cached tokens; only a total that
    # is exactly prompt + cache + output proves it. Servers that add reasoning to the total alone keep the
    # OpenAI reading, and so does a cache counter larger than the prompt (ollama-cloud's is cumulative).
    cached = cache_read_tokens + cache_write_tokens
    if shape is _CHAT_USAGE_SHAPE and cached and cached != reasoning_tokens and (
            _usage_field(u, "total_tokens") == prompt_total + cached + output_tokens):
        input_tokens = prompt_total

    # On MiniMax-M3's Anthropic wire, cache_read_input_tokens carries a constant
    # +128 floor and cache_creation is always 0, so cache_read is not a reliable
    # hit signal; the input_tokens drop between consecutive calls is.
    # Docs: https://platform.minimax.io/docs/api-reference/text-prompt-caching
    if provider_name in {"minimax", "minimax-cn"} and mode == "anthropic_messages":
        logger.debug(
            "cache_observability provider=%s mode=%s input_tokens=%s "
            "output_tokens=%s cache_read_tokens=%s cache_write_tokens=%s "
            "(note: on MiniMax-M3 cache_read carries a +128 constant "
            "floor and is not a reliable hit signal — track input_tokens "
            "drops across calls instead)",
            provider_name, mode, input_tokens, output_tokens,
            cache_read_tokens, cache_write_tokens,
        )

    return CanonicalUsage(
        input_tokens=input_tokens, output_tokens=output_tokens, cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens, reasoning_tokens=reasoning_tokens,
        raw_usage=dict(u) if isinstance(u, dict) else (u.model_dump() if callable(getattr(u, 'model_dump', None)) else None),
        cache_write_by_ttl=cache_write_tiers(u),
        cache_reported=cache_usage_reported(u, provider=provider, api_mode=api_mode),
        cache_write_reported=cache_usage_reported(u, provider=provider, api_mode=api_mode, writes=True),
        prompt_reported=prompt_size_reported(u, provider=provider, api_mode=api_mode),
    )


# Anthropic bills a 1-hour cache write at 2x base input; the table's cache_write rate is the 5-minute
# tier (1.25x). Pricing every write at the 5m rate under-reports a 1h session's spend by ~37%. A live
# catalog prices the 1h tier itself: its ``input_cache_write_1h`` (Claude on Nous Portal / OpenRouter:
# 2x) or, absent one, its single write rate (Qwen on Nous bills a 1h write at 1.25x).
_ONE_HOUR_WRITE_MULTIPLIER = Decimal(2)
_WRITE_NOTE = ("cache-write pricing unavailable for route",)


def _cache_write_buckets(usage: CanonicalUsage, entry: PricingEntry) -> tuple[tuple[Any, ...], ...]:
    """``(tokens, rate, rate_above, note)`` rows for the cache writes: the 1h-tier tokens the usage
    names at 2x input, the rest at the table's (5-minute) write rate."""
    one_hour = min(dict(usage.cache_write_by_ttl).get("1h", 0), usage.cache_write_tokens)
    if one_hour and entry.source == "provider_models_api":
        rate = entry.cache_write_1h_cost_per_million or entry.cache_write_cost_per_million
        return ((usage.cache_write_tokens - one_hour, entry.cache_write_cost_per_million, None, _WRITE_NOTE),
                (one_hour, rate, None, _WRITE_NOTE))
    if not one_hour or entry.input_cost_per_million is None:
        return ((usage.cache_write_tokens, entry.cache_write_cost_per_million,
                 entry.cache_write_cost_per_million_above, _WRITE_NOTE),)
    above = entry.input_cost_per_million_above
    return (
        (usage.cache_write_tokens - one_hour, entry.cache_write_cost_per_million,
         entry.cache_write_cost_per_million_above, _WRITE_NOTE),
        (one_hour, entry.input_cost_per_million * _ONE_HOUR_WRITE_MULTIPLIER,
         above * _ONE_HOUR_WRITE_MULTIPLIER if above is not None else None, _WRITE_NOTE),
    )


def _unknown_cost(source: CostSource, *notes: str) -> CostResult:
    return CostResult(amount_usd=None, status="unknown", source=source, label="n/a", notes=notes)


def _usage_charges(usage: CanonicalUsage, entry: PricingEntry) -> tuple[dict[str, Decimal], Optional[tuple[str, ...]]]:
    """``(dollars per kind of token used, None)``, or the notes of the first used kind *entry* has no rate for."""
    # Whole-request context tier (e.g. Gemini Pro >200k prompts): above the
    # threshold the *_above rates apply to the entire request; None falls back.
    above = entry.tier_threshold_tokens is not None and usage.prompt_tokens > entry.tier_threshold_tokens
    charges: dict[str, Decimal] = {}
    for kind, tokens, rate, rate_above, note in (
        ("input", usage.input_tokens, entry.input_cost_per_million, entry.input_cost_per_million_above, ()),
        ("output", usage.output_tokens, entry.output_cost_per_million, entry.output_cost_per_million_above, ()),
        ("cache_read", usage.cache_read_tokens, entry.cache_read_cost_per_million,
         entry.cache_read_cost_per_million_above, ("cache-read pricing unavailable for route",)),
        *(("cache_write", *bucket) for bucket in _cache_write_buckets(usage, entry)),
    ):
        if not tokens:
            continue
        if above and rate_above is not None:
            rate = rate_above
        if rate is None:
            return {}, note
        charges[kind] = charges.get(kind, _ZERO) + Decimal(tokens) * rate / _ONE_MILLION
    if entry.request_cost and usage.request_count:
        charges["request"] = Decimal(usage.request_count) * entry.request_cost
    return charges, None


def estimate_usage_cost(
    model_name: str, usage: CanonicalUsage, *, provider: Optional[str] = None,
    base_url: Optional[str] = None, api_key: Optional[str] = None,
) -> CostResult:
    from providers import get_provider_profile
    profile = get_provider_profile(provider or '')
    reported = profile.get_usage_cost(model_name, usage) if profile else None
    if isinstance(reported, Mapping):  # a hermes_sdk UsageCost
        from providers.model import cost_result
        return cost_result(reported)
    if reported is not None:
        return reported
    route = resolve_billing_route(model_name, provider=provider, base_url=base_url)
    if route.billing_mode == "subscription_included":
        return CostResult(
            amount_usd=_ZERO, status="included", source="none", label="included",
            pricing_version="included-route", notes=(_INCLUDED_NOTE,),
        )

    entry = get_pricing_entry(model_name, provider=provider, base_url=base_url, api_key=api_key)
    if route.provider == "anthropic" and _served_fast(usage):
        entry = _anthropic_fast_mode_entry(route.model)
        if not entry:
            return _unknown_cost("official_docs_snapshot", "fast-mode pricing unavailable for model")
    served_tier = _served_openai_tier(usage)
    if served_tier == "fast" and route.model in GPT62_MODEL_IDS:
        served_tier = "priority"
    if route.provider == "openai" and served_tier in {"ultrafast", "priority"}:
        served_entry = _openai_served_tier_entry(route.model, served_tier)
        if served_entry:
            entry = served_entry
        elif served_tier == "ultrafast":
            return _unknown_cost("official_docs_snapshot", "ultrafast pricing unavailable for model")
    if not entry:
        return _unknown_cost("none")

    charges, missing = _usage_charges(usage, entry)
    if missing is not None:
        return _unknown_cost(entry.source, *missing)
    amount = sum(charges.values(), _ZERO)

    notes: list[str] = []
    status: CostStatus = "estimated"
    label = format_cost_label(amount)
    if entry.source == "none" and amount == _ZERO:
        status = "included"
        label = "included"
        notes.append(_INCLUDED_NOTE)

    if route.provider == "openrouter":
        notes.append("OpenRouter cost is estimated from the models API until reconciled.")

    return CostResult(
        amount_usd=amount, status=status, source=entry.source, label=label,
        fetched_at=entry.fetched_at, pricing_version=entry.pricing_version, notes=tuple(notes),
        breakdown=tuple(charges.items()),
    )


def has_known_pricing(
    model_name: str, provider: Optional[str] = None, base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> bool:
    """True if pricing data exists for this model+route (direct lookup, no dummy usage)."""
    return get_pricing_entry(model_name, provider=provider, base_url=base_url, api_key=api_key) is not None


def format_token_count_compact(value: int) -> str:
    abs_value = abs(int(value))
    if abs_value < 1_000:
        return str(int(value))

    sign = "-" if value < 0 else ""
    units = ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K"))
    i = next(i for i, (t, _) in enumerate(units) if abs_value >= t)

    def _mantissa(scaled: float) -> str:
        return f"{scaled:.2f}" if scaled < 10 else f"{scaled:.1f}" if scaled < 100 else f"{scaled:.0f}"

    text = _mantissa(abs_value / units[i][0])
    # Rounding to display precision can reach 1000 (999_500 -> "1000K");
    # promote so the mantissa stays within [1, 1000) when a larger unit exists.
    if float(text) >= 1_000 and i > 0:
        i -= 1
        text = _mantissa(abs_value / units[i][0])
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{sign}{text}{units[i][1]}"
