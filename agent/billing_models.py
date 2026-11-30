"""Digital twins of the published API billing models, as a plain dictionary.

Not a plugin hook: a context engine (or any caller) replaces a key in
``BILLING_MODELS`` with its own description of how it is billed. The first entry is
Anthropic's published API model, including the whole-request context tier where
Haiku 5.5 steps 5x above 100,000 prompt tokens.

Rates are USD per 1 million tokens. Each snapshot names the page it was read from
and the date, so a twin is evidence, not a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Optional

D = Decimal


@dataclass(frozen=True)
class TokenRates:
    """Per-1M-token rates for one model in one context tier."""

    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write_5m: Decimal
    cache_write_1h: Optional[Decimal] = None


@dataclass(frozen=True)
class Tier:
    """A whole-request tier. ``up_to`` is inclusive; ``None`` is no upper bound."""

    up_to: Optional[int]
    rates: TokenRates


@dataclass(frozen=True)
class CreditRates:
    """Codex: input / cached-input / output credits per 1M. No cache-write charge."""

    input: Decimal
    cached: Decimal
    output: Decimal


@dataclass(frozen=True)
class PromptCompletionRates:
    """Nous hosted models: prompt and completion USD per 1M. No cache line."""

    prompt: Decimal
    completion: Decimal


@dataclass(frozen=True)
class PassThrough:
    """OpenRouter: no per-token rates; the provider's list price is billed unchanged."""

    def __repr__(self) -> str:
        return "PassThrough()"


@dataclass(frozen=True)
class CachePlan:
    """How the host places, leases and prices cache breakpoints.

    This mirrors Hermes' existing planner: four breakpoints, one TTL shared by all
    markers, and whole-request pricing that counts cache reads toward context tiers.
    """

    max_breakpoints: int = 4
    layout_with_static_prefix: str = (
        "static system prefix, end of system prompt, last 2 cacheable non-system messages"
    )
    layout_without_static_prefix: str = "end of system prompt, last 3 cacheable non-system messages"
    ttl_options: tuple[str, ...] = ("5m", "1h", "auto")
    default_ttl: str = "5m"
    auto_human_ttl: str = "1h"
    auto_machine_ttl: str = "5m"
    machine_paced_sources: frozenset[str] = frozenset({
        "subagent", "cron", "oneshot", "webhook", "kanban", "api", "api_server", "tool", "batch",
        "curator", "a2a", "msgraph_webhook", "gateway_hygiene",
    })
    write_multiplier_5m: Decimal = Decimal("1.25")
    write_multiplier_1h: Decimal = Decimal(2)
    read_multiplier: Decimal = Decimal("0.1")
    ttl_1h_clamp: str = "Qwen/Alibaba routes drop 1h except measured allow-list routes"
    disabled_values: frozenset[str] = frozenset({"off", "disabled", "no", "none", "false"})
    qwen_alibaba_providers: frozenset[str] = frozenset({
        "opencode", "opencode-go", "opencode-zen", "alibaba",
    })
    measured_1h_providers: frozenset[str] = frozenset({"opencode-go"})
    no_1h_tier_models: frozenset[str] = frozenset({"minimax-m2.5"})


@dataclass(frozen=True)
class BillingModel:
    """A provider's billing rules and published rates."""

    source_url: str
    observed_at: str
    rule: str
    models: dict[str, Any]
    features: dict[str, Any]
    cache: CachePlan = CachePlan()
    # Providers do not share one rate shape: Anthropic/Sonnet have token rates with
    # a whole-request tier exception, Codex bills credits, Nous bills prompt and
    # completion, and OpenRouter passes the provider's list price through.
    kind: str = "token_rates"


_ANTHROPIC_URL = "https://docs.anthropic.com/en/docs/about-claude/pricing"
_ANTHROPIC_RULE = (
    "Cache-read applies to leading tokens also sent in the previous request; the rest pay the "
    "5-minute cache-write rate. 5m write = 1.25x input, 1h write = 2x input, reads = 0.1x input "
    "(0.05x for Opus 5.5 and Fable 5.2). A tiered model chooses its tier from the WHOLE prompt: "
    "cache reads and writes count toward it, and up_to is inclusive."
)

# Anthropic's one cost-model exception: Haiku 5.5 steps 5x above 100,000 prompt
# tokens. Named and replaceable so a caller can bind the tier tuple once.
COST_MODEL_EXCEPTIONS: dict[str, tuple[Tier, ...]] = {
    "haiku-100k-5x": (
        Tier(100_000, TokenRates(D("0.10"), D("0.50"), D("0.01"), D("0.125"), D("0.20"))),
        Tier(None, TokenRates(D("0.50"), D("2.50"), D("0.05"), D("0.625"), D("1.00"))),
    ),
}

# Ordered as published: the digital twin of Anthropic's API billing model is first.
ANTHROPIC = BillingModel(
    source_url=_ANTHROPIC_URL,
    observed_at="2026-11-29",
    rule=_ANTHROPIC_RULE,
    models={
        "claude-fable-5-2": TokenRates(D("8.00"), D("40.00"), D("0.20"), D("10.00"), D("16.00")),
        "claude-opus-5-5": TokenRates(D("4.00"), D("20.00"), D("0.20"), D("5.00"), D("8.00")),
        "claude-sonnet-5-5": TokenRates(D("2.00"), D("10.00"), D("0.10"), D("2.50"), D("4.00")),
        "claude-haiku-5-5": COST_MODEL_EXCEPTIONS["haiku-100k-5x"],
        "claude-fable-5-1": TokenRates(D("10.00"), D("50.00"), D("0.25"), D("12.50")),
        "claude-haiku-4-5": TokenRates(D("1.00"), D("5.00"), D("0.10"), D("1.25")),
        "claude-sonnet-5": TokenRates(D("2.00"), D("10.00"), D("0.20"), D("2.50")),
        "claude-opus-5": TokenRates(D("5.00"), D("25.00"), D("0.50"), D("6.25")),
        "claude-fable-5": TokenRates(D("10.00"), D("50.00"), D("1.00"), D("12.50")),
        "claude-opus-4-8": TokenRates(D("5.00"), D("25.00"), D("0.50"), D("6.25")),
        "claude-opus-4-7": TokenRates(D("5.00"), D("25.00"), D("0.50"), D("6.25")),
        "claude-opus-4-6": TokenRates(D("5.00"), D("25.00"), D("0.50"), D("6.25")),
        "claude-opus-4-5": TokenRates(D("5.00"), D("25.00"), D("0.50"), D("6.25")),
        "claude-sonnet-4-6": TokenRates(D("3.00"), D("15.00"), D("0.30"), D("3.75")),
        "claude-sonnet-4-5": TokenRates(D("3.00"), D("15.00"), D("0.30"), D("3.75")),
    },
    features={
        "batch": "50% off",
        "data_residency": "US-only inference at 1.1x input and output",
        "fast_mode": "2x standard for Opus 5.5 and Fable 5.2 across the full context window",
        "long_context": "1M tokens at standard rates for 4.6+ except Haiku 5.5",
        "web_search": "$10 per 1,000 searches plus standard token costs",
        "managed_agents": "$0.08 per session-hour of active runtime",
        "code_execution": "$0.05 per hour per container after 50 free hours/day org-wide",
        "bash_tool_tokens_4_7_plus": 325,
        "bash_tool_tokens_4_6_and_earlier": 244,
    },
)

CODEX = BillingModel(
    source_url="https://learn.chatgpt.com/docs/pricing",
    observed_at="2026-11-29",
    rule=(
        "ChatGPT Work and Codex share credits. API-key sessions bill at OpenAI API pricing. "
        "Codex credit billing has no separate cache-write charge."
    ),
    kind="credits",
    models={
        "gpt-6-2-astra": CreditRates(D("200"), D("10"), D("1000")),
        "gpt-6-2-sol": CreditRates(D("50"), D("2.5"), D("250")),
        "gpt-6-1-terra": CreditRates(D("25"), D("1.25"), D("125")),
        "gpt-6-luna": CreditRates(D("2.5"), D("0.25"), D("12.5")),
    },
    features={
        "no_cache_write_charge": True,
        "speed_multipliers": "Fast 2x-2.5x, Ultrafast 6x-8x relative to Standard",
        "voice": "$0.05 per minute (1.25 credits/minute on credit billing)",
    },
)

NOUS = BillingModel(
    source_url="https://portal.nousresearch.com/info",
    observed_at="2026-11-29",
    rule=(
        "Subscription gateway over 325 OpenRouter-backed models; subscribers get 10% off "
        "token-billed providers. Hermes 4 is a chat/reasoning model, not recommended for the agent loop."
    ),
    kind="prompt_completion",
    models={
        "hermes-4-70b": PromptCompletionRates(D("0.05"), D("0.20")),
        "hermes-4-405b": PromptCompletionRates(D("0.09"), D("0.37")),
    },
    features={"context": 128_000, "portal_discount": "10% off token-billed providers", "browser_session_minute": 0.0011},
)

OPENROUTER = BillingModel(
    source_url="https://openrouter.ai/pricing",
    observed_at="2026-11-29",
    rule=(
        "No inference markup: the provider's list price on every plan. The fee is charged when "
        "buying credits, not per request; failed and fallback attempts are not billed."
    ),
    kind="pass_through",
    models={},  # 600+ models: their per-model rates come from the provider's list price.
    features={
        "platform_fee_standard": 0.055,
        "platform_fee_business": 0.08,
        "byok_fee_above_25k": 0.05,
        "free_model_limits": "20 rpm, 50/day (1,000/day after $10 of credits)",
    },
)

# Public and replaceable: an engine with its own billing model replaces a key.
BILLING_MODELS: dict[str, BillingModel] = {
    "anthropic": ANTHROPIC,
    "codex": CODEX,
    "nous": NOUS,
    "openrouter": OPENROUTER,
}

# The hot path binds the active model once instead of looking up the dict on every
# request. ``replace_billing_model`` is the only writer that refreshes the binding,
# so a nested lambda/closure captures one object and stays inline-able.
_ACTIVE_PROVIDER = "anthropic"
ACTIVE_MODEL = BILLING_MODELS[_ACTIVE_PROVIDER]


def replace_billing_model(provider: str, model: BillingModel) -> None:
    """Replace a dictionary key and refresh the bound hot-path object."""
    BILLING_MODELS[provider] = model
    if provider == _ACTIVE_PROVIDER:
        global ACTIVE_MODEL
        ACTIVE_MODEL = model


def tier_for(model: BillingModel, model_id: str, prompt_tokens: int) -> TokenRates:
    """Rates for ``model_id`` at ``prompt_tokens``; the first tier whose ``up_to`` holds.

    The whole prompt selects the tier, so a cached prefix can push a request over a
    boundary. Raises ``KeyError`` for an unknown model, as pricing a model we do not
    know must never silently fall back to another model's rates.
    """
    if model.kind != "token_rates":
        raise TypeError(f"{model.kind} billing has no context tier; use its own price function")
    entry = model.models[model_id]
    if not isinstance(entry, tuple):
        return entry
    for tier in entry:
        if tier.up_to is None or prompt_tokens <= tier.up_to:
            return tier.rates
    raise AssertionError("unreachable: the last tier has no upper bound")


def resolve_ttl(
    cache: CachePlan, ttl: str | None, *, source: str | None = None,
    machine_paced: bool | None = None, supports_1h: bool = True,
) -> str:
    """Resolve ``cache_ttl`` to the lease actually used for a request.

    ``auto`` follows Hermes' rule: human-paced sessions get 1h, machine-paced
    sources get 5m. ``machine_paced`` overrides the source table for callers that
    already know the session's pace; ``supports_1h=False`` models a route that
    clamps a requested 1h to 5m. Falsy TTL disables caching and is returned as-is.
    """
    if not ttl:
        return ""
    if ttl.strip().lower() in cache.disabled_values:
        return ttl
    if ttl == "auto":
        pace = machine_paced if machine_paced is not None else (
            (source or "").strip().lower() in cache.machine_paced_sources
        )
        resolved = cache.auto_machine_ttl if pace else cache.auto_human_ttl
    else:
        resolved = ttl
    if resolved not in cache.ttl_options:
        return cache.default_ttl
    if resolved == "1h" and not supports_1h:
        return cache.default_ttl
    return resolved


def price_request(
    model: BillingModel, model_id: str, *, input_tokens: int = 0, output_tokens: int = 0,
    cache_read_tokens: int = 0, cache_write_tokens: int = 0,
) -> Decimal:
    """Price one request in USD, applying the whole-request tier before the rates.

    ``cache_write_tokens`` are billed at the 5-minute write multiplier of the
    selected tier's input rate (the host's default lease); a 1h lease doubles it.
    """
    if model.kind == "credits":
        rates = model.models[model_id]
        return (
            Decimal(input_tokens) * rates.input
            + Decimal(cache_read_tokens) * rates.cached
            + Decimal(output_tokens) * rates.output
        ) / Decimal(1_000_000)
    if model.kind == "prompt_completion":
        rates = model.models[model_id]
        return (
            Decimal(input_tokens + cache_read_tokens + cache_write_tokens) * rates.prompt
            + Decimal(output_tokens) * rates.completion
        ) / Decimal(1_000_000)
    if model.kind == "pass_through":
        raise TypeError("OpenRouter passes the provider's list price through; no local rate card")
    prompt = input_tokens + cache_read_tokens + cache_write_tokens
    rates = tier_for(model, model_id, prompt)
    return (
        Decimal(input_tokens) * rates.input
        + Decimal(output_tokens) * rates.output
        + Decimal(cache_read_tokens) * rates.cache_read
        + Decimal(cache_write_tokens) * rates.cache_write_5m
    ) / Decimal(1_000_000)
