# Prompt-cache costs by billing route

`agent/usage_pricing.py` estimates charges from normalized provider usage.
The billing route owns the price: calling a Claude or GPT model through an
aggregator does not make it a first-party Anthropic or OpenAI invoice.
This is accounting and the price input to cache-maintenance decisions, not a
claim that placing a marker guarantees a hit or a particular saving.

## Official sources

Sources checked on 2026-12-02:

| Billing route | Prices | Cache contract |
| --- | --- | --- |
| Anthropic | [Model prices](https://platform.claude.com/docs/en/about-claude/pricing#model-pricing), [whole-prompt context tier](https://platform.claude.com/docs/en/about-claude/pricing#long-context-pricing) | [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) |
| OpenAI | [API pricing](https://developers.openai.com/api/docs/pricing) | [Model differences](https://developers.openai.com/api/docs/guides/prompt-caching#summary-of-model-differences), [cache lifetimes](https://developers.openai.com/api/docs/guides/prompt-caching#cache-lifetime-gpt-5-6-and-later) |
| OpenRouter | [Models API](https://openrouter.ai/docs/api/api-reference/models/get-models), [conditional price overrides](https://openrouter.ai/docs/client-sdks/python/components/pricingoverride) | [Prompt caching and sticky routing](https://openrouter.ai/docs/guides/best-practices/prompt-caching) |
| Nous Portal | [Portal prices](https://portal.nousresearch.com/models), [live catalog](https://inference-api.nousresearch.com/v1/models), [API specification](https://portal.nousresearch.com/api/openapi) | Use only Portal-published data for billing. The public catalog does not establish every model's retention, renewal, or cache-boundary behavior. |

Catalog rates are USD per token; bundled snapshots are USD per million tokens.
The Portal prices page displays Portal and list prices separately. Its catalog's
`pricing.original` is not the price used for Portal estimates.

## What the estimator does

- Preserves numeric and string zero prices. Missing, negative sentinel, and
  non-finite values are not zero. An unavailable rate for a used token bucket
  makes the total unknown.
- Keeps ordinary input, cached input, and cache writes in separate buckets.
  Cache-write rates replace the ordinary-input rate for those tokens; they
  are not a surcharge on input already counted.
- Reads reported cache-write lifetimes from Anthropic `cache_creation` and
  OpenAI-style `input_tokens_details` or `prompt_tokens_details`.
  A requested TTL is not proof that the provider granted it.
- Prices first-party Anthropic 1-hour writes at its documented total write
  rate, and first-party OpenAI 12-hour writes at its documented total write
  rate. Shorter writes retain their own rate. Context-tier pricing applies
  to the entire request, not just the tokens above the threshold.
- Uses OpenRouter and Portal catalog `pricing.overrides` for whole-prompt
  thresholds. `min_prompt_tokens` is strictly greater-than; applicable entries
  are applied in catalog order, later entries winning per price key. Missing
  price keys inherit the earlier/base price. Reads and writes count toward
  total prompt length.
- Uses the aggregator's published `input_cache_write_1h` when present,
  including zero. A reported long-lived write without a published rate is
  unknown, not silently charged at the short-lived rate. No hypothetical
  `input_cache_write_12h` catalog property is assumed.
- Refuses time-conditioned catalog overrides when the request instant is not
  available, rather than treating their base price as unconditional.
- Retains provider-reported costs as authoritative where the provider profile
  already supplies them. Catalog calculations remain estimates.

The four added Anthropic entries use the existing snapshot channel, not a new
provider-registration price dictionary. Haiku's threshold is checked at
100,000 and 100,001 prompt tokens. The registration and context-engine APIs
are unchanged. Bedrock's pre-existing one-hour write calculation is unchanged;
this four-route verification does not validate Bedrock's rates.

## Cache-maintenance policy already on main

Main already has route-specific TTL ceilings, automatic TTL selection,
request-local cache plans, stable-prefix handling, and learned route behavior.
`agent/prompt_cache_routes.py` records observations keyed by provider, endpoint,
model and explicit/implicit mode. Repeated misses or writes on an unchanged
replay can stop keep-alives. Those observations are runtime evidence, not
provider documentation or a guarantee about other routes.

The existing warmer compares refresh spend with the miss it aims to avoid and
refuses maintenance when its cost cannot be estimated. Better accounting is
necessary for that decision, but accounting tests do not prove actual savings.
Neither a positive cache-write price nor a registration property alone proves
that an endpoint supports explicit cache markers.

## Verification and limits

The regression tests use controlled catalog and usage inputs to verify routing,
zero rates, missing rates, whole-prompt boundaries, and mixed write lifetimes.
Public catalog retrieval checks the published data shape without making paid
inference calls. Neither is a measurement of cache retention or invoice savings.
A billing A/B needs matching requests to the same route/model, provider-reported
read/write usage and actual cost, including maintenance calls, cold starts,
expiry and failures. Do not describe a simulated cache as that experiment.
