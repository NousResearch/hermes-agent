# LiteLLM Proxy

Provider profile for a self-hosted [LiteLLM Proxy](https://docs.litellm.ai/docs/proxy/quick_start)
gateway: one OpenAI-compatible `/v1` endpoint in front of any mix of upstream providers, with
virtual keys, budgets and server-side spend tracking.

## Setup

```bash
export LITELLM_API_KEY="sk-..."          # virtual key issued by your proxy
export LITELLM_BASE_URL="http://llm.internal:4000/v1"   # your proxy's OpenAI-compatible endpoint
hermes model                             # pick a model the proxy serves
```

`hermes doctor` probes `{base_url}/models` once the base URL is configured.

## /usage

`/usage` reports the key's spend via the proxy's `GET /key/info` route: spend against the
key's `max_budget` for the current budget period (with the reset time when the proxy sets
`budget_reset_at`), plus the lifetime total. Keys without a budget show totals only.
