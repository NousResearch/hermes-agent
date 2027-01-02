---
sidebar_position: 11
title: Model Catalog
description: Remotely-hosted manifest driving curated model picker lists for OpenRouter and Nous Portal.
---

# Model Catalog

Hermes fetches curated model lists for **OpenRouter** and **Nous Portal** from a JSON manifest hosted alongside the docs site. This lets maintainers update picker lists without shipping a new `hermes-agent` release.

When the manifest is unreachable (offline, network blocked, hosting failure), Hermes silently falls back to the in-repo snapshot that ships with the CLI. The manifest never breaks the picker — worst case you see whatever list was bundled with your installed version.

## Live manifest URL

```
https://hermes-agent.nousresearch.com/docs/api/model-catalog.json
```

Published on every merge to `main` via the existing `deploy-site.yml` GitHub Pages pipeline. The canonical source lives at `apps/docs/public/api/model-catalog.json`. Keep `website/static/api/model-catalog.json` byte-identical for released clients that still fetch its raw GitHub URL.

## Schema

```json
{
  "version": 1,
  "updated_at": "2026-04-25T22:00:00Z",
  "metadata": {},
  "providers": {
    "openrouter": {
      "metadata": {},
      "models": [
        {"id": "z-ai/glm-5.3",         "description": "default", "default": true},
        {"id": "moonshotai/kimi-k3",   "description": "recommended", "metadata": {}},
        {"id": "openai/gpt-5.4",       "description": ""}
      ]
    },
    "nous": {
      "metadata": {},
      "models": [
        {"id": "z-ai/glm-5.3", "default": true},
        {"id": "anthropic/claude-opus-4.7"},
        {"id": "moonshotai/kimi-k3"}
      ]
    }
  }
}
```

Field notes:

- **`version`** — integer schema version. Future schemas bump this; Hermes refuses manifests with versions it doesn't understand and falls back to the hardcoded snapshot.
- **`metadata`** — free-form dict at the manifest, provider, and model level. Any keys. Hermes ignores unknown fields, so you can annotate entries (`"tier": "paid"`, `"tags": [...]`, etc.) without coordinating a schema change.
- **`description`** — OpenRouter-only. Drives picker badge text (`"recommended"`, `"free"`, `"default"`, or empty). Nous Portal doesn't use this.
- **`default`** — exactly one entry per provider may carry `"default": true`. That model is the **silent default**: what Hermes lands on when the user never selected a model (GUI onboarding confirm card, `provider` configured with no `model`, empty `model.default`). Read cache-only at runtime (`get_default_model_from_cache`) so hot resolution paths never hit the network; when no cached manifest exists, Hermes falls back to the in-repo `PREFERRED_SILENT_DEFAULT_MODEL` constant, which must match the labeled entry. This lets maintainers rotate the silent default without shipping a release. It is deliberately a capable low-cost model, never the priciest flagship.
- **Pricing and context length** are NOT in the manifest. Those come from live provider APIs (`/v1/models` endpoints, models.dev) at fetch time.

## Fetch behavior

| When | What happens |
|---|---|
| No picker open | There is no periodic refresh. At startup, the classic CLI and TUI warm the picker cache once in the background. This can fetch a missing or stale manifest and provider model lists. Other model list reads can also refresh the manifest |
| Picker opened, disk cache fresh (younger than `ttl_minutes`, default 20) | No manifest request. Provider lists refresh separately |
| Picker opened, disk cache stale | The saved list shows at once and one conditional request (`If-None-Match`) asks whether it changed. A `304` or a `200` with the same content restarts the TTL without replacing the list. Only a changed list wakes open pickers |
| A replaced list lands while a picker is open | The TUI and Desktop pickers update in place and keep the highlighted model. OpenRouter's row follows a moment later, once its list is re-filtered against OpenRouter's live catalog in the background. The classic CLI `/model` waits up to 1.5 s for the answer before it draws. Messaging pickers (Telegram, Discord, Slack) show the new list on the next open |
| `/model --refresh`, `hermes model --refresh`, **Refresh models** | Revalidates the manifest now and re-probes every provider |
| Network failure with cache | Silent fallback to cache, one log line; that URL is not retried for 5 minutes |
| Network failure, no cache | Silent fallback to in-repo snapshot |
| Manifest fails schema validation | Treated as unreachable |

Hermes saves the list in `~/.hermes/cache/model_catalog.json`. The adjacent `model_catalog.confirmed.json` records the source URL, ETag, confirmation time and a hash of the list. Hermes only uses that record if the hash matches the saved list.

### Per-provider model lists in the GUI picker

The Desktop, TUI and dashboard pickers (`model.options`) build each provider's row from the disk-cached live catalog (`~/.hermes/provider_models_cache.json`) or, when nothing is cached yet, the curated list. Opening the picker never waits on a provider's `/v1/models` probe or on an auth probe: stale or missing catalogs are refreshed in a background thread and land on the next open, so one slow, rate-limited or unreachable provider cannot hold the whole picker on its loading state. **Refresh models** (or `/model --refresh`) is the explicit action that busts the cache and probes every provider live.

## Config

```yaml
model_catalog:
  enabled: true
  url: https://hermes-agent.nousresearch.com/docs/api/model-catalog.json
  ttl_minutes: 20
  providers: {}
```

Set `enabled: false` to disable remote fetch entirely and always use the in-repo snapshot. `ttl_minutes` sets how long a fetched or confirmed copy counts as fresh; the legacy `ttl_hours` key is still honoured if you set it explicitly.

### Per-provider override URLs

Third parties can self-host their own curation list using the same schema. Point a provider at a custom URL:

```yaml
model_catalog:
  providers:
    openrouter:
      url: https://example.com/my-openrouter-curation.json
```

The overriding manifest only needs to populate the provider block(s) it cares about. Other providers continue to resolve against the master URL.

### OpenRouter live free models

The manifest lists OpenRouter ids in a curated order; the picker then filters that list against OpenRouter's live `/v1/models` catalog (tool support, free pricing). A live model that the curated list does not name is appended after it with the `free` badge when it is explicitly free (both `prompt` and `completion` prices present and zero) and advertises `tools` in `supported_parameters`. A row with a missing price field or no `tools` declaration is never appended: those defaults are only trusted for ids somebody curated. This applies to a custom OpenRouter curation URL as well: the custom list keeps its order and live free models follow it. When no curated id survives the live filter, the previously saved list is served unchanged instead.

### Hiding providers from the picker

`excluded_providers` lets you hide specific providers from the `/model` picker even when valid credentials exist. Useful when credentials are present for legacy or testing providers that shouldn't appear in normal use (e.g. an old Copilot or OpenRouter token still cached in `auth.json` or discovered via the `gh` CLI).

```yaml
model_catalog:
  excluded_providers:
    - copilot
    - openrouter
    - openai
```

The exclusion is matched case-insensitively against every key a provider can surface under — the Hermes id and models.dev id (built-in mapped providers), the overlay pid and resolved Hermes slug (overlay providers), and the canonical slug (canonical providers) — so a single entry like `copilot` hides the provider regardless of which section emits it. It is honored by every `/model` picker surface: the gateway interactive/text pickers, the TUI picker, and the interactive `hermes model` CLI picker. An empty list (or omitting the key) has no effect.

## Updating the manifest

Maintainers:

```bash
# Re-generate from the in-repo hardcoded lists (keeps manifest in sync after
# editing OPENROUTER_MODELS or _PROVIDER_MODELS["nous"] in hermes_cli/models.py).
python scripts/build_model_catalog.py
```

Then PR both generated copies, `apps/docs/public/api/model-catalog.json` and `website/static/api/model-catalog.json`, to `main`. The docs site auto-deploys on merge and the new manifest is live within a few minutes.

You can also hand-edit the JSON directly for fine-grained metadata changes that don't belong in the in-repo snapshot — the generator script is a convenience, not the single source of truth.
