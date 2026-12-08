# models-metadata for Hermes

A Hermes plugin that registers the `models_metadata` tool: it recognizes the models-metadata
grammar a `/models` response carries (`describedby` OCI descriptors) and validates a facts document
or a listing item against it. Keys outside the spec, wrong types and values outside an enum come
back as warnings. The tool never raises on the document and never fails the request: a host keeps
serving what it has.

## Install

    mkdir -p ~/.hermes/plugins/models-metadata
    cp -r . ~/.hermes/plugins/models-metadata/
    hermes plugins enable models-metadata

Then ask for it in chat ("check this /models item against the grammar") or call the tool directly.

## What it checks

- `action=validate_facts`: one facts document (JSON or a path to it), every section it carries.
- `action=validate_listing`: one listing item, or a `{data: [...]}` listing; only the `describedby`
  extension is checked, because a vendor's native members (`id`, `object`, `owned_by`, ...) are the
  vendor's own.
- `action=grammar`: the paths the grammar knows, optionally under one `section`.
- `action=capture_check`: a per-provider capture (provider-layer facts) checked against a candidate
  route `{provider, base_url, model, credentials_present}`. Findings, never changes: a route leg
  that disagrees with the capture's `scope` (never splice captures), `access.credentials_required`
  with no credential resolved (do not pin), and an exhausted `rate_limits.windows` entry whose
  `resets_at` is still ahead (a quota wall: same-route retries cannot succeed before it reopens;
  `windows[].scope` says whether the credential, the account, the model or the route is benched).
  `now` optionally sets the instant the capture is evaluated at (default: the capture's `as_of`).

## Hermes findings this pre-empts

Captured from production Hermes failures, fixed host-side in NousResearch/hermes-agent
#165560 (quota-wall fail-fast, `fallback.quota_wall_failfast_seconds`) and #165570
(keyless-hosted switch failure at switch time; resume rollback to the ambient route):

- A usage-limit 429 whose declared reset sits days out used to burn every same-provider
  retry against the exhausted window, then die — the capture carries `windows[].exhausted`
  + `resets_at` + `scope` so the host switches on the first failure.
- A `/model` switch to a hosted provider with no key in scope used to succeed pinning an
  empty credential and detonate at the next rebuild as a generic "No LLM provider configured"
  — `access.credentials_required` makes the pin itself the failure, at switch time.
- CLI resume kept ambient credentials under a stored route's name after re-resolution
  failed, persisting a mismatched provider/key/endpoint triple into the session row —
  capture vs stored route disagreement on any leg now means capture wins or no restore.

`x-` members are always accepted. The grammar is `grammar.v0.paths.tsv`, generated from
`schemas/facts.v0.json`, `schemas/listing.v0.json` and the Arazzo sources by `scripts/grammar.sh`
in the models-metadata repository.

## Present in Hermes vs new in this change

| Capability | Already in Hermes (unchanged by this PR) | New in this PR |
| --- | --- | --- |
| Fetching `/models` catalogs and resolving context length | `agent/model_metadata.py`: config pin, models.dev, custom-provided overrides, persistent cache, endpoint probes, provider-aware tables | Nothing. The plugin fetches nothing; it validates documents handed to it. |
| Pricing channels (official snapshots, OpenRouter, endpoint `/models`, models.dev) and `estimate_usage_cost` | `agent/usage_pricing.py` | Route-aware cache-write pricing: Anthropic 1h / OpenAI 12h total write rates only from first-party snapshots, OpenRouter/Portal whole-prompt catalog overrides, 4 new Anthropic rows (incl. Haiku's >100K whole-prompt tier). Source matrix: `website/docs/developer-guide/prompt-cache-costs.md`. |
| Grammar validation of `describedby` / facts documents | — | The `models_metadata` tool: `validate_facts`, `validate_listing`, `grammar`, `capture_check` over the 447-path v0 grammar table. |
| Pre-empting quota walls, keyless pins, spliced routes | Host-side fixes in #165560 and #165570 (their own PRs) | `capture_check` findings only. The caller decides; the plugin changes no route. |

Accuracy, stated plainly:

- Pricing sources were read 2026-12-02 (Anthropic and OpenAI first-party docs,
  OpenRouter Models API and pricing-override docs, Nous Portal catalog). Thresholds are
  whole-prompt and strictly-above; a published zero is a price; an unpublished
  long-lifetime rate or a time-conditioned override is **unknown**, never borrowed from
  another route's catalog. No inference A/B or invoice measurement backs these rates:
  they are cost estimates from controlled usage, and a marker or requested TTL is not
  proof of a granted cache hit.
- The grammar table is a v0 snapshot (447 unique paths) generated from the JSON Schemas
  and Arazzo sources in `0xCopy/models-metadata`. Validation is lenient by design:
  unknown members and out-of-enum values are warnings, `x-` members always pass, the
  document is never mutated, and the tool never raises on it. Accuracy is therefore
  "conforms to grammar v0 as shipped", not "conforms to whatever upstream publishes next".
- Non-capabilities: no automatic validation of live `/models` responses (the tool is
  opt-in per call), no fetching, no pricing, no route mutation.
