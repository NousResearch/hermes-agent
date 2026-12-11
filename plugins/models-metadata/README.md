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

## Easy Hermes integration and future-forward model-generation updates

This is a drop-in Hermes plugin for validating OpenAI-compatible `/models` metadata: copy the
directory, enable it, and the `models_metadata` tool appears — no core patch, no provider SDK,
and no change to how Hermes fetches or resolves models. It works on any listing item or facts
document handed to it, checks only the `describedby` extension (a vendor's native `id`,
`object` and `owned_by` members stay the vendor's own), and returns warnings instead of
raising, so validation can sit in front of model selection, pricing or routing without ever
blocking a request.

New model generations are a data update, not a code change. A new generation arrives as facts
documents at the model, provider and account layers, reached through the same Arazzo workflows;
while those facts use paths the shipped grammar already knows, this plugin validates them as
they are. When the upstream schemas or Arazzo sources add paths, regenerate
`grammar.v0.paths.tsv` with `scripts/regenerate-grammar.sh` here: it pins the spec rev
(`nix/grammar.nix` pins the source, `flake.nix` builds the table) and runs the upstream
`scripts/grammar.sh` jq pipeline. The oracle walks the generated table, so generation updates never
need oracle rewrites. The `describedby` descriptor's sha256 digest and size pin which exact
Arazzo document a listing points at, so each generation update is explicit and verifiable
rather than ambient drift.

## Identity: this plugin vs the spec's sample code

`models-metadata` names both the spec at `0xCopy/models-metadata` and this Hermes plugin; they are
not the same artifact even when they carry the same word. The spec owns the JSON Schemas, the
Arazzo sources and the `scripts/grammar.sh` codegen. This plugin is the Hermes-side integration: it
embeds the generated table, registers the `models_metadata` tool through the plugin API, and
implements `capture_check` against host route facts. It ships none of the spec's runner or sample
code and is not a reference implementation of it.

The spec is pinned at `9b7cc8abac8f537e6f471d5b907aa022e17393b4` (2026-12-10). Regenerate with
`scripts/regenerate-grammar.sh` (jq required); the nix pin is `nix/grammar.nix` and the flake
package is `.#grammar`.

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
#165560 (quota-wall fail-fast, `fallback.quota_wall_failfast_seconds`) and #166147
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

## The Arazzo side: the spec a consumer sees vs the convenience code it does not

A listing item's `describedby` descriptor (OCI: media type
`application/vnd.oai.workflows+json;version=1.1.0`, sha256 digest, size, URLs) points at an
Arazzo 1.1 document. That document is the whole wire contract: `sourceDescriptions` (the
provider's own published OpenAPI description plus the facts host, `openapi/facts-host.v0.json`,
serving `/facts/{document}`) and `workflows` whose steps name operations with parameters,
success criteria and outputs that land on facts paths — e.g. upstream `arazzo/openai`
(`api`, `codex_on_chatgpt_plan`), `arazzo/claude-sonnet-5.5` (`anthropic`, `openrouter`,
`nous`) and `arazzo/ollama` (`profile`, `account`).

That declarative side is all a spec-only consumer ever sees. Google's Gemini CLI, mapped in
the upstream `spec/coverage.md` (16 of its per-model configuration fields land on facts paths),
reads the Arazzo document and facts documents and executes them with its own runner, following
the adapter recipe (`spec/recipe.md`) itself. It does not see — and the spec does not require —
the code-generation convenience built around the same documents upstream: the pinned runner
packages (Python wraps Jentic `arazzo-runner` 0.9.6, including rewriting
`$sourceDescriptions.<name>.<operationId>` to the bare id that runner resolves;
JS wraps `@usearazzo/runner`), `scripts/describe.py` refreshing descriptor digests, or
`scripts/resolve.py` statically resolving workflows into `examples/effective/`. Those are
local conveniences for hosts and clients that choose them; none of them travel with the spec.

This plugin sits on the spec side of that boundary. Its grammar is flattened from the schemas
*and* the Arazzo sources, so a fact is only "known" when a workflow step can actually produce
it. It validates documents against that grammar and mirrors workflow step checks as
`capture_check` findings. It does not run Arazzo workflows, fetch `sourceDescriptions`, verify
descriptor digests, or ship runner code — a host that wants execution runs a runner of its own
on the same documents Google's side runs.

## Present in Hermes vs new in this change

| Capability | Already in Hermes (unchanged by this PR) | New in this PR |
| --- | --- | --- |
| Fetching `/models` catalogs and resolving context length | `agent/model_metadata.py`: config pin, models.dev, custom-provided overrides, persistent cache, endpoint probes, provider-aware tables | Nothing. The plugin fetches nothing; it validates documents handed to it. |
| Pricing channels (official snapshots, OpenRouter, endpoint `/models`, models.dev) and `estimate_usage_cost` | `agent/usage_pricing.py` | Nothing. Pricing is a separate PR; this plugin only validates documents handed to it. |
| Grammar validation of `describedby` / facts documents | — | The `models_metadata` tool: `validate_facts`, `validate_listing`, `grammar`, `capture_check` over the 549-path v0 grammar table. |
| Pre-empting quota walls, keyless pins, spliced routes | Host-side fixes in #165560 and #166147 (their own PRs) | `capture_check` findings only. The caller decides; the plugin changes no route. |

Accuracy, stated plainly:

- Pricing sources were read 2026-12-02 (Anthropic and OpenAI first-party docs,
  OpenRouter Models API and pricing-override docs, Nous Portal catalog). Thresholds are
  whole-prompt and strictly-above; a published zero is a price; an unpublished
  long-lifetime rate or a time-conditioned override is **unknown**, never borrowed from
  another route's catalog. No inference A/B or invoice measurement backs these rates:
  they are cost estimates from controlled usage, and a marker or requested TTL is not
  proof of a granted cache hit.
- The grammar table is a v0 snapshot (549 unique paths) generated from the JSON Schemas
  and Arazzo sources in `0xCopy/models-metadata`. Validation is lenient by design:
  unknown members and out-of-enum values are warnings, `x-` members always pass, the
  document is never mutated, and the tool never raises on it. Accuracy is therefore
  "conforms to grammar v0 as shipped", not "conforms to whatever upstream publishes next".
- Non-capabilities: no automatic validation of live `/models` responses (the tool is
  opt-in per call), no fetching, no pricing, no route mutation.
