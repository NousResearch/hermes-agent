# models-metadata for Hermes

A Hermes plugin that registers the `models_metadata` tool and wires the same 24-hour live `/models`
catalog into `/model`. It does three jobs:

1. **Live model catalogs from each provider's `/models` API**, cached for 24 hours, so hardcoded
   provider listings never cap what model selection can offer when an API key is configured.
2. **Model selection reads that catalog through Hermes' public provider surface**: when the
   plugin's `register` runs, each api_key `ProviderProfile` is re-registered (via
   `providers.register_provider`) as a subclass whose documented hooks read the 24h cache:
   `picker_catalog` supplies the provider's chat-capable listing ids, `live_context_length` /
   `get_model_context_length` supply the listing item's context window, and `model_capabilities`
   supplies the listing item's capability flags. No core function is imported privately or
   replaced in place; when the provider's `/models` endpoint is unreachable its original catalog
   and profile behavior stand.
3. **Grammar validation** of models-metadata documents (the extension a `/models` response carries
   as `describedby` OCI descriptors). Keys outside the spec, wrong types and values outside an enum
   come back as warnings. The tool never raises and never changes the document: a host keeps serving
   what it has.

## Install

    mkdir -p ~/.hermes/plugins/models-metadata
    cp -r . ~/.hermes/plugins/models-metadata/
    hermes plugins enable models-metadata

For a profile with its own `plugins/` directory, symlink the installed directory into it
(`ln -s ~/.hermes/plugins/models-metadata ~/.hermes/profiles/<profile>/plugins/models-metadata`)
and enable it there (`hermes -p <profile> plugins enable models-metadata`).

## Live model catalogs (24-hour cache)

Every `/models` fetch keeps each item's own metadata members (a `context_window` field, `model_type`
/ `type`, `supports_tools`, `supports_thinking`, `supports_structured_output`, `output_modalities`),
not only the id:

- **Filter**: the picker's list drops items the metadata proves cannot serve a chat turn
  (`model_type` embedding/rerank/detector/generation, image/video-only `output_modalities`,
  `supported_endpoints` without a chat/completions/messages endpoint, or — when an item carries no
  metadata — an id naming an embedding, reranker, detector, TTS or generator endpoint). Unknown
  metadata fails open.
- **Interpret**: a listing item's `context_window` / `context_length` / `max_model_len` fills the
  model's context window when the shared facts catalog has no entry for the route; `supports_tools`,
  `supports_thinking` and `supports_structured_output` fill the picker's capability flags and the
  `/model` switch summary.
- `action=live_models` (args `provider` and/or `base_url`, optional `force`): lists the model ids a
  provider's own `/models` API returns. Route resolution borrows Hermes' provider registry and
  provider profiles (API-key env vars, base URLs, provider-specific listing calls such as Anthropic's
  paginated `/v1/models` or Codex's catalog). A `base_url` with no provider id is probed directly
  (`{base_url}/models`, `/v1/models` fallback), so a provider Hermes has no hardcoded listing for is
  still selectable.
- `action=validate_model` (args `model`, `provider` and/or `base_url`, optional `force`): checks a
  model id against that live listing and returns `found`, `matched` and close-match `suggestions`.

The listing is cached per route (provider, base URL, api mode, credential digest — never the
credential itself) in `$HERMES_HOME/models-metadata/live-models/<provider>-<hash>.json` for **24
hours** (`ttl_hours: 24`). Inside the TTL no socket is opened; past it the listing is refreshed, and
if the endpoint fails a stale copy is served with a warning. `force: true` refreshes immediately.
Errors are always warnings; `live_models` never raises. Opening `/model` on a provider writes or
reads the same cache file, so `~/.hermes/models-metadata/live-models/<provider>-<hash>.json` is the
evidence the catalog ran for that provider.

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
