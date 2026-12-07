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
