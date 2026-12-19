---
sidebar_position: 15
title: "Google Vertex AI"
description: "Use Hermes Agent with Gemini on Google Cloud Vertex AI — OAuth2 service account or ADC, GCP billing and quotas, no static API key"
---

# Google Vertex AI

Hermes Agent supports **Gemini models on Google Cloud Vertex AI** through Vertex's OpenAI-compatible endpoint. Unlike [Hermes Agent with Gemini](./google-gemini.md) (which connects via your Google AI Ultra plan or a Gemini API key against `generativelanguage.googleapis.com`), Vertex gives you **enterprise-grade rate limits and GCP billing/credits**, and is the right choice when you want Gemini usage to draw on your Google Cloud account.

:::info[Vertex authenticates with OAuth2, not an API key]
Vertex has **no static API key** for the standard endpoint. Every request needs a short-lived **OAuth2 access token** (≈1 hour TTL) minted from either a service-account JSON or Application Default Credentials (ADC). Hermes mints and **auto-refreshes** these tokens for you — you never paste a token by hand. This is why pasting a temporary token into a custom provider's `api_key` field does not work: it expires mid-session.
:::

## Prerequisites

- **A Google Cloud project** with the **Vertex AI API enabled** and billing active.
- **Credentials**, one of:
  - a **service-account JSON** key file with the `roles/aiplatform.user` role, or
  - **Application Default Credentials** via `gcloud auth application-default login` (or the metadata server when running on a GCP VM).
- **`google-auth`** — installed automatically the first time you select Vertex (lazy install). Run `hermes setup` to repair a managed install if that fails.

## Quick Start

```bash
# Option A — service account JSON (recommended for servers / gateways)
echo "VERTEX_CREDENTIALS_PATH=/path/to/service-account.json" >> ~/.hermes/.env

# Option B — Application Default Credentials (good for local dev)
gcloud auth application-default login

# Select Vertex as your provider
hermes model
# → Choose "More providers..." → "Google Vertex AI"
# → Enter your GCP project ID (or leave blank to use the one in your credentials)
# → Choose a region (default: global)
# → Select a Gemini model

# Start chatting
hermes chat
```

## Configuration

Vertex splits its settings by sensitivity:

- The **credential path** is a pointer to a secret and lives in `~/.hermes/.env`.
- **Project ID and region** are non-secret routing settings and live in `~/.hermes/config.yaml`.

`~/.hermes/.env`:

```bash
# One of these (checked in this order); omit both to use ADC:
VERTEX_CREDENTIALS_PATH=/path/to/service-account.json
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
```

`~/.hermes/config.yaml`:

```yaml
model:
  default: google/gemini-3-flash-preview
  provider: vertex

vertex:
  project_id: my-gcp-project   # blank → use the project embedded in the credentials
  region: global               # "global" is required for the Gemini 3.x previews
```

:::tip[Environment variables win over config.yaml]
`VERTEX_PROJECT_ID` and `VERTEX_REGION` override the `vertex.project_id` / `vertex.region` values in `config.yaml`. Use them for per-shell overrides; keep the durable settings in `config.yaml`.
:::

### How authentication works

1. Hermes resolves credentials in this order: `VERTEX_CREDENTIALS_PATH` → `GOOGLE_APPLICATION_CREDENTIALS` → ADC.
2. It mints an OAuth2 access token (`cloud-platform` scope) and caches it, refreshing when the token is within 5 minutes of expiry.
3. The token is handed to a standard OpenAI client pointed at the Vertex endpoint:
   ```text
   https://aiplatform.googleapis.com/v1beta1/projects/{project}/locations/{region}/endpoints/openapi
   ```
   Regional locations use a `{region}-aiplatform.googleapis.com` host instead.
4. If a session runs longer than the token lifetime and a request returns `401`, Hermes re-mints the token and retries automatically. On a long-running gateway, if ADC's refresh token has itself expired, Hermes falls back to the service-account JSON when one is configured.

## Available Models

Vertex requires the `google/` vendor prefix on model IDs. The `hermes model` picker offers:

| Model | ID |
|-------|----|
| Gemini 3.8 Flash | `google/gemini-3.8-flash` |
| Gemini 4 Neon | `google/gemini-4-neon` |
| Gemini Helium | `google/gemini-helium` |
| Gemini 4 Hydrogen | `google/gemini-4-hydrogen` |
| Gemini 4 Carbon | `google/gemini-4-carbon` |
| Gemini 4 Argon | `google/gemini-4-argon` |
| Gemini 3.7 Flash | `google/gemini-3.7-flash` |
| Gemini 3.1 Pro Preview | `google/gemini-3.1-pro-preview` |
| Gemini 3 Pro Preview | `google/gemini-3-pro-preview` |
| Gemini 3 Flash Preview | `google/gemini-3-flash-preview` |
| Gemini 3.5 Flash-Lite | `google/gemini-3.5-flash-lite` |
| Gemini 3.1 Flash Lite Preview | `google/gemini-3.1-flash-lite-preview` |

:::warning[Gemini 2.5 Deprecation (December 1)]
Google is deprecating `gemini-2.5-pro` and `gemini-2.5-flash` on **December 1**. Migrate existing Vertex configs from `google/gemini-2.5-pro` to `google/gemini-3.8-flash` and from `google/gemini-2.5-flash` to `google/gemini-3.5-flash-lite`.
:::

:::note[`global` region for Gemini 3.x]
The Gemini 3.x preview models and the Gemini 4 models are served through the `global` endpoint. Regional endpoints (`us-central1`, etc.) may 404 them. Leave `region: global` unless you have a specific reason to pin a region.
:::

## Switching Models Mid-Session

```text
/model google/gemini-3-pro-preview
/model google/gemini-3-flash-preview
```

`/model` switches among already-configured providers and models; it does not collect new credentials. Configure Vertex with `hermes model` first.

## Reasoning / Thinking

Vertex exposes Gemini's thinking budget through the OpenAI-compatible surface. Hermes maps its reasoning-effort setting onto `extra_body.google.thinking_config` automatically, so `reasoning_effort` works the same way it does on other Gemini surfaces. On Gemini Helium, Gemini 4 Hydrogen, and Gemini 4 Neon, the `xhigh`, `max` and `ultra` efforts send the `xhigh` thinking level; Gemini 4 Argon and Carbon stop at `high`. Gemini Helium also supports `minimal` as its floor (for `none` and `minimal`, with thoughts hidden for `none`); Argon, Carbon, Hydrogen, and Neon stay at `low`. Long decode (output past 64K) is not available on this surface.

## Diagnostics

```bash
hermes doctor
```

The doctor reports whether Vertex credentials can be resolved (service-account path or ADC) and whether the provider is configured.

## Troubleshooting

### "Vertex AI credentials could not be resolved"

Hermes found neither a service-account JSON nor working ADC. Either set `VERTEX_CREDENTIALS_PATH` in `~/.hermes/.env`, or run `gcloud auth application-default login`. If your project isn't embedded in the credentials, set `vertex.project_id` in `config.yaml`.

### `google-auth` not installed

Hermes lazy-installs it the first time you select the Vertex provider. If that fails, run `hermes setup` to repair the managed install.

### 404 on Gemini 3.x models

You are probably on a regional endpoint. Set `region: global` in the `vertex:` section of `config.yaml` (or unset `VERTEX_REGION`).

### 403 / permission denied

The service account (or your ADC identity) needs the `roles/aiplatform.user` role on the project, and the Vertex AI API must be enabled for that project.

### 429 `RESOURCE_EXHAUSTED` on every model

Not every 429 is a rate limit. A per-minute quota arrives with a `quotaMetric` and usually a `retryDelay` in the error body, names the dimension you exhausted, and clears when you wait — backoff and fallbacks handle it. A 429 that carries **neither** field, and that fails on every model in the generation including ones you have never called, is different: Vertex is declining to serve that Gemini generation to this project at all. The ceiling is on the project, not the request, so no retry, fallback, or reasoning-effort change moves it.

Confirm it in one call — run the same model from a second project:

```bash
hermes -z -m google/gemini-4-neon "reply OK"   # with vertex.project_id = <other project>
```

If that returns `OK`, your Hermes configuration is correct and the restriction is on the project. Resolve billing and model access for `vertex.project_id`, or point Hermes at a project that already serves the generation:

```bash
hermes config set vertex.project_id <project-that-serves-the-generation>
```

The entitlement is per project *and* per generation, so a project that serves Gemini 3.8 Flash is not guaranteed to serve Gemini 4 — test the exact model you intend to run.

## Related

- [Hermes Agent with Gemini](./google-gemini.md) — Google AI Ultra plan or Gemini API key without GCP
- [AWS Bedrock](./aws-bedrock.md) — another native cloud-provider integration
- [AI Providers](../integrations/providers.md)
- [Configuration](../user-guide/configuration.mdx)
