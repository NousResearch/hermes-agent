---
sidebar_position: 15
title: "Subscription Proxy"
description: "Use your Nous Portal subscription (or other OAuth provider) as an OpenAI-compatible endpoint for external apps"
---

# Subscription Proxy

The subscription proxy is a local HTTP server that lets external apps —
OpenViking, Karakeep, Open WebUI, anything that speaks OpenAI-compatible
chat completions — use your Hermes-managed provider subscription as their
LLM endpoint. The proxy attaches the right credentials (refreshing them
automatically) so the app never needs a static API key.

This is different from the [API server](./api-server.md):

| | API server | Subscription proxy |
|---|---|---|
| What it serves | Your agent (full toolset, memory, skills) | Raw model inference |
| Use case | "Use Hermes as a chat backend" | "Use my Portal sub from another app" |
| Auth | Your `API_SERVER_KEY` | The proxy's own token (it attaches the real credential) |
| Tool calls | Yes — the agent runs tools | No — passthrough only |

Use the API server when you want the **agent** as a backend. Use the
proxy when you just want **the model** through your subscription.

## Quick Start

### 1. Log into your provider (one-time)

```bash
hermes portal
```

This opens your browser for the Nous Portal OAuth flow. Hermes stores
the refresh token in `~/.hermes/auth.json` — the same place all Hermes
provider logins live.

### 2. Start the proxy

```bash
hermes proxy start
```

```
Hermes proxy for Nous Portal
  Listening on:  http://127.0.0.1:8645/v1
  Forwarding to: (resolved per-request from your subscription)
  API key:       9f3k...
                 (minted; also in ~/.hermes/proxy_token, reused until that file is deleted)
```

A later start in the same profile prints `(reused from ~/.hermes/proxy_token; delete that file to rotate it)`
instead, so every proxy you run in one profile accepts the same key.

Leave this running in the foreground. Use `tmux`, `nohup`, or a systemd
unit if you want it to survive logout. When stderr is not a terminal (a systemd unit, or output
redirected to a file), the banner names the token file instead of printing the key; read the key
from that file.

### 3. Point your app at it

Any OpenAI-compatible app config takes the same triple:

```
Base URL:   http://127.0.0.1:8645/v1
API key:    the token in ~/.hermes/proxy_token (hermes proxy start also shows it on a terminal)
Model:      Hermes-4-70B    # or Hermes-4.3-36B, Hermes-4-405B
```

Every other local OS account can reach a loopback port, so the proxy
answers only callers that send its token as a Bearer token in the `Authorization` header.
The first start mints a token and, once the port is bound, writes it
owner-only (0600 on POSIX; on Windows the file inherits its directory's permissions)
to `proxy_token` in the active profile's home (`~/.hermes/proxy_token`
for the default profile). Later starts in that profile, including a second
proxy on another port or provider, reuse it, so the token persists across
restarts until you delete the file. A file that is a link, readable by other
accounts, or not a usable token is replaced with a fresh one. To choose the
value yourself, set `HERMES_PROXY_TOKEN` in that profile's `.env` (no leading
or trailing whitespace, no control or non-ASCII characters); it wins over the file.
The token never leaves the proxy: it attaches your real Portal credential to
the upstream request instead. Refreshes happen automatically when the bearer
approaches expiry.

## Available providers

```bash
hermes proxy providers
```

Currently shipped: `nous` (Nous Portal), `xai` (xAI / Grok), and
`opencode-go` (OpenCode Go — an API-key provider that reads
`OPENCODE_GO_API_KEY`, optionally `OPENCODE_GO_BASE_URL`, from the profile's
`.env`). More providers can be added by implementing the `UpstreamAdapter`
interface in `hermes_cli/proxy/adapters/`.

### OpenCode Go

`hermes proxy start --provider opencode-go` (alias `go`) attaches the same
OpenCode Go key your Hermes model configuration uses and forwards to
`https://opencode.ai/zen/go/v1` by default. Allowed paths follow the relay's
per-model API surfaces: `/v1/chat/completions`, `/v1/responses` (gpt/grok/muse
models), `/v1/messages` (Claude/MiniMax/Qwen models) and `/v1/models`.
OpenAI-compatible clients use the standard `http://127.0.0.1:8645/v1` base
URL; an Anthropic-Messages client should use the bare
`http://127.0.0.1:8645` base so its own `/v1/messages` path reaches the
proxy's `/v1/messages` route (the proxy accepts the caller token as either
`Authorization: Bearer` or an Anthropic-style `x-api-key`). Note for Chatbox:
configure the Hermes proxy as an **OpenAI-type** custom provider with API
Host `http://127.0.0.1:8645/v1` — Chatbox's Claude-provider type fetches an
Anthropic-shaped `/models` catalog from the bare host, which neither this
proxy nor OpenCode Go's OpenAI-shaped `/v1/models` serves. Desktop (Electron) clients
such as Chatbox fetch from their main process with an opaque `Origin: null` or a
`file://`/`app://` origin, which the proxy refuses by default; opt in for those with
`HERMES_PROXY_ALLOWED_ORIGINS=null,file://,app://,cross-site` in the provider's env
file (see below; `cross-site` trusts Electron's Origin-less `Sec-Fetch-Site: cross-site`
requests; web origins stay refused and every request still needs the proxy token).
OpenCode Go rejects requests without an
`x-opencode-session` header; the proxy adds an ephemeral `oneshot-…` value
when the client does not send one, and passes through a client-supplied value
(use it to pin one conversation to the same backend for prompt-cache reuse).

### Per-provider env file

`hermes proxy start --provider <name>` applies `<HERMES_HOME>/proxy-<name>.env`
(usually `~/.hermes/proxy-opencode-go.env`, `proxy-xai.env`, …) to the proxy
process before credentials are resolved — no shell wrapper or systemd
`EnvironmentFile` needed, and the same path relative to `HERMES_HOME` works on
Linux, macOS and Windows. The file uses the normal `.env` syntax (`KEY=VALUE`,
optional `export`, quotes, comments; UTF-8/BOM/CRLF tolerant). Variables already
present in the process environment take precedence over the file. Put only
provider-scoped settings there, e.g. `HERMES_PROXY_ALLOWED_ORIGINS` or
`OPENCODE_GO_API_KEY`; when a key is absent the OpenCode Go adapter falls back to
the normal Hermes resolution (`~/.hermes/.env`, model key pointer, or the
credential pool / Providers & Keys). OAuth adapters (`nous`, `xai`) keep their
tokens in `auth.json` and need no env file at all.

Example `~/.hermes/proxy-opencode-go.env` (Windows:
`%USERPROFILE%\.hermes\proxy-opencode-go.env`) for an Electron desktop client
such as Chatbox:

```bash
# Allow Chatbox/Electron desktop origins (browser pages stay refused; the
# caller token is still required on every request).
HERMES_PROXY_ALLOWED_ORIGINS=null,file://,app://,cross-site
# Optional: pin a proxy-only key; omit it to use the opencode-go key from
# Hermes settings (Providers & Keys / credential pool).
# OPENCODE_GO_API_KEY=...
```

## Check status

```bash
hermes proxy status
```

```
Hermes proxy upstream adapters

  [nous    ] Nous Portal — ready (bearer expires 2026-05-15T06:43:21Z)
```

If you see `not logged in`, run `hermes portal`. If you see
`credentials need attention`, your refresh token was revoked (rare —
happens if you signed out from the Portal web UI) — just re-run
`hermes portal`.

## Allowed paths

The proxy only forwards paths the upstream actually serves. For Nous
Portal:

| Path | Purpose |
|------|---------|
| `/v1/chat/completions` | Chat completions (streaming + non-streaming) |
| `/v1/completions` | Legacy text completions |
| `/v1/embeddings` | Embeddings |
| `/v1/models` | Model list |

Other paths (`/v1/images/generations`, `/v1/audio/speech`, etc.) return
404 with a clear error pointing at the allowed paths. This keeps stray
clients from leaking weird requests to the upstream.

## Configuring OpenViking to use Portal

[OpenViking](https://github.com/volcengine/OpenViking) is a context
database that needs an LLM provider for its VLM (vision/language model
used to extract memories) and embedding model. With the proxy, you can
point its `vlm.api_base` at your local proxy:

Edit `~/.openviking/ov.conf`:

```json
{
  "vlm": {
    "provider": "openai",
    "model": "Hermes-4-70B",
    "api_base": "http://127.0.0.1:8645/v1",
    "api_key": "<token printed by hermes proxy start>"
  }
}
```

Set `api_key` to the token `hermes proxy start` prints (also in
`~/.hermes/proxy_token`). It stays the same across restarts until that file is
deleted or you pin another value with `HERMES_PROXY_TOKEN`.

Then start your proxy in a terminal alongside `openviking-server`:

```bash
# Terminal 1
hermes proxy start

# Terminal 2
openviking-server
```

OpenViking's VLM calls now flow through your Portal subscription. The
embedding model side still needs its own provider — Portal does serve
`/v1/embeddings` but the model selection depends on what your tier
supports; check `portal.nousresearch.com/models`.

## Configuring Karakeep (or any bookmark/summarizer app)

[Karakeep](https://karakeep.app/) takes an OpenAI-compatible API for
bookmark summarization. In its config:

```bash
# Karakeep .env
OPENAI_API_BASE_URL=http://127.0.0.1:8645/v1
OPENAI_API_KEY=<token from hermes proxy start>
INFERENCE_TEXT_MODEL=Hermes-4-70B
```

Same pattern works for Open WebUI, LobeChat, NextChat, or any other
OpenAI-compatible client.

## Exposing on LAN

By default the proxy binds `127.0.0.1` (localhost only). It refuses requests
whose `Host` header is not its own address (`localhost`, `127.0.0.1`, `[::1]`
or the bound IP) and any browser request from another site (an `Origin` other
than its own, or a `Sec-Fetch-Site` of `cross-site`/`same-site`), so a web page
open in your browser cannot use it. Clients such as SDKs and `curl` send
neither header and are unaffected. To let other machines on your
network use it:

```bash
hermes proxy start --host 0.0.0.0 --port 8645
```

⚠ **Be aware:** anyone on your network who has the proxy token can now use
your Portal subscription, and the token travels in plain HTTP. A wildcard bind skips the `Host` check (any name may reach it),
so it refuses every request a web page makes (any `Origin`, or a
`Sec-Fetch-Site` other than `none`): browsers cannot use a wildcard-bound proxy.
Use a firewall, VPN, or reverse proxy with proper auth if you expose
this beyond your trusted network.

## Rate limits

Your Portal tier's RPM/TPM limits apply across the whole proxy. The
proxy doesn't fan out or pool — it's a single bearer with your full
subscription quota. Monitor usage at
[portal.nousresearch.com](https://portal.nousresearch.com).

## Architecture

The proxy is intentionally minimal. Per request:

1. Receive `POST /v1/chat/completions` from your app
2. Look up the adapter's current credential (refresh if expiring)
3. Forward the request body verbatim, with `Authorization: Bearer <minted-key>`
4. Stream the response back unchanged (SSE preserved)

No transformation. No logging of request bodies. No agent loop. The
proxy is a credential-attaching pass-through.

## Future: more OAuth providers

The adapter system is pluggable. Adding a new provider (e.g.
HuggingFace, Anthropic via OAuth)
requires implementing `UpstreamAdapter` in
`hermes_cli/proxy/adapters/<provider>.py` and registering it in
`adapters/__init__.py`. Providers that aren't OpenAI-compatible at the
protocol level (Anthropic Messages API, for example) would need a
transformation layer, which is out of scope for the current shape.
