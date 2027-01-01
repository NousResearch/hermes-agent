---
sidebar_position: 16
title: "Hermes Agent with Gemini"
description: "Run Gemini models from Google in Hermes Agent using your Google AI Ultra plan or a Gemini API key — setup, models, thinking levels, monthly allowance, remote SSH sign-in, and data terms"
---

# Hermes Agent with Gemini

Hermes Agent lets you run **Gemini models from Google** in two ways:

1. **Google AI Ultra plan** — sign in with your personal Google Account to run eligible Gemini models against your plan quota. No Google Cloud project or API key is required.
2. **Gemini API key** — connect an API key from Google AI Studio (or a Vertex AI express-mode key) for pay-as-you-go billing, Paid Services data governance, and the full Gemini and Gemma model catalog.

For enterprise Google Cloud billing using service accounts or Application Default Credentials (ADC), see the [Google Vertex AI guide](./google-vertex.md).

:::info[Provided by the official `google` plugin]
Gemini support (the `gemini` and `google-ai-ultra` providers, including the `google`, `google-gemini` and `google-ai-studio` aliases) ships as the official `google` plugin and is updated with plugin releases. New installs get it by default, and existing Gemini users are migrated automatically. If `hermes model` doesn't offer Google, install it with:

```bash
hermes plugins install google
```
:::

## Choose an Authentication Path

| Feature | Google AI Ultra plan | Gemini API key |
|---|---|---|
| **Sign-in / credential** | `Sign in with Google (AI Ultra)` in your system browser | `GOOGLE_API_KEY` or `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) |
| **Billing** | Covered by an eligible [Google AI Ultra](https://ai.dev/ultra) subscription (no Google Cloud project needed) | Pay-as-you-go via a billing-enabled Google Cloud project |
| **Data governance** | [Gemini API Unpaid Services Terms](https://ai.google.dev/gemini-api/terms#unpaid-services) — prompts, code context, tool calls, and outputs are logged for model improvement and human review; **not** Zero Data Retention | [Gemini API Paid Services Terms](https://ai.google.dev/gemini-api/terms) when on a billing-enabled project |
| **Models** | Supported release models (`Gemini 4 Hydrogen`, `Gemini 4 Neon`, `Gemini 4 Carbon`, `Gemini 3.5 Flash-Lite`, `Gemini Flash-Lite (Latest)`) | Full Gemini and Gemma catalog, including long decode |
| **Allowance** | Included monthly allowance pooled across all supported Gemini models in third-party apps (separate from AI Studio and Antigravity), with cached input tokens discounted | Project-level API rate limits |
| **Session lifetime** | Re-sign in every 7 days | Until rotated or revoked |

---

## Option 1: Google AI Ultra plan

Use your personal Google Account to run Gemini models in Hermes Agent against your **Google AI Ultra plan**. All sign-in exchanges and model requests run directly between your machine and Google.

:::info[Data Terms]
Requests made with your Google AI Ultra plan follow Google's [Gemini API Unpaid Services Terms](https://ai.google.dev/gemini-api/terms#unpaid-services), under which prompts, context, and outputs may be logged for model improvement and human review (no Zero Data Retention). For Paid Services data governance or confidential codebases, use a [Gemini API key](#option-2-gemini-api-key) on a billing-enabled Google Cloud project or [Google Vertex AI](./google-vertex.md).
:::

### Prerequisites

- An active **Google AI Ultra** subscription on a personal Google Account ([view Google AI plans](https://ai.dev/ultra)). Non-Ultra subscriptions (such as Google AI Pro) are not eligible for plan sign-in.
- Hermes Agent installed (CLI, TUI, or Hermes Desktop).

### Sign In Locally (CLI and Desktop)

**CLI / TUI:**

```bash
hermes model
# 1. Choose "Google (Google AI Ultra plan or Gemini API key)"
# 2. Select "Sign in with Google (AI Ultra)"
# 3. Complete sign-in in your system browser and approve consent
# 4. Hermes connects your Google AI Ultra plan and preselects Gemini 4 Hydrogen
```

Then start chatting:

```bash
hermes chat
```

**Hermes Desktop:**

Open **Settings → Providers → Accounts** (or expand **Other providers** during onboarding) and select **Sign in with Google (AI Ultra)**. Your system browser opens Google's consent screen; after you approve access, Hermes displays your connected email under **Google AI Ultra plan** and shows **Using your Google AI Ultra plan** while active.

:::info[Security and 7-Day Session Lifetime]
- **Credential storage:** Hermes stores credentials in your operating system's credential vault whenever available (macOS Keychain, Windows Credential Manager, or Linux Secret Service). On headless Linux hosts, WSL, or containers without a keyring, credentials are stored in a `0600` file outside your project workspaces. Credentials are stripped from agent shell subprocesses and scrubbed from logs.
- **7-day renewal:** Google AI Ultra plan sign-in grants expire **7 days** after sign-in with no silent renewal. When a 7-day grant expires, Hermes clears the expired grant and prompts you to sign in again.
:::

### Sign In on Remote VMs, Containers, and SSH Hosts

When Hermes runs on a remote Linux VM, cloud devbox, WSL environment, or container without a local browser, always initiate sign-in **from the remote machine itself**.

:::warning[Do not copy credentials from your laptop]
Never sign in on your laptop and `scp` or copy credential files to a remote VM. Sign-in credentials are cryptographically bound to the device where you enroll, so credentials copied from another machine are rejected by Google. Always start sign-in on the remote host.
:::

Choose either method below:

#### Method A: SSH Port Forwarding (Recommended)

1. On the remote host, start Google sign-in (`hermes model` → **Google (Google AI Ultra plan or Gemini API key)** → **Sign in with Google (AI Ultra)**). Hermes binds a local loopback port (`127.0.0.1:<port>`) and prints the authorization URL and port number.
2. In a separate terminal on your laptop, forward that exact port to the remote host:

   ```bash
   ssh -N -L <port>:127.0.0.1:<port> user@remote-vm
   ```

3. Open the printed authorization URL in your laptop's browser and approve consent. The `127.0.0.1:<port>` redirect tunnels over SSH to the remote VM, where Hermes completes the exchange locally.

#### Method B: Manual Callback URL Paste

If you cannot open an SSH tunnel (for example, in a web terminal or restricted network):

1. Start Google sign-in on the remote host as above and copy the printed authorization URL.
2. Open the URL in your local browser and approve consent.
3. Your browser redirects to `http://127.0.0.1:<port>/...` and displays a connection-refused error page — this is expected because the listener is on the remote host.
4. Copy the **full URL from your browser's address bar** (including the `?code=...&state=...` query parameters) and paste it into the remote terminal prompt. Hermes verifies `state` and completes sign-in on the remote host.

### Release Models and Thinking Levels (Google AI Ultra plan)

The **Google AI Ultra plan** path exposes four Gemini release model families (five model IDs). Each model family has its own supported `thinking_level` options and recommended default:

| Model | Model ID | Supported `thinking_level` values | Default | Context Window & Allowance |
|---|---|---|---|---|
| **Gemini 4 Hydrogen** *(default)* | `gemini-4-hydrogen` | `low`, `medium`, `high`, `xhigh` | `high` | 1,048,576 total (65,536 max out) · Shared monthly allowance |
| **Gemini 4 Neon** | `gemini-4-neon` | `low`, `medium`, `high`, `xhigh` | `high` | 1,048,576 total (65,536 max out) · Shared monthly allowance |
| **Gemini 4 Carbon** | `gemini-4-carbon` | `low`, `medium`, `high` | `medium` | 1,048,576 total (65,536 max out) · Shared monthly allowance |
| **Gemini 3.5 Flash-Lite** | `gemini-3.5-flash-lite` | `minimal`, `low`, `medium`, `high` | `low` | 1,048,576 in / 65,536 out · Shared monthly allowance |
| **Gemini Flash-Lite (Latest)** | `gemini-flash-lite-latest` | `minimal`, `low`, `medium`, `high` | `low` | 1,048,576 in / 65,536 out · Shared monthly allowance |

Key details for these models:

- **Default session model:** New sessions default to `Gemini 4 Hydrogen` (`gemini-4-hydrogen`) at `high`.
- **Thinking-level scales:** `Gemini 4 Hydrogen` and `Gemini 4 Neon` use a four-level scale (`high` is balanced, `xhigh` is maximum reasoning; `minimal` is not supported). `Gemini 4 Carbon` uses a three-level scale (`medium` is balanced, `high` is maximum reasoning; `minimal` and `xhigh` are not supported). `Gemini 3.5 Flash-Lite` and `Gemini Flash-Lite (Latest)` support `minimal` (thinking off), `low` (default), `medium`, and `high` (`xhigh` is not supported).
- **Background tasks:** Hermes routes lightweight background tasks (such as session titles and summaries) to Flash-Lite (`gemini-3.5-flash-lite` / `gemini-flash-lite-latest`), which uses less of your shared monthly allowance than larger Gemini 4 reasoning models.
- **Capabilities:** Supports stateless streaming tool loops, signed reasoning step replay, inline multimodal inputs (images, PDFs, audio, and video), server-side `code_execution` and `url_context`, and automatic implicit prefix caching starting at 4,096 tokens. Features not supported on per-user quota (Google Search grounding, server-side Deep Research, File Search, image generation, and TTS) require a `Gemini API key`.

### Monthly Allowance, Reset, and Fallbacks

- **Pooled monthly allowance:** Your Google AI Ultra plan includes a separate monthly bonus allowance to try Gemini 4 models in Hermes Agent and other participating third-party apps. All supported Gemini release models draw from this single shared monthly pool, which is separate from the limits you receive in Google AI Studio or Antigravity.
- **What counts toward your allowance:** Usage counts input tokens, cached input tokens (at a discounted rate), output tokens, and thought tokens. Larger reasoning models consume the allowance faster than smaller models. Remaining allowance cannot be queried ahead of time (there is no quota fuel gauge); limits surface when the shared monthly pool returns HTTP `429`.
- **Rolling monthly reset:** Your monthly allowance refreshes automatically on a rolling monthly window per account rather than at midnight Pacific Time.
- **When your monthly allowance is reached (`429`):**
  - Hermes pauses all supported Gemini models on your Google Account cleanly without auto-retrying or silently switching providers.
  - Hermes shows a reset countdown when Google provides reset timing and offers **`Use a Gemini API key`** ([Google AI Studio](https://aistudio.google.com/apikey); Google AI Ultra subscribers can also [claim monthly Gemini API credits in Google AI Studio](https://aistudio.google.com/learn/use-google-ai-plan-credits-in-ai-studio)) so you can continue without interruption.
  - Because all supported Gemini models share one monthly pool, switching to another Gemini model will also return `429`. Monthly-allowance notices do not show an upgrade link; wait for reset or switch to a `Gemini API key`. See Google's [end-user guide](https://ai.dev/connect) for full plan-allowance details.
- **Per-minute burst limits:** Short per-minute (RPM) burst limits apply per model family and are separate from your monthly allowance; Hermes backs off and retries them automatically without showing a monthly-allowance pause.
- **Plan eligibility (`403` / `402`):** If your Google Account does not hold an active Google AI Ultra subscription (or your subscription lapses or downgrades during a 7-day grant), Hermes prompts you with **`Upgrade to Google AI Ultra`** ([https://ai.dev/ultra](https://ai.dev/ultra)) or **`Gemini API key`**.

### Managing Your Account: Sign Out vs. Disconnect

Hermes separates local sign-out from revoking Google Account access:

| Action | CLI command | What it does |
|---|---|---|
| **`Sign out on this device`** | `hermes auth logout google-ai-ultra` | Deletes the local tokens and device-bound signing key on this machine only. Other devices where you signed in stay connected. |
| **`Disconnect Google Account`** | `hermes auth disconnect google-ai-ultra` | Revokes the grant with Google and deletes local credentials on this machine. |

You can also inspect or revoke connected apps at any time in [Google Account Connections](https://myaccount.google.com/connections). Revocations made there take effect on the next token refresh.

:::note[Local data stays intact]
Signing out or disconnecting your Google Account only removes authentication credentials. It does not delete your local Hermes sessions, memory, skills, or configuration files — those are managed separately.
:::

### Forks and Redistributions

Google sign-in in official Hermes builds uses a client registered by Nous Research. Open-source forks and redistributions of Hermes Agent need their own Google Cloud client registration and must not reuse Nous Research's Client ID. A fork's own client will not receive Google AI Ultra plan access unless Google approves it; until then, users of that build can still use a [Gemini API key](#option-2-gemini-api-key).

---

## Option 2: Gemini API key

Use a **Gemini API key** from Google AI Studio (or a Vertex AI express-mode key) when you need **Paid Services data governance**, pay-as-you-go Google Cloud billing, long decode (output past 64K tokens), or models outside the four Google AI Ultra plan release families.

### Prerequisites

- **Gemini API key** — create one at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
- **Billing-enabled Google Cloud project** — strongly recommended for agent use. Gemini API free-tier quotas are too small for long-running agent sessions because Hermes makes multiple model calls per user turn.
- **Hermes installed** with the official `google` plugin (included by default) — no extra Python package is required for the native Gemini provider.

:::tip[Environment variable names]
Set `GOOGLE_API_KEY` or `GEMINI_API_KEY` in `~/.hermes/.env`. Hermes checks both names for the `gemini` provider.
:::

### Quick Start (Gemini API key)

```bash
# Add your Gemini API key
echo "GOOGLE_API_KEY=..." >> ~/.hermes/.env

# Select Gemini as your provider
hermes model
# → Choose "Google (Google AI Ultra plan or Gemini API key)" → "Gemini API key"
# → Hermes checks your key tier and shows Gemini models
# → Select a model

# Start chatting
hermes chat
```

If you prefer editing `~/.hermes/config.yaml` directly, use the native Gemini API base URL:

```yaml
model:
  default: gemini-3.8-flash
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta
```

And in `~/.hermes/.env`:

```bash
GOOGLE_API_KEY=...
```

### Native Gemini API

The recommended endpoint is:

```text
https://generativelanguage.googleapis.com/v1beta
```

Hermes detects this endpoint and uses its native Gemini adapter, translating its internal message and tool loop directly to Gemini's native schema (the [Interactions API](#interactions-api) for Gemini 3 and later, `generateContent` for older models):

- `messages[]` → Gemini `contents[]`
- system prompts → Gemini `systemInstruction`
- tool schemas → Gemini `functionDeclarations`
- tool results → Gemini `functionResponse` parts
- streaming responses → stream chunks for the Hermes loop

Tool parameter type arrays such as `"type": ["number", "null"]` are translated into Gemini's scalar type plus `nullable` form. Multi-type unions keep every alternative through `anyOf`, including nested properties and array items. This happens automatically with no MCP server or provider configuration change required.

:::note[Thought signatures on tool loops]
For Gemini 3 and Gemini 4 tool use, Hermes preserves the thought signatures attached to reasoning and function-call steps and replays them on the next turn so multi-step agent workflows stay valid.
:::

### Prefer the Native Endpoint

Google also exposes an OpenAI-compatible endpoint:

```text
https://generativelanguage.googleapis.com/v1beta/openai/
```

For Hermes agent sessions, prefer the native Gemini endpoint above. The OpenAI-compatible endpoint is still useful when you specifically need OpenAI API compatibility.

If you previously set `GEMINI_BASE_URL` to the `/openai` URL, remove it or change it:

```bash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta
```

Host-root base URLs on the Google host are normalized automatically: if the URL doesn't end with an API version segment (`v1beta`, `v1alpha`, `v1`, ...), Hermes appends `/v1beta` for you, so `GEMINI_BASE_URL=https://generativelanguage.googleapis.com` works the same as spelling out the `/v1beta` suffix. The same normalization applies to the Gemini TTS base URL (`tts.gemini.base_url`). Chat requests only take the native Gemini path when the base URL points at `generativelanguage.googleapis.com` or the Vertex AI express host below; a proxy on another host is treated as an OpenAI-compatible endpoint, so configure it with its `/openai`-style URL.

### Interactions API

On Google AI Studio, Hermes sends Gemini 3 and later models (and the `gemini-*-latest` aliases) through Google's [Interactions API](https://aistudio.google.com/docs/interactions-overview), the API Google recommends for them. Older Gemini and Gemma models use `generateContent`.

You can choose the API yourself, for every model or per model:

```yaml
providers:
  gemini:
    gemini_api: generate_content    # every Gemini model
    models:
      gemini-3.8-flash:
        gemini_api: interactions    # except this one
```

Each setting takes `interactions`, `generate_content` or `auto` (the default, described above). A per-model setting wins over the provider-wide one. A change applies to the next request; no restart is needed.

Hermes calls Interactions statelessly (`store: false`): it sends the conversation history on every request without server-side interaction state (`previous_interaction_id`), and prompt caching works the same way as `generateContent`. Data retention and logging are governed by your tier under the [Gemini API Terms of Service](https://ai.google.dev/gemini-api/terms) (Paid Services Terms for billing-enabled API keys; Unpaid Services Terms for free-tier keys and Google AI Ultra plan sign-in). The exception to `store: false` on API keys is long decode (Gemini 4 at `xhigh` effort and above): Google continues those multi-request answers only from a stored interaction, so those requests set `store: true`, and Google retains them for its standard period (55 days on the paid tier, 1 day on the free tier). Interactions is only available on the AI Studio host (`generativelanguage.googleapis.com`). A Vertex AI express or proxy base URL always uses `generateContent`.

### Vertex AI Express Mode Keys

Google issues `AQ.…`-prefixed keys for **both** Google AI Studio and Vertex AI express mode (the legacy `AIza…` Studio format is being phased out), so a key's prefix no longer identifies its surface. Hermes never reroutes by key shape: the configured base URL decides the surface. Set `GEMINI_API_KEY` and leave `GEMINI_BASE_URL` unset for the default AI Studio host; set `GEMINI_BASE_URL` to `https://aiplatform.googleapis.com` (with or without `/v1beta1`) for a Vertex AI express-mode key, and Hermes completes it to the `publishers/google` form. Each surface only accepts its own keys — a `403 PERMISSION_DENIED` usually means the key/host pairing is crossed, and Hermes appends guidance naming the other surface. A base URL on any other host (a proxy) is never rewritten. Express keys are separate from the service-account / ADC-based [Vertex AI provider](./google-vertex.md), which needs no API key.

Models served only in the `global` location (Gemini 4 Argon) are not reachable on the bare express host, which routes to `us-central1`. For those, set the base URL to the project-scoped form, `https://aiplatform.googleapis.com/v1beta1/projects/<project>/locations/global`, and Hermes completes it to `…/publishers/google` the same way.

:::warning[Upgrade note for existing express-key users]
Earlier Hermes releases detected the `AQ.` prefix and rerouted such keys to `aiplatform.googleapis.com` automatically, so the documented setup was "set `GEMINI_API_KEY` to the express key and leave `GEMINI_BASE_URL` unset". That automatic reroute is gone: with `GEMINI_BASE_URL` unset, every request — chat, `hermes doctor`, TTS — now goes to the AI Studio host and a Vertex express key gets `403 PERMISSION_DENIED` there. Add `GEMINI_BASE_URL=https://aiplatform.googleapis.com` to `~/.hermes/.env` (or set `base_url` on the provider) once and restart.
:::

### Available Models (Gemini API key)

The `hermes model` picker shows Gemini models maintained in Hermes' provider registry. Common choices on a `Gemini API key` include:

| Model | ID | Notes |
|---|---|---|
| Gemini 4 Neon | `gemini-4-neon` | Gemini 4 model with 1M context window, 64K single-request output (long decode up to 1M), and an `xhigh` thinking level. Paid tier only |
| Gemini Helium | `gemini-helium` | 1M context window, `minimal` through `xhigh` thinking levels (default `high`), temporary alias `gemini-4-helium` |
| Gemini 4 Hydrogen | `gemini-4-hydrogen` | Fast Gemini 4 model for everyday coding and agentic work; same window and long decode as Argon, plus an `xhigh` thinking level. Free and paid tiers |
| Gemini 4 Carbon | `gemini-4-carbon` | Strongest reasoning model; spends more thinking per turn than Argon, with the same window, long decode and price. Paid tier only |
| Gemini 4 Argon | `gemini-4-argon` | Flagship reasoning model; shared 1M input+output window, long decode up to 1M output tokens |
| Gemini 3.8 Flash | `gemini-3.8-flash` | Recommended default Flash model for long-horizon agentic and coding work |
| Gemini 3.7 Flash | `gemini-3.7-flash` | Balanced speed, capability, and multimodal understanding |
| Gemini 3.1 Pro Preview | `gemini-3.1-pro-preview` | Reasoning, math, and coding model |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` | Fastest and lowest-cost option for lightweight tasks |

:::warning[Gemini 2.5 Deprecation (December 1)]
Google is deprecating the Gemini 2.5 chat models on **December 1**. If your `config.yaml` or auxiliary task overrides still reference Gemini 2.5 models, migrate to their current replacements:

- `gemini-2.5-pro` → `gemini-3.8-flash` (or `gemini-4-hydrogen` / `gemini-4-carbon`)
- `gemini-2.5-flash` → `gemini-3.5-flash-lite` (or `gemini-3.8-flash`)
:::

Model availability changes over time. If a model disappears or is not enabled for your key, run `hermes model` again and pick one from the current list.

:::info[Model IDs]
Use Gemini's native model IDs such as `gemini-3.8-flash` or `gemini-4-hydrogen`, not OpenRouter-style IDs like `google/gemini-3.8-flash`, when using Google directly.
:::

### Gemini 4 Reasoning Effort and Long Decode (API Key)

On a `Gemini API key`, Gemini 4 Argon and Gemini 4 Carbon always think; Hermes maps your reasoning effort (`/reasoning`, `agent.reasoning_effort`) onto `thinkingLevel`:

| Hermes effort | `thinkingLevel` | Total output budget |
|---|---|---|
| `none`, `minimal`, `low` | `low` (thoughts hidden for `none`) | Per-request cap |
| `medium` (Google's default) | `medium` | Per-request cap |
| `high` | `high` | Per-request cap |
| `xhigh` | `high` | 262,144 tokens (long decode) |
| `max`, `ultra` | `high` | 1,048,576 tokens minus the input (long decode) |

Gemini 4 Hydrogen and Gemini 4 Neon have a fourth level, `xhigh`: on Hydrogen and Neon, Hermes sends `xhigh` for the `xhigh`, `max` and `ultra` efforts, with the same output budgets as above. Google's default level for Hydrogen and Neon is `high`.

Gemini Helium (`gemini-helium`, temporary alias `gemini-4-helium`) supports five levels: `minimal`, `low`, `medium`, `high` (Google's default), and `xhigh`. Unlike Argon, Carbon, Hydrogen, and Neon (which reject `minimal` and stay at `low`), Hermes maps `none` and `minimal` to `minimal` (with thoughts hidden for `none`) and sends `xhigh` for `xhigh`, `max`, and `ultra`.

Without long decode a single request stops at 65,536 output tokens when streaming (32,768 non-streaming), thinking included. With `xhigh` or `max`, Hermes raises `maxOutputTokens` and, when a request reaches the per-request cap with budget left (`finishReason: CONTINUATION`), resends the same request with Google's `continuationToken` until the model finishes. The hops are joined into one reply.

Usage across hops is reported the way Google bills it: every hop re-reads the prompt plus the output so far, so the summed input count is far larger than the real context. Hermes prices the summed counts but feeds context compaction and the context meter the first hop's prompt size, so a long-decode turn does not trigger an early compaction. Long decode runs only on the native API-key endpoints (AI Studio and Vertex AI express); Google's `/openai` compatibility endpoint, OpenRouter, and the [Vertex AI provider](./google-vertex.md) stop at the per-request cap.

### Latest Aliases

Google publishes moving aliases for Gemini model families. `gemini-pro-latest`, `gemini-flash-latest`, and `gemini-flash-lite-latest` let Google advance the underlying model automatically without changing your Hermes config. Note that API-key usage charges may be affected if newer models introduce different rates.

| Alias | Currently tracks | Notes |
|---|---|---|
| `gemini-pro-latest` | Latest Gemini Pro model | Best when you want Google's current Pro default |
| `gemini-flash-latest` | Latest Gemini Flash model | Best when you want Google's current Flash default |
| `gemini-flash-lite-latest` | Latest Gemini Flash-Lite model | Available on both Google AI Ultra plan and Gemini API key |

```yaml
model:
  default: gemini-pro-latest
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta
```

If you need strict reproducibility, prefer explicit model IDs such as `gemini-4-hydrogen` or `gemini-3.8-flash`.

### Gemma via the Gemini API

Google also exposes Gemma models through the Gemini API (`Gemini API key` only — not available on the Google AI Ultra plan path). Hermes recognizes these as Google models, but hides very low-throughput Gemma entries from the default model picker so new users do not accidentally select an evaluation-tier model for a long-running agent session.

Useful evaluation IDs include:

| Model | ID | Notes |
|---|---|---|
| Gemma 4 31B IT | `gemma-4-31b-it` | Larger Gemma model; useful for compatibility and quality evaluation |
| Gemma 4 26B A4B IT | `gemma-4-26b-a4b-it` | Smaller active-parameter variant when available |

These models are best treated as evaluation options on Gemini API keys. Google's Gemma API pricing is free-tier-only and the usage caps are low compared with production Gemini models, so sustained Hermes agent use should normally move to a paid Gemini model, a self-hosted deployment, or another provider with appropriate quota.

Gemma 4 thinks by default and accepts only two thinking levels. Hermes maps `/reasoning none`, `minimal`, `low` and `medium` to `minimal`, which spends no thought tokens, and `high` and above to `high`.

To use a Gemma model that is hidden from the picker, set it directly:

```yaml
model:
  default: gemma-4-31b-it
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta
```

---

## Switching Models Mid-Session

Use the `/model` command during a conversation to switch among models on your configured provider:

```text
/model gemini-4-hydrogen
/model gemini-4-neon
/model gemini-4-carbon
/model gemini-3.5-flash-lite
/model gemini-flash-lite-latest
/model gemini-3.8-flash
```

If you have not configured Google yet, exit the session and run `hermes model` first. `/model` switches among already-configured providers and models; it does not start a new sign-in or collect new API keys.

## Diagnostics

```bash
hermes doctor
```

The doctor checks whether your Google sign-in credentials or `GOOGLE_API_KEY` / `GEMINI_API_KEY` can be resolved and whether the configured provider is ready.

## Gateway (Messaging Platforms)

Gemini works with all Hermes gateway platforms (Telegram, Discord, Slack, WhatsApp, LINE, Feishu, etc.). Configure either your **Google AI Ultra plan** or a **Gemini API key** first, then start the gateway normally:

```bash
hermes gateway setup
hermes gateway start
```

The gateway reads `config.yaml` and uses the same Gemini provider configuration.

## Troubleshooting

### Monthly allowance reached on Google AI Ultra plan (`429`)

You reached your monthly Google AI Ultra allowance in third-party apps. All supported Gemini models share this pooled monthly allowance, so switching to another Gemini model on your Google AI Ultra plan will also return `429`:

- Wait for your rolling monthly allowance to reset, or
- Switch to a **`Gemini API key`** ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) to continue without interruption (Google AI Ultra subscribers can also [claim monthly Gemini API credits in Google AI Studio](https://aistudio.google.com/learn/use-google-ai-plan-credits-in-ai-studio)).

### Plan not eligible (`403` / `402`)

Google AI Ultra plan sign-in requires an active **Google AI Ultra** subscription on the signed-in personal Google Account. If your subscription is on a different tier, has lapsed, or was downgraded during a 7-day grant, either upgrade via [https://ai.dev/ultra](https://ai.dev/ultra) or configure a **`Gemini API key`** instead.

### Session expired after 7 days

Google AI Ultra plan grants expire 7 days after sign-in with no silent renewal. Re-run `hermes model` → **Google (Google AI Ultra plan or Gemini API key)** → **Sign in with Google (AI Ultra)** (or re-sign in from Hermes Desktop Settings) to renew access for another 7 days.

### Sign-in fails after copying credentials to a remote VM

Credentials are bound to the machine where sign-in completed. Remove the copied credential files on the remote VM and run sign-in directly on the remote host using [SSH port forwarding or manual callback URL paste](#sign-in-on-remote-vms-containers-and-ssh-hosts).

### Region not supported (`400`)

Gemini API access is not available in all regions. Check [Google's available regions](https://ai.google.dev/gemini-api/docs/available-regions) to confirm whether your location is supported.

### "Gemini native client requires an API key"

When using the `Gemini API key` path, Hermes could not find a usable API key. Add one of these to `~/.hermes/.env`:

```bash
GOOGLE_API_KEY=...
# or
GEMINI_API_KEY=...
```

Then run `hermes model` again.

### "This Google API key is on the free tier"

Hermes probes Gemini API keys during setup. Free-tier quotas can be exhausted after a handful of agent turns because tool use, retries, compression, and auxiliary tasks require multiple model calls.

Enable billing on the Google Cloud project attached to your key, regenerate the key if needed, then run `hermes model` again — or sign in with your **Google AI Ultra plan** if you have an eligible subscription.

### "404 model not found"

The selected model is not available for your account, region, or key. Run `hermes model` again and pick a supported model from the current list.

### Gemma model is not shown in `hermes model`

Hermes hides low-throughput Gemma models from the picker by default. If you intentionally want to evaluate one with a `Gemini API key`, set the model ID directly in `~/.hermes/config.yaml`.

### "429 quota exceeded" on Gemma

Gemma models exposed through the Gemini API are useful for evaluation, but their Gemini API free-tier caps are low. Use them for compatibility testing, then switch to a paid Gemini model, your Google AI Ultra plan, or another provider for sustained agent sessions.

### OpenAI-compatible endpoint is configured

Check `~/.hermes/.env` for:

```bash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

Change it to the native endpoint or remove the override:

```bash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta
```

### Tool calling fails with schema errors

Upgrade Hermes and rerun `hermes model`. The native Gemini adapter sanitizes tool schemas for Gemini's stricter function-declaration format; older builds or custom endpoints may not.

## Related

- [AI Providers](../integrations/providers.md)
- [Google Vertex AI](./google-vertex.md) — Gemini via Google Cloud service accounts or ADC
- [Configuration](../user-guide/configuration.mdx)
- [Fallback Providers](../user-guide/features/fallback-providers.md)
- [AWS Bedrock](./aws-bedrock.md) — native cloud-provider integration using AWS credentials
