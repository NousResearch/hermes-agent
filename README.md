# Hermes

**A pure-Rust AI agent runtime, HTTP/WS/ACP gateway, multi-platform chat bridge, `mad-core-ux` Ratatui TUI, and React 19 Web Dashboard in one 17-crate acyclic workspace.**

![Rust 1.100+ / Edition 2024](https://img.shields.io/badge/Rust-1.100%2B%20%2F%20Edition%202024-CE422B?style=flat-square&logo=rust&logoColor=white)
![forbid unsafe_code: enforced](https://img.shields.io/badge/%23%21%5Bforbid%28unsafe__code%29%5D-enforced-6D28D9?style=flat-square)
![17-Crate Acyclic Workspace](https://img.shields.io/badge/17--Crate-Acyclic%20Workspace-7C3AED?style=flat-square)
![mad-core-ux Ratatui TUI](https://img.shields.io/badge/TUI-mad--core--ux%20%2F%20Ratatui-0D0A12?style=flat-square)
![React 19 mad-core-ux Web Dashboard](https://img.shields.io/badge/Web-React%2019%20%2F%20mad--core--ux-6D28D9?style=flat-square)
![License MIT](https://img.shields.io/badge/license-MIT-0EA5E9?style=flat-square)

`hermes` is a single Edition 2024 Rust binary that unifies an AI agent runtime, an Axum HTTP/WebSocket/ACP gateway with optional hardened static serving for the React 19 `mad-core-ux` Web Dashboard, 23 native tools across 15 toolsets, 7 terminal/cloud-sandbox backends, 6 chat platform integrations, a persistent cron scheduler, ecosystem tooling (OAuth PKCE/Device flow, Skills Hub, Plugins, Kanban, Git Worktrees, Evals, Self-Update Guard), and the `mad-core-ux` Ratatui TUI. Sessions, memory, Kanban cards, schedules, and configuration are durable and profile-scoped, while every tool and network invocation crosses explicit approval, confinement, and fail-closed SSRF boundaries.

## Architecture

The `hermes` CLI is the composition root for all **17 workspace crates** (`hermes` binary + 16 library crates). `hermes-tui` is decoupled from `hermes-agent` through the `TuiDriver` trait (bridged by `AgentTuiDriver` in the binary); `hermes-gateway` exposes HTTP/WebSocket/Webhook/ACP surfaces and serves the compiled React 19 `mad-core-ux` Web Dashboard (`web/dist`) with strict CSP/security headers; `hermes-platforms` layers WhatsApp Cloud API, Microsoft Graph/Teams, and the idempotent `DeliveryLedger` cleanly *above* `hermes-gateway` (preserving a 100% acyclic DAG); and `hermes-core` anchors every crate.

```mermaid
flowchart TB
    WEB["web/ React 19 mad-core-ux Dashboard (Vite 8 + Tailwind v4 + Biome + Vitest)"]
    CLI["hermes unified CLI (clap 4.6 + AgentTuiDriver + 23 tools + 7 sandboxes)"]
    TUI["hermes-tui (ratatui 0.30 + mad-core-ux 4 themes + NO_COLOR)"]
    PLATFORMS["hermes-platforms (WhatsApp Cloud API + MS Graph/Teams + DeliveryLedger + Media Sniffer)"]
    GATEWAY["hermes-gateway (axum 0.8 OpenAI /v1/* + WS /ws & /api/ws + Webhooks + SPA + ACP)"]
    CRON["hermes-cron (bounded scheduler + natural-language expressions)"]
    AGENT["hermes-agent (byte-stable system prompt + strict alternation + compression + subagents)"]
    BROWSER["hermes-browser (SSRF-guarded CDP client + BrowserTool + ComputerUseTool)"]
    MEDIA["hermes-media (TTS/STT + VAD/WakeWord Voice + Image/Video Gen tools)"]
    SANDBOX["hermes-sandbox (CodeExecutionKernel/Tool + Modal/Daytona/Vercel cloud sandboxes)"]
    ECOSYSTEM["hermes-ecosystem (Skills Hub + OAuth PKCE/Device + Plugins + Kanban + Worktrees + Evals + Updater)"]
    TOOLS["hermes-tools (15 core native tools + SHA-256 rug-pull-pinned MCP HTTP/stdio client)"]
    PROVIDERS["hermes-providers (OpenAI-compatible + Anthropic prompt caching + SSE + credential pool)"]
    SKILLS["hermes-skills (agentskills.io catalog + learning curator)"]
    TERMINAL["hermes-terminal (Local + hardened Docker/SSH/Kubernetes backends + background registry)"]
    STORAGE["hermes-storage (SQLite WAL + FTS5 + transactional compaction + atomic VACUUM INTO)"]
    SECURITY["hermes-security (4-mode approvals + fail-closed PathPolicy + IPv4/IPv6 SSRF + HMAC pairing + Redactor)"]
    CORE["hermes-core (multi-profile HermesHome, YAML config, Zeroizing SecretScope, SOUL/AGENTS context, i18n)"]

    WEB -. "HTTP / WS JSON-RPC 2.0" .-> GATEWAY
    CLI --> TUI
    CLI --> PLATFORMS
    CLI --> GATEWAY
    CLI --> CRON
    CLI --> AGENT
    CLI --> BROWSER
    CLI --> MEDIA
    CLI --> SANDBOX
    CLI --> ECOSYSTEM
    PLATFORMS --> GATEWAY
    PLATFORMS --> SECURITY
    GATEWAY --> AGENT
    GATEWAY --> CRON
    GATEWAY --> STORAGE
    GATEWAY --> SECURITY
    TUI --> SECURITY
    TUI --> CORE
    CRON --> STORAGE
    CRON --> SECURITY
    AGENT --> TOOLS
    AGENT --> PROVIDERS
    AGENT --> SKILLS
    AGENT --> TERMINAL
    AGENT --> STORAGE
    AGENT --> SECURITY
    BROWSER --> TOOLS
    BROWSER --> SECURITY
    MEDIA --> TOOLS
    MEDIA --> SECURITY
    SANDBOX --> TOOLS
    SANDBOX --> TERMINAL
    SANDBOX --> SECURITY
    ECOSYSTEM --> TOOLS
    ECOSYSTEM --> SKILLS
    ECOSYSTEM --> STORAGE
    ECOSYSTEM --> SECURITY
    TOOLS --> CRON
    TOOLS --> SKILLS
    TOOLS --> TERMINAL
    TOOLS --> STORAGE
    TOOLS --> SECURITY
    PROVIDERS --> SECURITY
    SKILLS --> SECURITY
    TERMINAL --> SECURITY
    STORAGE --> CORE
    SECURITY --> CORE
```

## Feature Matrix

| Capability Area | Components | Highlights |
|---|---|---|
| **23 Native Tools (15 Toolsets)** | `read_file`, `write_file`, `patch_file`, `search_files`, `terminal`, `web_fetch`, `web_search`, `todo`, `memory`, `session_search`, `skills`, `skill_view`, `cronjob`, `clarify`, `delegate_task`, `browser`, `computer_use`, `speak`, `transcribe`, `image_generation`, `video_generation`, `code_execution`, `kanban` | Per-toolset enable/disable filtering; `PathPolicy` confinement; fail-closed SSRF; redacted outputs; whole-skill loading without premature previews. |
| **7 Terminal & Cloud Sandbox Backends** | `Local`, `Docker`, `SSH`, `Kubernetes`, `Modal`, `Daytona`, `Vercel Sandbox` | Clean env filtering (`LD_PRELOAD`/`PATH` hygiene); hard timeouts; bounded head-and-tail capture; DNS-pinned cloud APIs. |
| **6 Chat Platform Integrations** | `Telegram`, `Discord`, `Slack`, `WhatsApp Cloud API`, `Microsoft Graph / Teams`, `Signed Webhooks` | Constant-time HMAC/token verification; `GET /webhooks/whatsapp` challenge; `POST /webhooks/msgraph?validationToken=...`; per-platform `PairingGate`; bounded `DeliveryLedger`. |
| **Network & Editor Protocols** | OpenAI `/v1/chat/completions` (SSE), WebSocket JSON-RPC 2.0 (`/ws`, `/api/ws`), stdio ACP, HTTP/stdio MCP | Constant-time bearer auth; race-free pre-booked cancellation; SHA-256 MCP descriptor rug-pull pinning. |
| **Ecosystem & Developer Ops** | OAuth 2.0 PKCE/Device (`hermes auth`), Remote Skills Hub (`hermes skills hub`), Local Plugins (`hermes plugins`), Kanban (`hermes kanban`), Git Worktrees (`hermes worktree`), Evals (`hermes eval`), Self-Update Guard (`hermes update`) | Static 14+-rule skill security scanner; capability-guarded plugin lockfile; strict SemVer downgrade blocking; argv-only Git worktrees; bounded-concurrency JSONL evals. |
| **Browser, Media & Voice** | CDP WebSocket client, Vault Preview Redactor, OpenAI/ElevenLabs/Command TTS, Whisper/Command STT, VAD & Wake-Word Controller, OpenAI/FAL Image & Video Gen | Session-scoped browser tabs; `about:blank` + public-HTTP(S) URL policy; sentence-aware TTS streaming chunks; bounded audio/media downloads. |
| **Dual `mad-core-ux` UIs** | Ratatui 0.30 TUI (`hermes`) + React 19 Web Dashboard (`web/`, `hermes web serve`) | Shared Obsidian-Violet Dark / Light / HC-Dark / HC-Light semantic palettes; `NO_COLOR` TUI mode; strict CSP + `X-Frame-Options: DENY` + `nosniff` + `no-referrer` on Web assets. |

## Workspace Crate Map

The **17-Crate Acyclic Workspace** consists of the `hermes` binary, 16 library crates, and the companion `web/` React 19 dashboard. Every Rust crate compiles under `#![forbid(unsafe_code)]`, `missing_docs`, `unwrap_used`/`expect_used` guards, and `clippy::pedantic` with `-D warnings`.

| Module | Purpose | Key guarantees |
|---|---|---|
| **`hermes`** | Unified `clap 4.6` binary wiring all 16 library crates, 23 native tools, 7 terminal/sandbox backends, TUI, gateway, ACP, and ecosystem CLIs. | Composition root; `AgentTuiDriver` bridges `AIAgent` and `TuiDriver`; secret-redacted output and error reporting. |
| **`hermes-core`** | Multi-profile `HermesHome`, YAML config, canonical domain types, `SOUL.md`/`AGENTS.md` context, and i18n. | Profile-scoped paths; `Zeroizing` `SecretScope`; deterministic context assembly; zero unsafe code. |
| **`hermes-security`** | 4-mode approval engine, fail-closed `PathPolicy`, IPv4/IPv6 SSRF validation, HMAC-SHA256 pairing, and secret redactor. | Deny-by-default boundaries; constant-time comparisons; secrets zeroized and redacted before persistence. |
| **`hermes-storage`** | SQLite-backed sessions, transcripts, memory, FTS5 search, and cron state. | SQLite WAL journaling; FTS5 search; transactional compaction with audit log; atomic `VACUUM INTO` backups (`0600`). |
| **`hermes-providers`** | OpenAI-compatible and Anthropic model clients, model catalog, credential pool, and router. | SSE streaming; Anthropic `cache_control: ephemeral`; credential rotation with cooldown; fragmented tool-call assembly. |
| **`hermes-skills`** | `agentskills.io` YAML frontmatter parser/renderer, multi-root catalog discovery, and learning curator. | Symlink-refusing installs; SHA-256 content addressing; `/<skill>` user-message injection preserving prompt cache. |
| **`hermes-terminal`** | Local execution plus hardened Docker, SSH, and Kubernetes backend adapters and background process registry. | Bounded output; timeout process termination; clean env filtering; broadcast completion events. |
| **`hermes-tools`** | 15 core native tools and SHA-256 pinned MCP HTTP/stdio adapters. | SHA-256 descriptor pinning with mid-session rug-pull rejection; path confinement; default-deny private-IP SSRF checks. |
| **`hermes-browser`** | Async Chrome DevTools Protocol client, session tab manager, SSRF URL policy, `BrowserTool`, and `ComputerUseTool`. | Viewport-bounded coordinates; scheme/domain allow/deny policy; vault preview redaction; 4 MiB CDP frame cap. |
| **`hermes-media`** | TTS/STT providers, energy VAD, wake-word matcher, `VoiceModeController`, image/video generation, and 4 media tools. | Magic-byte container sniffing; SSRF-guarded endpoints with redirects disabled; argv-only local CLI transports. |
| **`hermes-sandbox`** | Multi-language `CodeExecutionKernel` / `CodeExecutionTool` and `ModalTerminal`, `DaytonaTerminal`, `VercelSandboxTerminal`. | Ephemeral confined session dirs; stripped loader/PATH env; hard kill-on-timeout; DNS-pinned cloud sandbox APIs. |
| **`hermes-ecosystem`** | Remote Skills Hub + scanner, OAuth PKCE/Device flow, plugin manager, `KanbanStore`/`KanbanTool`, Git worktrees, eval runner, and update checker. | 14+-rule static security scanner; symlink-refusing `0600` atomic persistence; strict SemVer downgrade guard. |
| **`hermes-agent`** | Prompt-stable turn engine, context compression, depth-capped subagent delegation, and redacted trajectory persistence. | Byte-stable index-0 system prompt; strict role alternation; single tools-disabled grace turn; deterministic compression fallback. |
| **`hermes-cron`** | Persistent scheduler with standard 5-field cron, `@macro`, interval, and natural-language schedule parsing. | `Semaphore`-bounded concurrency; explicit `MissedRunPolicy`; redacted run summaries; graceful watch shutdown. |
| **`hermes-gateway`** | `axum 0.8` OpenAI-compatible API, WebSocket JSON-RPC (`/ws`, `/api/ws`), signed webhooks (incl. WhatsApp & MS Graph), hardened SPA static serving, and stdio ACP. | Constant-time bearer & HMAC-SHA256 verification; strict CSP/security headers on dashboard assets; race-free cancellation. |
| **`hermes-platforms`** | WhatsApp Cloud API (`v21.0`) adapter, Microsoft Graph/Teams adapter, bounded `DeliveryLedger`, and polyglot-rejecting media sniffer. | Layered above `hermes-gateway` (acyclic); DNS-pinned clients with redirects disabled; constant-time webhook/clientState checks. |
| **`hermes-tui`** | `mad-core-ux` Ratatui terminal interface with Markdown rendering, streaming cursor, tool cards, and modals. | `ratatui 0.30`; four semantic themes plus `NO_COLOR`; panic-safe `TerminalGuard`; `TestBackend` snapshot coverage. |
| **`web/`** | React 19 `mad-core-ux` Web Dashboard (`@hermes/web`) built with Vite 8, Tailwind v4, `@madronis/*` packages, Biome, and Vitest. | Live WebSocket JSON-RPC client; chat/sessions/tools/approvals/Kanban/telemetry views; WCAG AA theme parity and axe-core tests. |

## `mad-core-ux` TUI & Web Dashboard

Running `hermes` without arguments opens the interactive terminal interface; running `hermes web serve` launches the gateway with the compiled React 19 Web Dashboard (`web/dist`). Both surfaces share the `mad-core-ux` semantic palette across four themes, while `NO_COLOR` strips TUI color without losing visual hierarchy.

| Theme | Canvas | Accent | Behavior |
|---|---|---|---|
| Dark | `#0D0A12` | `#8B5CF6` | Default Obsidian-Violet dark palette. |
| Light | `#FAFAFB` | `#6D28D9` | Paper-toned light canvas with deep violet accent. |
| High-Contrast Dark | `#000000` | `#C4B5FD` | Pure black canvas with high-visibility violet accent. |
| High-Contrast Light | `#FFFFFF` | `#4C1D95` | Pure white canvas with high-contrast violet accent. |
| `NO_COLOR` | Reset | Reset | Suppresses all terminal colors; bold, reverse video, and text markers preserve structure. |

| Key | Action |
|---|---|
| `Ctrl+K` | Open the command palette. |
| `F4` | Cycle between Dark, Light, High-Contrast Dark, and High-Contrast Light. |
| `Ctrl+T` / `F3` | Toggle expanded model thinking/reasoning blocks. |
| `Ctrl+B` / `F2` | Toggle the context sidebar (sessions, tokens, subagents). |
| `Ctrl+S` | Open the session picker modal. |
| `Ctrl+N` | Start a new session. |
| `F1` | Open keyboard shortcut help. |
| `Esc` | Cancel an active turn or dismiss the active overlay. |

## Quickstart

Hermes requires Rust `1.100+` (Edition 2024) and Node.js `22+` for building the optional React 19 Web Dashboard.

### Build and verify

```bash
cargo build --release --locked --bin hermes
make check          # Rust fmt-check + pedantic clippy + workspace tests
make web-install    # npm ci inside web/
make web-build      # Compile React 19 dashboard into web/dist
make check-all      # Full Rust + Web (Biome lint, tsc, Vitest, Vite build) verification
```

### Hardened container

`Containerfile` runs a three-stage hardened build (`rust:1.100.0-slim-trixie` + `node:26.13.1-trixie` -> `debian:trixie-20261104-slim`, each stage pinned by `sha256` digest) whose Debian slim runtime executes as non-root UID/GID `65532:65532`, with the compiled Web Dashboard pre-installed at `/usr/share/hermes/web`.

```bash
podman build --file Containerfile --tag hermes:latest .
# or with Docker:
docker build --file Containerfile --tag hermes:latest .
```

Default entrypoint is `/usr/local/bin/hermes` with command `gateway serve --bind 0.0.0.0 --port 8642` (auto-serving `/usr/share/hermes/web` via `HERMES_WEB_DIST_DIR`).

### Madronis LAN, Telegram Long-Polling & rs-worch

Publish `https://hermes.example.invalid` through the LAN ingress to gateway port `8642`. Keep `HERMES_GATEWAY_BEARER_TOKEN_FILE` configured; unauthenticated non-loopback binds are refused. `/healthz` is the public liveness endpoint and `/readyz` is the public readiness endpoint (`200` when ready, `503` otherwise; checks SQLite and, when Telegram long-polling is enabled, also reports the coarse `telegram` lifecycle state `starting`, `ready`, `degraded`, or `stopped`).

The runtime image is PSS-restricted compatible: UID/GID `65532`, no privilege escalation, no added capabilities, and a read-only root filesystem. Mount the persistent profile at `/var/lib/hermes`, an `emptyDir` at `/tmp`, OpenBao/Kubernetes secrets read-only at `/run/secrets/hermes/`, and optionally a ConfigMap read-only at `/etc/hermes/config.yaml`. Minimal environment bindings contain paths and URLs, never secret values:

```yaml
- name: HERMES_CONFIG_PATH
  value: /etc/hermes/config.yaml
- name: HERMES_GATEWAY_BEARER_TOKEN_FILE
  value: /run/secrets/hermes/gateway-token
- name: HERMES_PAIRING_SECRET_FILE
  value: /run/secrets/hermes/pairing-secret
- name: TELEGRAM_BOT_TOKEN_FILE
  value: /run/secrets/hermes/telegram-bot-token
- name: TELEGRAM_ALLOWED_USERS_FILE
  value: /run/secrets/hermes/telegram-allowed-users
- name: TELEGRAM_ALLOWED_CHATS_FILE
  value: /run/secrets/hermes/telegram-allowed-chats
- name: OPENAI_API_KEY_FILE
  value: /run/secrets/hermes/openai-api-key
- name: MAD_ROUTER_URL
  value: https://mad-router.example.invalid
- name: MAD_ROUTER_API_KEY_FILE
  value: /run/secrets/hermes/mad-router-api-key
- name: RS_WORCH_TOKEN_FILE
  value: /run/secrets/hermes/rs-worch-token
- name: SSL_CERT_FILE
  value: /etc/ssl/certs/ca-certificates.crt
```

Supported `*_FILE` values are newline-trimmed and loaded without mutating process environment variables. An explicitly configured `TELEGRAM_ALLOWED_CHATS_FILE` must be readable and contain at least one chat ID. `HERMES_CONFIG_PATH` replaces the default `<HERMES_HOME>/config.yaml` only when nonblank. `MAD_ROUTER_URL` selects the OpenAI-compatible provider, trims trailing slashes, and appends `/v1` when absent; `MAD_ROUTER_API_KEY` supplies its scoped bearer credential. `SSL_CERT_FILE` and `HERMES_EXTRA_CA_CERT` add PEM root certificates without replacing the built-in WebPKI roots.

A nonblank Telegram token starts the outbound-only `getUpdates` long-poll worker. No Telegram listener, webhook, public callback, or additional inbound port is required; without a token it is not started. `TELEGRAM_ALLOWED_USERS` is a comma-separated numeric user allowlist. Empty means sender pairing is mandatory. `TELEGRAM_ALLOWED_CHATS` optionally limits chats and is always enforced, including `/pair`; a configured chat file fails closed when missing, unreadable, or empty. Replies use bounded 2 MiB API reads, safe UTF-8 chunks of at most 4,096 characters, token-safe error handling, and graceful watch shutdown. Operators can use `/start`, `/help`, `/status`, `/new`, `/pair <code>`, `/approve <id>`, and `/deny <id>` from Telegram.

Declare `rs-worch` with strict MCP JSON instead of editing writable configuration in the pod. For a LAN HTTP/SSE endpoint:

```yaml
- name: HERMES_MCP_SERVERS_JSON
  value: '{"rs-worch":{"transport":"http","url":"https://rs-worch.example.invalid/mcp","allow_private":true}}'
```

`allow_private` is an explicit per-server opt-in for trusted LAN DNS/IP targets; public targets remain public-only by default. Use `"transport":"sse"` for an SSE response endpoint or `{"transport":"stdio","command":"rs-worch","args":["mcp"]}` when the executable is mounted in the image. Stdio receives `RS_WORCH_TOKEN` only in the child environment; HTTP/SSE uses a bearer header. A custom server can set `"bearer_token_env":"RS_WORCH_TOKEN"`, and `HERMES_RS_WORCH_SERVER_NAME` can rename the implicit rs-worch token binding. Descriptor SHA-256 pins are checked on every call, and tool discovery has bounded response sizes and timeouts. `security.require_https_downloads: true` opts into HTTPS-only download/package paths (HTTP loopback remains allowed).

### Common commands

```bash
# Initialize and diagnose the active profile
hermes setup
hermes doctor

# Launch the interactive mad-core-ux TUI or run a single headless turn
hermes
hermes -p "Summarize failing tests and propose the smallest fix"

# Run protocol servers and the React 19 Web Dashboard
hermes gateway serve --bind 127.0.0.1 --port 8642
hermes gateway platforms
hermes web status
hermes web serve --bind 127.0.0.1 --port 8642 --dist-dir web/dist
hermes acp

# Manage models, 23 native tools, config, sessions, skills, memory, cron, and themes
hermes model list
hermes tools list
hermes config show
hermes sessions list
hermes skills list
hermes skills hub audit ./skills/my-skill
hermes memory list
hermes cron preview "weekdays at 08:00" --count 3
hermes theme list
hermes theme preview

# Ecosystem & voice workflows
hermes kanban create "Ship release" --priority high
hermes kanban list
hermes plugins list
hermes worktree list
hermes eval inspect suite.jsonl
hermes auth status
hermes voice status
hermes voice chunk "First sentence. Second sentence." --max-chars 64
hermes update check
hermes version
```

## Security & Reliability Invariants

- **Memory safety.** Every Rust crate enforces `#![forbid(unsafe_code)]`, `clippy::pedantic`, and `unwrap_used`/`expect_used` denial in production code via the workspace lint configuration.
- **Secret zeroization and redaction.** `SecretScope`, OAuth token sets, platform configs, and gateway credentials wrap secrets in `Zeroizing`; `Redactor` scrubs known secrets and token patterns from logs, tool outputs, CLI errors, voice transcripts, and persisted trajectories.
- **Prompt-cache immutability.** Index-0 system prompts remain byte-stable across turns, slash-skill injections, and context compression; Anthropic requests emit `cache_control: ephemeral` without mutating prior message bytes.
- **Strict role alternation.** Transcript persistence, compression boundaries, steering injections, and subagent failure paths maintain valid provider message alternation and assistant/tool-call pairing.
- **Fail-closed path and SSRF boundaries.** `PathPolicy` canonicalizes and confines workspace reads/writes (rejecting symlink escapes); `SsrfPolicy` blocks loopback, RFC 1918, link-local/IMDS, Teredo, 6to4, and IPv4-mapped IPv6 targets with HTTP redirects disabled and DNS address pinning.
- **Hardened Web Dashboard & webhook endpoints.** Dashboard static/SPA responses enforce `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and strict `Content-Security-Policy`; WhatsApp `hub.challenge` and MS Graph `validationToken` echoes are length-bounded (`<= 512` chars) and reject control and HTML-significant characters.
- **SHA-256 MCP & supply-chain pinning.** MCP tool descriptors, installed plugins (`plugins.lock.json`), Skills Hub packages (`skills.lock.json`), and staged self-updates are SHA-256 verified in constant time with strict SemVer downgrade blocking.
- **Non-root hardened runtime.** Release container images execute as `65532:65532` on a digest-pinned Debian slim runtime whose only added package is `ca-certificates`.

## License

Hermes is released under the MIT License. See [`LICENSE`](LICENSE).
