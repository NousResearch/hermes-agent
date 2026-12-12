# Hermes

**A pure-Rust AI agent runtime, HTTP/WS/ACP gateway, and `mad-core-ux` Ratatui TUI in one 12-crate acyclic workspace.**

![Rust 1.100+ / Edition 2024](https://img.shields.io/badge/Rust-1.100%2B%20%2F%20Edition%202024-CE422B?style=flat-square&logo=rust&logoColor=white)
![forbid(unsafe_code)](https://img.shields.io/badge/%23!%5Bforbid%28unsafe__code%29%5D-forbidden-2F855A?style=flat-square)
![12-Crate Acyclic Workspace](https://img.shields.io/badge/12--Crate-Acyclic%20Workspace-7C3AED?style=flat-square)
![mad-core-ux Ratatui TUI](https://img.shields.io/badge/TUI-mad--core--ux%20%2F%20Ratatui-0D0A12?style=flat-square)
![License MIT](https://img.shields.io/badge/license-MIT-0EA5E9?style=flat-square)

`hermes` is a single Edition 2024 Rust binary that unifies an agent runtime, an Axum HTTP/WebSocket/ACP gateway, a persistent cron scheduler, and the `mad-core-ux` Ratatui TUI. Sessions, memory, schedules, and configuration are durable and profile-scoped, while every tool invocation crosses explicit approval, confinement, and SSRF policy boundaries.

## Architecture

The `hermes` CLI is the composition root. `hermes-tui` is decoupled from `hermes-agent` through the `TuiDriver` trait (bridged by `AgentTuiDriver` in the binary); `hermes-gateway` exposes HTTP/WebSocket/Webhook/ACP surfaces backed by `hermes-agent` and `hermes-cron`; and `hermes-core` anchors the acyclic workspace DAG.

```mermaid
flowchart TB
    CLI["hermes unified CLI (clap 4.6 + AgentTuiDriver)"]
    TUI["hermes-tui (ratatui 0.30 + mad-core-ux 4 themes + NO_COLOR)"]
    GATEWAY["hermes-gateway (axum 0.8 OpenAI /v1/chat/completions + WebSocket JSON-RPC + Signed Webhooks + stdio ACP)"]
    CRON["hermes-cron (bounded scheduler + natural-language expressions)"]
    AGENT["hermes-agent (byte-stable system prompt + strict role alternation + context compression + depth-capped subagents + redacted trajectories)"]
    TOOLS["hermes-tools (14 native tools + SHA-256 rug-pull-pinned MCP HTTP/stdio client)"]
    PROVIDERS["hermes-providers (OpenAI-compatible + Anthropic prompt caching + SSE streaming + credential pool rotation)"]
    SKILLS["hermes-skills (agentskills.io catalog + learning curator)"]
    TERMINAL["hermes-terminal (Local + hardened Docker/SSH/Kubernetes backends + background registry)"]
    STORAGE["hermes-storage (SQLite WAL + FTS5 + transactional compaction + atomic VACUUM INTO backups)"]
    SECURITY["hermes-security (4-mode approval engine + fail-closed PathPolicy + IPv4/IPv6 SSRF + HMAC-SHA256 pairing + secret redactor)"]
    CORE["hermes-core (multi-profile HermesHome, YAML config, Zeroizing SecretScope, SOUL.md/AGENTS.md context, i18n)"]

    CLI --> TUI
    CLI --> GATEWAY
    CLI --> CRON
    CLI --> AGENT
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

## Workspace Crate Map

The **12-Crate Acyclic Workspace** consists of the `hermes` binary and 11 library crates. Every crate compiles under `#![forbid(unsafe_code)]` and `clippy::pedantic` with `-D warnings`.

| Crate | Purpose | Key guarantees |
|---|---|---|
| **`hermes`** | Unified `clap 4.6` binary for setup, diagnostics, one-shot prompts, TUI launch, gateway, ACP, sessions, skills, memory, cron, themes, and configuration. | Single typed command tree; `AgentTuiDriver` bridges `AIAgent` and `TuiDriver`; secret-redacted error reporting. |
| **`hermes-core`** | Multi-profile `HermesHome`, YAML configuration, canonical domain types, `SOUL.md`/`AGENTS.md` context, and i18n. | Profile-scoped paths; `Zeroizing` `SecretScope`; deterministic context assembly; zero unsafe code. |
| **`hermes-security`** | 4-mode approval engine, fail-closed `PathPolicy`, IPv4/IPv6 SSRF validation, HMAC-SHA256 pairing, and secret redaction. | Deny-by-default boundaries; constant-time comparisons; secrets zeroized and redacted before persistence. |
| **`hermes-storage`** | SQLite-backed sessions, transcripts, memory, FTS5 search, and cron state. | SQLite WAL journaling; FTS5 search; transactional compaction with audit log; atomic `VACUUM INTO` backups (`0600`). |
| **`hermes-providers`** | OpenAI-compatible and Anthropic model clients, model catalog, credential pool, and router. | SSE streaming; Anthropic `cache_control: ephemeral`; credential rotation with cooldown; fragmented tool-call assembly. |
| **`hermes-skills`** | `agentskills.io` YAML frontmatter parser/renderer, multi-root catalog discovery, and learning curator. | Symlink-refusing installs; SHA-256 content addressing; `/<skill>` user-message injection preserving prompt cache. |
| **`hermes-terminal`** | Local execution plus hardened Docker, SSH, and Kubernetes backend adapters and background process registry. | Bounded output; timeout process termination; clean env filtering; broadcast completion events. |
| **`hermes-tools`** | 14 native tools (`read_file`, `write_file`, `patch_file`, `search_files`, `terminal`, `web_fetch`, `web_search`, `todo`, `memory`, `session_search`, `skills`, `cronjob`, `clarify`, `delegate_task`) and MCP HTTP/stdio adapters. | SHA-256 descriptor pinning with mid-session rug-pull rejection; path confinement; default-deny private-IP SSRF checks. |
| **`hermes-agent`** | Prompt-stable turn engine, context compression, depth-capped subagent delegation, and redacted trajectory persistence. | Byte-stable index-0 system prompt; strict role alternation; single tools-disabled grace turn; deterministic compression fallback. |
| **`hermes-cron`** | Persistent scheduler with standard 5-field cron, `@macro`, interval, and natural-language schedule parsing. | `Semaphore`-bounded concurrency; explicit `MissedRunPolicy`; redacted run summaries; graceful watch shutdown. |
| **`hermes-gateway`** | `axum 0.8` OpenAI-compatible API, WebSocket JSON-RPC, HMAC-signed webhooks, and stdio ACP JSON-RPC 2.0 server. | Constant-time bearer and HMAC-SHA256 verification; pre-booked race-free ACP cancellation; layer-1/layer-2 control interception. |
| **`hermes-tui`** | `mad-core-ux` Ratatui terminal interface with Markdown rendering, streaming cursor, tool cards, and modals. | `ratatui 0.30`; four semantic themes plus `NO_COLOR`; panic-safe `TerminalGuard`; `TestBackend` snapshot coverage. |

## `mad-core-ux` TUI

Running `hermes` without arguments opens the interactive terminal interface. Its semantic palette preserves contrast and focus hierarchy across all four themes, while `NO_COLOR` strips color without losing visual hierarchy.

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

Hermes requires Rust `1.100+` (Edition 2024).

### Build and verify

```bash
cargo build --release --locked --bin hermes
make build
make check
make test
```

- `cargo build --release --locked --bin hermes` builds the optimized single binary.
- `make check` runs `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.

### Distroless container

`Containerfile` builds a multi-stage hardened image from `rust:1.100-slim-bookworm` into `gcr.io/distroless/cc-debian12:nonroot` (UID/GID `65532:65532`, no shell or package manager).

```bash
podman build --file Containerfile --tag hermes:latest .
# or with Docker:
docker build --file Containerfile --tag hermes:latest .
```

Default entrypoint is `/usr/local/bin/hermes` with command `gateway serve --bind 0.0.0.0 --port 8642`.

### Common commands

```bash
# Initialize and diagnose the active profile
hermes setup
hermes doctor

# Launch the interactive mad-core-ux TUI or run a single headless turn
hermes
hermes -p "Summarize failing tests and propose the smallest fix"

# Run protocol servers
hermes gateway serve --bind 127.0.0.1 --port 8642
hermes acp

# Manage models, tools, config, sessions, skills, memory, cron, and themes
hermes model list
hermes tools list
hermes config show
hermes sessions list
hermes skills list
hermes memory list
hermes cron preview "weekdays at 08:00" --count 3
hermes theme list
hermes theme preview
hermes version
```

## Security & Reliability Invariants

- **Memory safety.** Every crate enforces `#![forbid(unsafe_code)]` via the workspace lint configuration.
- **Secret zeroization and redaction.** `SecretScope` and gateway credentials wrap secrets in `Zeroizing`; `Redactor` scrubs known secrets and token patterns from logs, tool outputs, CLI errors, and persisted trajectories.
- **Prompt-cache immutability.** Index-0 system prompts remain byte-stable across turns, slash-skill injections, and context compression; Anthropic requests emit `cache_control: ephemeral` without mutating prior message bytes.
- **Strict role alternation.** Transcript persistence, compression boundaries, steering injections, and subagent failure paths maintain valid provider message alternation and assistant/tool-call pairing.
- **Fail-closed path and SSRF boundaries.** `PathPolicy` canonicalizes and confines workspace reads/writes (rejecting symlink escapes); `SsrfPolicy` blocks loopback, RFC 1918, link-local/IMDS, Teredo, 6to4, and IPv4-mapped IPv6 targets with HTTP redirects disabled.
- **SHA-256 MCP descriptor pinning.** MCP tool names, descriptions, and input schemas are hashed on first discovery and re-verified against the pin store on every call and listing to block mid-session rug pulls.
- **Constant-time HMAC-SHA256 verification.** Bearer credentials, webhook signatures, and pairing proofs are validated in constant time.
- **Non-root distroless runtime.** Release container images execute as `65532:65532` on distroless without a shell or package manager.

## License

Hermes is released under the MIT License. See [`LICENSE`](LICENSE).
