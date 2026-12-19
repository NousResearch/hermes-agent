# Hermes — Workspace Agent & Contributor Guide

Pure-Rust 17-crate acyclic workspace (16 library crates plus the `hermes` binary; Edition 2024, Rust `1.100+`).

## Quick Commands

```bash
make fmt        # cargo fmt --all
make fmt-check  # cargo fmt --all --check
make clippy     # cargo clippy --workspace --all-targets -- -D warnings
make test       # cargo test --workspace
make check      # fmt-check + clippy + test
make release    # cargo build --release --locked --bin hermes
```

## Non-Negotiable Workspace Invariants

1. **Zero `unsafe`:** Every crate inherits `unsafe_code = "forbid"` from `Cargo.toml` and declares `#![forbid(unsafe_code)]`.
2. **Zero warnings:** `cargo fmt --all --check` and `cargo clippy --workspace --all-targets -- -D warnings` (pedantic + `unwrap_used` + `expect_used` + `missing_docs`) must pass with zero warnings.
3. **Acyclic DAG:** Preserve the dependency hierarchy (`hermes-core` -> `hermes-storage`/`hermes-security` -> `hermes-providers`/`hermes-skills`/`hermes-terminal`/`hermes-cron`/`hermes-tui` -> `hermes-tools` -> `hermes-agent` -> `hermes-gateway` -> `hermes`). Keep `hermes-tui` decoupled from `hermes-agent` via `TuiDriver`.
4. **Prompt-cache immutability & role alternation:** Index-0 system prompts are byte-stable across turns and compression; `/<skill>` injections and steering go into user messages; tool results stay paired with their assistant tool calls.
5. **Fail-closed security:** Never print or log secrets (`SecretScope` + `Redactor`), enforce `PathPolicy` confinement, keep SSRF protection and disabled HTTP redirects on outbound web/MCP fetches, and verify SHA-256 MCP tool pins on every call.
6. **TUI palette fidelity:** Preserve the `mad-core-ux` Dark (`#0D0A12`/`#8B5CF6`), Light (`#FAFAFB`/`#6D28D9`), High-Contrast Dark (`#000000`/`#C4B5FD`), High-Contrast Light (`#FFFFFF`/`#4C1D95`), and `NO_COLOR` palettes with `TestBackend` snapshot coverage.
