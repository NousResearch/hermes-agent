# Upstream parity ledger

Upstream: https://github.com/NousResearch/hermes-agent  
Reference: `upstream/main`  
Pinned commit: `f53fea45ee6e5a74cd44d80b1ee448a0a74877dd`

This file records the upstream improvements ported into the pure-Rust workspace. Each port keeps Rust's existing fail-closed boundaries and has local regression coverage rather than copying Python implementation details verbatim.

| Upstream commit | Improvement | Rust port |
|---|---|---|
| `d0f42d83de4a11d5f299143e26f1c93aee72430f` | Distinguish read-only sudo permission listings from destructive power commands; retain coverage for deceptive flags, substitutions, and subsequent commands. | `crates/hermes-security/src/approval.rs` |
| `45f1c24e863736a21c148583c72d2df052b116a2` | Skip impossible equals-assignment scans in ordinary output. | `crates/hermes-security/src/redact.rs` |
| `9c6d51294b9c46591d8ab50fb4cddf0666eda898` | Keep the assignment prefilter synchronized with every secret-key grammar literal and test that invariant. | `crates/hermes-security/src/redact.rs` |
| `501a76d2ee173269ee2bda7086c47f4f9b6a70fb` | Memoize `SKILL.md` frontmatter parses on exact content. | `crates/hermes-skills/src/registry.rs`, `crates/hermes-skills/src/frontmatter.rs` |
| `f2b6eb1942e9d8f30b2a9004a15a2e85070da639` | Key parse memoization by SHA-256 content digest and drop memoized parses on reload. | `crates/hermes-skills/src/registry.rs` |
| `f65bd680f00a8aa5233f16f6b37a786274df82a6` | Return isolated owned frontmatter to callers and prevent in-flight parses from repopulating a reloaded memo. | `crates/hermes-skills/src/registry.rs` |
| `94773dd1df30b997f9c38a194bf562b8097a4f64` | Deliver the complete skill through `skill_view`, never a premature preview. | `crates/hermes-tools/src/state_tools.rs`, `crates/hermes-tools/src/lib.rs` |
| `781706891e41bacc0ba0348a9d528ade159d1b85` | Seal an open streamed reply before starting an in-band follow-up or steer reply. | `crates/hermes-gateway/src/stream.rs`, `crates/hermes-gateway/src/server.rs` |
| `c6f26285fdcf56f11e1eef89c2c26a34b08166b5` | Add opt-in `security.require_https_downloads`, retaining loopback support and backward-compatible defaults. | `crates/hermes-core/src/config.rs`, `crates/hermes-ecosystem/src/{support,updater,skills_hub}.rs`, `src/commands_extra.rs` |
