# Upstream parity ledger

Upstream: https://github.com/NousResearch/hermes-agent  
Reference: `upstream/main`  
Pinned commit: `7bd5e4f251442d0d9040c06a2e5e65f822672c46`

This file records the upstream improvements ported into the pure-Rust workspace. Each port keeps Rust's existing fail-closed boundaries and has local regression coverage rather than copying Python implementation details verbatim. The non-applicable section also accounts for upstream changes whose source subsystems have no counterpart here.

| Upstream commit | Improvement | Rust port |
|---|---|---|
| `83dd68624a73aea674abffb285203ef0ac5b9dce` | Gate host power operations sent over SSH, reconstruct the remote command, reuse the sudo/wrapper-aware power rules, and bound nested scans. | `crates/hermes-security/src/approval.rs` |
| `43a693e23e30da18c31a0189d00ec3c096c0bbce` | Read SSH options after the destination, ignore non-executing modes, and skip remote command lines composed solely of data-only operations. | `crates/hermes-security/src/approval.rs` |
| `5c2b5d0686fc88e21e165048b81c9bd3a6cfb503` | Exclude execution-capable readers from the data-only set, restrict path-qualified data commands to system bin directories, and share scan limits across nested SSH commands. | `crates/hermes-security/src/approval.rs` |
| `6832be2383c14882d341863a9a9f976bd724622f` | Apply only the power rules to remote commands, conservatively handle redirects, skip `-N`/`-O`, and add the 16-KiB scan budget. | `crates/hermes-security/src/approval.rs` |
| `e7fa073a83eaa12fe1cc99c891b3c46106504a51` | Stop SSH argument parsing at redirects among its own words and charge the whole SSH command against the scan budget. | `crates/hermes-security/src/approval.rs` |
| `0753ee435397a8420c23d17d1c3a572d4e2b3e66` | Join quote and backslash pieces before power-word checks and remote power analysis. | `crates/hermes-security/src/approval.rs` |
| `d0f42d83de4a11d5f299143e26f1c93aee72430f` | Distinguish read-only sudo permission listings from destructive power commands; retain coverage for deceptive flags, substitutions, and subsequent commands. | `crates/hermes-security/src/approval.rs` |
| `45f1c24e863736a21c148583c72d2df052b116a2` | Skip impossible equals-assignment scans in ordinary output. | `crates/hermes-security/src/redact.rs` |
| `9c6d51294b9c46591d8ab50fb4cddf0666eda898` | Keep the assignment prefilter synchronized with every secret-key grammar literal and test that invariant. | `crates/hermes-security/src/redact.rs` |
| `501a76d2ee173269ee2bda7086c47f4f9b6a70fb` | Memoize `SKILL.md` frontmatter parses on exact content. | `crates/hermes-skills/src/registry.rs`, `crates/hermes-skills/src/frontmatter.rs` |
| `f2b6eb1942e9d8f30b2a9004a15a2e85070da639` | Key parse memoization by SHA-256 content digest and drop memoized parses on reload. | `crates/hermes-skills/src/registry.rs` |
| `f65bd680f00a8aa5233f16f6b37a786274df82a6` | Return isolated owned frontmatter to callers and prevent in-flight parses from repopulating a reloaded memo. | `crates/hermes-skills/src/registry.rs` |
| `94773dd1df30b997f9c38a194bf562b8097a4f64` | Deliver the complete skill through `skill_view`, never a premature preview. | `crates/hermes-tools/src/state_tools.rs`, `crates/hermes-tools/src/lib.rs` |
| `781706891e41bacc0ba0348a9d528ade159d1b85` | Seal an open streamed reply before starting an in-band follow-up or steer reply. | `crates/hermes-gateway/src/stream.rs`, `crates/hermes-gateway/src/server.rs` |
| `c6f26285fdcf56f11e1eef89c2c26a34b08166b5` | Add opt-in `security.require_https_downloads`, retaining loopback support and backward-compatible defaults. | `crates/hermes-core/src/config.rs`, `crates/hermes-ecosystem/src/{support,updater,skills_hub}.rs`, `src/commands_extra.rs` |

## Non-applicable changes at the pinned commit

| Upstream commit(s) | Source subsystem | Why no Rust port applies |
|---|---|---|
| `03e2c5c523bac918a459d8108b02a3bab3315a69`, `b9106af12920578b2bf5a9990e8e740a49a71a09`, `8d6cb3b65d79e7bd9e2119ea5ce5ae8a735ecef6`, `b2d64bcffc226b8f1d86047c9fa54bc600e00ba8` | Python session title generation and Desktop attachment/paste previews | The Rust workspace has no session title generator, `title_preview` input, or attachment-only title path. |
| `af64d2ae2aa47cc2246c51fe240baf94c9390a79`, `0ba455f5831f951a25a12841d7cf16d2dd350300`, `3409f63fd262cacc0f27876199eaaef877eb2150` | Python Kanban worker dispatch, CLI/daemon cap resolution, and the Desktop dashboard dispatch route | The Rust Kanban component is a JSON board store and tool adapter without a worker dispatcher, dispatch daemon, or plugin dispatch route. |
| `bd00adfa4f1fc3648a4c9b7bc8a3313a5a041009`, `140988af28589d0b5721c43c937d3ac6ce68fe9d` | Desktop chat-overlay letter scatter/rewind effects | The Rust workspace has no Desktop chat-overlay or text-effect subsystem. |
| `7bd5e4f251442d0d9040c06a2e5e65f822672c46` | Desktop primary-chat ownership across gateway switches | The Rust workspace has no Desktop gateway route or chat-surface ownership store. |
