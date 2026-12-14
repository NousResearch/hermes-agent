# Upstream parity ledger

Upstream: https://github.com/NousResearch/hermes-agent  
Reference: `upstream/main`  
Pinned commit: `2e63d5f963722790b3531d1160a843eeac4901a0`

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
| `301954928a2adbade707ca251424a5ccf966ec87` | Add the dated `deepseek/deepseek-v4.1-flash-1214` snapshot to OpenRouter and Nous ahead of the 1017 snapshot, with the same dated-snapshot meaning and no OpenRouter pricing row. | `crates/hermes-providers/src/catalog.rs` exposes the exact slug through both providers with tool/reasoning support, zero routed pricing, and the commit-stated 1,048,576-token context. `crates/hermes-providers/src/lib.rs` verifies provider filtering, qualified lookup, metadata, and context discovery. |
| `78f75628b636a9440924dcb378c515ec5b694a60` | Prevent large profiles from turning each streamed update into a full-profile session rescan/refresh by bounding recent-session processing. | `crates/hermes-storage/src/schema.rs` schema v2 replaces `idx_sessions_updated_at` with the query-matching `(updated_at DESC, id DESC)` index. `crates/hermes-storage/src/lib.rs` covers idempotent v1 migration, 10,001-session indexed pagination, equal timestamps, and old-session updates. The Python fingerprint-window/full-refresh machinery is not copied; see the architecture note below. |

The model entry deliberately uses the 1,048,576-token context stated by `301954928a` and requested for this port. At that same commit, upstream's `agent/model_metadata.py` family table instead says 1,000,000 for `deepseek-v4.1-flash`; this upstream prose/table discrepancy is not silently normalized here.

## Non-applicable changes at the pinned commit

| Upstream commit(s) | Source subsystem | Why no Rust port applies |
|---|---|---|
| `03e2c5c523bac918a459d8108b02a3bab3315a69`, `b9106af12920578b2bf5a9990e8e740a49a71a09`, `8d6cb3b65d79e7bd9e2119ea5ce5ae8a735ecef6`, `b2d64bcffc226b8f1d86047c9fa54bc600e00ba8` | Python session title generation and Desktop attachment/paste previews | The Rust workspace has no session title generator, `title_preview` input, or attachment-only title path. |
| `af64d2ae2aa47cc2246c51fe240baf94c9390a79`, `0ba455f5831f951a25a12841d7cf16d2dd350300`, `3409f63fd262cacc0f27876199eaaef877eb2150` | Python Kanban worker dispatch, CLI/daemon cap resolution, and the Desktop dashboard dispatch route | The Rust Kanban component is a JSON board store and tool adapter without a worker dispatcher, dispatch daemon, or plugin dispatch route. |
| `bd00adfa4f1fc3648a4c9b7bc8a3313a5a041009`, `140988af28589d0b5721c43c937d3ac6ce68fe9d` | Desktop chat-overlay letter scatter/rewind effects | The Rust workspace has no Desktop chat-overlay or text-effect subsystem. |
| `7bd5e4f251442d0d9040c06a2e5e65f822672c46` | Desktop primary-chat ownership across gateway switches | The Rust workspace has no Desktop gateway route or chat-surface ownership store. |
| `017e6b9d58ac519e7ccad2938b25606be43ee975` | Trigger-written session change journal names old-row writes outside the Python watcher's 10,000-row fingerprint window. | The Rust gateway has no session fingerprint baseline or revision-span delta protocol to attribute. Fresh indexed SQL reads see old-row writes directly, so a journal and its per-mutation write/prune overhead would have no consumer. |
| `396cb1799af4ec0b725fd90def8a7456328ff4e6` | Force a full refresh when the Python watcher's profile crosses the 10,000-row window boundary. | Rust stores no truncated baseline and emits no `full_refresh`/`tree_changed` session payload, so there is no threshold-crossing ambiguity to repair. |
| `6f223058af72910fa2428a64d24efc554f68ebeb` | Force a full refresh when any Python session-list revision trigger is missing, preventing unjournaled old-row writes from disappearing. | Rust has no session revision triggers or journal whose completeness must be validated. Session reads query the table directly through the composite ordering index. |
| `2e63d5f963722790b3531d1160a843eeac4901a0` | Add the explicit current-signature null check needed by Python static type narrowing; no runtime behavior change. | The corresponding Python watcher and union-narrowing issue do not exist in Rust; `Option` handling is checked at compile time. |
| `31bf7bb12d3e91ae701071957f90b4ceb577b3d9` | Keep relayed Desktop Webapp pop-out group-chat synchronization pinned to its own gateway. | The Rust workspace has no Desktop group-chat bot plugin, cross-gateway profile relay, or browser pop-out connection routing. |
| `cbece7245f27e01f9e3a975b4f9956ebbb563961` | Make the Desktop tail-resync end-to-end spec open and read work folds atomically. | The Rust workspace has no Desktop Electron end-to-end harness or work-fold UI. |
| `d8783bdcb3c88d9639e0157aa05ba645b94fdcb6` | Add the Icarus Desktop companion entry to the Python/Desktop plugin catalog. | The Rust workspace has no Desktop companion manifest or catalog card to publish. |
| `4ee15fb2651924945efd8c3c0a43dcd4ff7e1ddd` | Link Icarus's external testing guide from its Desktop catalog card. | No Rust Icarus card, `readme` presentation flag, or Desktop catalog exists. |
| `f6aecc9d370b1551305a02f8bcd14b8dc826ad96` | Add Icarus gameplay and companion animation screenshots to its Desktop catalog gallery. | The Rust workspace has no Desktop plugin screenshot gallery. |

## Large-profile gateway architecture

Upstream's `tui_gateway` polls tracked read-only SQLite connections on a broadcast floor, fingerprints session projections, and falls back to full refreshes when its bounded baseline cannot attribute changes. The Rust gateway does **not** poll SQLite or cache a 10,000-row session snapshot: `session.list` in `crates/hermes-gateway/src/server.rs` performs an on-demand query capped at 100 rows. Live turn events use in-process Tokio broadcast/MPSC channels in `hermes-agent`; those channels are not a database change journal. Consequently, the upstream journal, trigger-validation, and full-refresh repairs are superseded only at the architectural level—they are not missing session-broadcast features in this Rust gateway.

Schema v2 ports the reusable performance benefit without those extra writes or invalidation states. `StateStore::list_sessions` reads the recent page directly in deterministic `(updated_at DESC, id DESC)` order. Its composite index avoids sorting the entire session table and visits only the index entries needed for the requested limit/offset page; the common gateway page (offset zero, at most 100 rows) needs an index seek plus at most 100 row lookups. Old-session renames remain visible on their next query and deletes are never confused with rows that merely left a cached window. Deeper offset pages retain their normal linear offset cost.
