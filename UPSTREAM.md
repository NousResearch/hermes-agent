# Upstream tracking

This repository is a Rust port of [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent).
The `upstream/main` remote carries the original implementation this port tracks.

## How this branch relates to upstream

- The branch shares history with upstream. `SYNC_STATE` records the upstream repository and the
  merge-base commit — the upstream commit this branch actually contains
  (`git merge-base HEAD upstream/main`).
- Upstream changes reach this branch through reviewed merges of `upstream/main`. The merge-base in
  `SYNC_STATE` is refreshed with every merge.
- Upstream features are ported into the Rust workspace crate by crate under the workspace's
  fail-closed security boundaries.

## Recent upstream disposition log

| Upstream range | Commits / files | Disposition | Summary and Rust exposure note |
|---|---|---|---|
| `6f19e3e6b83c..a80ea6e72b5f` | 4 commits, 9 files (`apps/desktop/*`) | `N/A` | Desktop React/TypeScript pop-out progress and goal-card UI fixes (`50683b67145`, `05522e65cd5`, `160b6395d85`, `a80ea6e72b5`). Desktop tree is excluded from the pure-Rust workspace; zero Rust runtime or security exposure. |
| `db230aed6d41..6f19e3e6b83c` | 18 commits (`apps/desktop/*`, `tools/connectors/*`, runtime) | `ported` / `N/A` | Connector MCP OAuth loopback redirect, preflight, callback classification, and rollback coordinator (`148b9eadf2ce`) ported with 56 golden cases in `crates/hermes-tools/src/mcp_oauth.rs`; desktop-only UI edits `N/A`; remaining runtime follow-ups tracked in `PARITY.md`. |
| `8849af4ecf7d..db230aed6d41` | 11 commits (gateway drain, desktop) | `ported` / `N/A` | External drain-control marker contract wired into live `/api/status` and WebSocket RPC gating with 55 golden cases in `crates/hermes-gateway/src/drain_control.rs`; desktop edits `N/A`. |
| `e2b8af9c4b7e..8849af4ecf7d` | 14 commits (gateway public status, connectors) | `ported` / `N/A` | Public gateway status projection wired into live `/api/status` with 48 golden cases in `crates/hermes-gateway/src/public_status.rs`; desktop edits `N/A`. |
| `997291122501..e2b8af9c4b7e` | 29 commits (voice transcripts, connector targets, error surface) | `ported` / `N/A` | Live-voice transcript merging (`crates/hermes-core/src/voice_transcripts.rs`, 36 cases), connector target normalization & credential hygiene (`crates/hermes-tools/src/connector_targets.rs`, 48 cases), and structured error-surface classification (`crates/hermes-agent/src/error_surface.rs`, 50 cases) ported and verified. |

## Trees mirrored byte for byte

The following trees are mirrored byte for byte from upstream and are never edited on this branch:

- `skills/`
- `optional-skills/`
- `locales/`

The single file under those trees that this branch maintains is `locales/_keys.desktop.json`, the
locale key manifest for this branch's own web dashboard.

Everything else in this repository is Rust code, tests, and documents written for this port.
