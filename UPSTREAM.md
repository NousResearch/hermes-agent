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
| `e3498dc77c6c..43bc3bc3834c` | 13 commits, 16 files (`.github/*`, `scripts/ci/*`, `apps/desktop/e2e/core/*`, `agent/stream_delivery.py`, `tests/*`) | `N/A` / `tracked` | Twelve Playwright desktop E2E deflake CI commits are `N/A` to the pure-Rust workspace (required status check `All required checks pass (v2)` unchanged); superseded stream-callback fencing for tool-gen, commentary, and reasoning-flag mutations (`43bc3bc3834`, `agent/stream_delivery.py`) is tracked for Rust follow-up in `PARITY.md` with zero Python runtime files added. |
| `1a6602a28aaa..e3498dc77c6c` | 16 commits, 24 files (`plugins/video_gen/fal/*`, `tools/video_generation_tool.py`, `plugin-catalog/*`, `tests/*`) | `N/A` / `tracked` | Windows CUDA `pm` integration test (`57fea7f1b1f`) and external `stream-platform` plugin catalog pin (`9faf46c1027`) are `N/A`; FAL video-generation model-option/storyboard/reference controls (`37f796cce82..e3498dc77c6`) are tracked for Rust follow-up in `PARITY.md` with zero Python runtime files added. |
| `a80ea6e72b5f..1a6602a28aaa` | 36 commits, 93 files (`pm/*`, `apps/desktop/*`, `hermes_cli/local_runtime/*`, `tools/connectors/*`, `gateway/*`, `persistence/*`, `tests/*`) | `N/A` / `tracked` | Python `pm/` shared test-env pool (`0372343d3e9..1a6602a28aa`, 9 commits) and Electron/TS `apps/desktop/*` pop-out retry UI (`380148edabe..d6267675b9d`, 6 commits) are `N/A` to the pure-Rust workspace; gateway read-path lock avoidance (`ef7cd49f069`) is already covered by Rust SQLite WAL readers; connector schema/skill caching (`d9b6dbdd0f1`), local-models recovery (`f7cf09eeca4..c01fe71b527`), and CLI stream-preview repainting (`0bb2031bb07..7580a338392`) are tracked for Rust follow-up in `PARITY.md`. Required status check `All required checks pass (v2)` is mapped to the aggregate Rust+Web gate job in `.github/workflows/rust-workspace.yml`. |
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
