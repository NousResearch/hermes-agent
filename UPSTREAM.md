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
  fail-closed security boundaries; the per-interval porting ledger is maintained outside this
  repository.

## Trees mirrored byte for byte

The following trees are mirrored byte for byte from upstream and are never edited on this branch:

- `skills/`
- `optional-skills/`
- `locales/`

The single file under those trees that this branch maintains is `locales/_keys.desktop.json`, the
locale key manifest for this branch's own web dashboard.

Everything else in this repository is Rust code, tests, and documents written for this port.
