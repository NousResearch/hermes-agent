# macOS bundle updates

Tagged macOS bundles use `electron-updater`. The bundled stamp and a Light
canary's name that owner; any other Light build has no feed and names `external`. Stable and canary are separate application identities; each
updates within its baked channel. Development and bootstrap installs keep
checkout updates.

One-off builds carry `source: commit-build` and have no updater. Their package
identity includes the short commit SHA, so different commit builds can coexist.
Checks and apply requests explain that the developer must provide a new build.
This applies to the desktop and its bundled CLI, not to an unrelated remote
backend the desktop connects to.

## Feed contract

Channel registration lives in R2 at `releases/channels/NAME.json`, not in a
checked-in channel map. Channel bundles resolve that record and its digest-bound
build manifest before selecting an immutable native feed. The admitted request
keeps the application identity stable across builds and records the source commit
separately from the increasing native package version.

Existing tagged clients retain their native feed URLs. The generic
`apps/desktop/update-feed.cjs` adapter computes these legacy paths; it does not
register channels. The builder writes the legacy URL into `app-update.yml`;
`updates.desktop_feed_base_url` can supply an explicit bucket-base URL.

- Stable: `releases/darwin/stable/stable-mac.yml` (and the unversioned Apple Silicon DMG alias at `releases/darwin/stable/HermesBundled-mac-arm64.dmg`, updated during stable desktop promotion with `Cache-Control: no-store`)
- Canary: `releases/darwin/canary/canary-mac.yml`
- Light: the same paths with `light/` between `darwin/` and the channel.
- Artifacts: `releases/tag/TAG/FILENAME`, shared by download links and feeds.
- Channel-build artifacts and native metadata: `releases/channel-builds/BUILD_ID/`.

Retirement is a different operation from a native update: the old channel points
to a qualified official destination, not to a differently named package in its
own native feed. The explicit migration action must preserve user state and
verify destination readiness before removing the preview application. Keeping
the qualified receiver manifest immutable lets an offline preview migrate after
the destination channel has advanced; the destination subsequently owns updates.

The current workflow builds the bundled variant on ARM64 runners only; there is
no Intel (x64) leg. Light is built for canaries only, by `desktop-release-light.yml`;
its stable feed path is reserved but nothing publishes it yet.

`python -m scripts.releases.r2 finalize` requires exactly one metadata file,
named `arm64-CHANNEL-mac.yml`. It rejects wrong
versions, variants, architectures, hashes and inconsistent legacy path fields.
Each referenced ZIP/DMG is streamed back and checked against its SHA-512 and
size. Publication checks the live version, conditionally replaces its ETag,
and reads back the resulting feed. Same-tag macOS artifacts cannot be overwritten
with different bytes. Mutable feeds use `Cache-Control: no-store`.
Canary retention protects the artifacts and blockmaps referenced by live feeds.
An unreadable feed prevents pruning.

## Client lifecycle

Checks never download automatically. Apply rechecks the release, downloads it,
and waits for Squirrel.Mac to accept the signed app. Only then does Hermes stop
its app-owned backends and request installation/relaunch. Unrelated quits do
not trigger installation. Downloads and native-verification failures leave
backends running. Concurrent checks cannot replace an apply operation's target.
The existing checkout updater never mutates the sealed app bundle.

### Why the cache can hold two identical ZIPs

In `electron-updater` 6.8.12, the cache under `~/Library/Caches` is named by
`updaterCacheDirName` in the installed bundle's `app-update.yml` (falling back to
its app name). The two ZIPs in [#178228](https://github.com/NousResearch/hermes-agent/issues/178228)
are in that cache, not in the separate Squirrel.Mac/ShipIt cache:

- `pending/<release ZIP>` is the file served to Squirrel.Mac over loopback.
  `pending/update-info.json` identifies the download by filename and digest.
  A later updater process can reuse this ZIP for a retry after validating it
  against the feed. A later download with a different digest invalidates the
  old pending entry.
- `update.zip` is copied from that download before native installation when
  differential downloads are enabled. It is the input ZIP for the next delta,
  not a spare download. `current.blockmap`, when present, helps plan that delta.

Native `update-downloaded` means the signed app was accepted for staging. Hermes
reports a handoff after calling `quitAndInstall`. Neither confirms that ShipIt
replaced the installed bundle. The relaunch marker checks the exact target
version when the app next starts, but does not record an artifact digest or
reserve the pending cache. A newer update can already be staged there. Byte
equality establishes duplication, not which path can be deleted.

Do not reclaim either file based on a size, digest or version match alone. A
cleanup would need a verified post-swap receipt for the same bundle and artifact,
plus coordination with the owner of the pending cache so a newer stage or retry
cannot use the file being removed. Preserve the differential baseline, blockmaps,
pending metadata and ShipIt state. A read-only diagnostic may report matching ZIPs,
but should not label those bytes safe to reclaim.

## Release environment

The existing `release-signing` environment supplies:

- `CSC_LINK` and `CSC_KEY_PASSWORD`: Developer ID Application signing identity.
- `APPLE_API_KEY_P8`, `APPLE_API_KEY_ID`, `APPLE_API_ISSUER`: notarization.
- `CLOUDFLARE_R2_ACCOUNT_ID`, `CLOUDFLARE_R2_ACCESS_KEY_ID`,
  `CLOUDFLARE_R2_SECRET_ACCESS_KEY`: bucket access secrets.
- `CLOUDFLARE_R2_BUCKET`, `CLOUDFLARE_R2_PUBLIC_URL`: repository/environment vars.

Publishing requires the Apple credentials. The `afterSign` hook owns `.app`
notarization (so electron-builder's second notarization path is disabled), and
`artifactBuildCompleted` (`scripts/notarize-dmg.mjs`) signs the outer `.dmg`
with `--timestamp`, notarizes and staples it, verifies `codesign`, `stapler`,
and `spctl -t open --context context:primary-signature`, and refreshes
`.dmg.blockmap` and feed hashes from the stapled bytes. The publish gate and
macOS smoke verify both the outer `.dmg` and the contained `.app`.
Recording the build refuses an update ZIP of 1 GiB (1,073,741,824 bytes) or
more: Squirrel.Mac before Electron 44.7, which v0.22.0 ships, reads the whole ZIP
into memory and crashes downloading one that size
([electron/electron#55089](https://github.com/electron/electron/issues/55089)).
The Darwin publish job waits for the arm64 build and its smoke, and serializes channel writes.

## Verification limits

Helper tests exercise the strategy, native-event ordering, feed validation,
conditional publication, and retention. They are not proof of a signed install
or actual app replacement.

Native macOS packaged-update drivers are part of the existing
[install/update family](https://github.com/NousResearch/hermes-agent/blob/main/tests/install/BUNDLED_UPDATES.md). The stable gate
requires signed-package transitions on both architectures. Each acceptance
claim needs a successful native run for the exact old/new package pair.
Workflow definitions and historical helper results do not establish acceptance
of the current head. See [PM audit status](pm-audit-status.md) for scoped receipts.
