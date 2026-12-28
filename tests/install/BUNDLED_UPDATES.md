# Bundled application update acceptance

The `packaged-app -> open-app-update` arms belong to the existing Install & Update E2E workflow. They are not crossed with source-checkout update methods. Source-tag sampling remains unchanged.

## Input contract

Manual routes are `windows-bundled`, `macos-bundled`, and `bundled` (both). Supply `windows-bundle-manifest` and/or `macos-bundle-manifest` with an HTTPS URL. An explicitly selected bundle route without its manifest fails. An ordinary scheduled/source run without manifests reports no bundled coverage, not a passed update.

Each JSON manifest has `schema: 1`, `platform` (`windows` or `macos`), `arch` (`x64` or `arm64`), and `old`/`new` objects. Each object contains:

- `tag`: exact release tag.
- `version`: actual package version (Windows numeric quad; macOS app semver).
- `commit`: full commit SHA from the artifact's install stamp.
- `identity`: exact MSIX Identity Name or macOS CFBundleIdentifier.
- `artifact`: HTTPS `url` and lowercase `sha256` of the actual release package.
- Windows additionally requires `publisher` and `applicationId`.
- macOS additionally requires `teamId`, the signing TeamIdentifier.

Windows artifacts are signed universal `.msixbundle` files. macOS artifacts are signed application `.zip` files. Do not use bootstrap Setup.exe/DMG artifacts, development builds, repackaged placeholders, or unsigned stand-ins. Both artifacts must already exist. The candidate commit must equal the workflow checkout SHA. Identities and signing ownership must match; versions and commits must change. The macOS transition stays on one update channel.

On macOS, `bundle-inputs.mjs` validates the manifest and streams both downloads with SHA-256 verification. Local paths are added only after verification; mismatched partial downloads are removed. The test's temporary feed serves these real bytes through the normal production update protocol. No public channel is modified.

On Windows, `windows-bundled-helpers.mjs pin` admits the manifest without downloading a package. The OLD descriptor (served from the leg's loopback feed) points App Installer at the published HTTPS bundle, so it fetches only this architecture's package the way users do, and Windows enforces the bundle signature; the leg then checks installed identity, version, architecture and payload stamp. NEW downloads once in the background (`download --slot new`, ranged, retried, SHA-256 checked while streaming) while OLD installs and chats, and is served from the loopback feed. If the CDN install of OLD fails, the leg downloads the pinned OLD bytes and installs from the loopback feed instead.

## Early start (stable release)

`stable-release.yml` plans the Windows legs from the published baseline right after admit (`windows-baseline`), so each leg installs the published OLD `.msixbundle` and seeds its state while the builds run. The leg then waits for `transitions-win32`'s check run in the same workflow run to pass (polled every 20 s for as long as it is queued or running, until the leg's job clock leaves the 30 min the leg needs after NEW; a red or skipped planner fails the leg at once). A wait that runs out is not a test result: the leg annotates it `NEW packages not ready`, and `windows-packaged-wait` turns that into a blocking red with an infrastructure log (so the auto-waiver never excuses it and the sequencer's one infrastructure rerun reruns the leg). `windows-baseline` is an acceptance gate too, so a failed planner is reported as itself and reads the manifest that job staged at the URL `windows-baseline` named. That manifest has no digest pin, because nothing can hand a running job a later job's output. The leg still admits it only if its OLD equals the row it installed, its NEW commit is the tested commit, the publisher is the production one, and the version increases. NEW then downloads with its SHA-256 checked while OLD launches and chats, as on a leg that starts after the build.

### Not applicable: an OLD without the gateway drain

Before #168133 a packaged Windows app quits for an in-app update while the gateway `gateway ensure` started keeps running from inside the package, so Windows refuses the swap (`0x80073D02`). The swap runs OLD's code, so no NEW can fix it.

`windows-baseline` (`scripts/releases/stable.py` `windows_baseline`) therefore reads OLD's release tree before any runner installs OLD. If the tree has no `hermes_cli/windows_package_update_gateways.py` (v1.0.0 to v1.0.2):
- it plans no Windows leg and emits `baseline=not-applicable`;
- it logs `::notice title=Windows signed-package acceptance not applicable::skipped: OLD vX lacks the update drain (#168133); v1.0.0-v1.0.2 cannot update in-app while its gateway runs`, plus the same line in the job summary.

`windows-packaged` and `windows-packaged-wait` are then skipped, and the gate (`require_gate`, `NO_UPGRADE_ARM`) expects exactly that:
- **It never blocks publication.** A not-applicable arm passes only as `skipped`, only on the planner's own successful output. A run arm under a not-applicable planner blocks.
- **It never counts as a pass.** Auto-waive counts only legs that ran (`waiver.emptied`), so a skipped Windows leg never lets another Windows failure be waived.
- **The next release still gets its Windows smokes.** The leg starts running again once the published stable has the drain, so the release after the first drain-capable stable is the first one this leg upgrades from.

For users still on v1.0.0–v1.0.2, the advice proven live (run 48940779102, v1.0.0 → v1.0.2 x64) is: **if the update fails, end the Hermes gateway process (`python.exe`), then click Update in the "Update Hermes Agent?" App Installer window.** In that run the swap, the automatic relaunch, the leftover-process check, NEW health and data carry-over all passed. `hermes gateway stop` was not proven at that point: with the update pending, App Installer holds a CLI launch behind its own update window.

## Proof boundaries

The native drivers run only on disposable GitHub Actions hosts. They verify old installation identity/provenance, click the actual in-app Update control, and observe native package replacement plus automatic relaunch. The driver must not launch the new app or manually start the relaunch waiter as the pass signal. New process identity, payload provenance, version/commit, backend health, and preserved user/plugin state must all agree. Recordings and logs use the existing per-leg artifact/report conventions.

## When an arm fails

Both drivers record the OLD app's own stdout and stderr (`old-app-output.log` on macOS, `proof/app-output.log` on Windows). When the macOS update phase fails, `update-evidence/` in its artifact holds what separates OLD crashing on quit, NEW crashing at launch and a swap that never ran: ShipIt's logs and a listing of its cache (from the sandbox and the runner's real home), crash reports written since the phase began, the installed bundle's version, stamp, signature and Gatekeeper verdict, the app's Hermes logs, matching processes and the unified log for ShipIt, the app and ReportCrash. The job log prints a summary of the same.

Unit tests of feed/manifest helpers use transport fixtures only. Passing them does not prove native signing, deployment, update, or relaunch. A green merge/typecheck does not establish those properties either. Each release acceptance claim needs a real native run and its parsed receipts.
