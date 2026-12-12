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

## Proof boundaries

The native drivers run only on disposable GitHub Actions hosts. They verify old installation identity/provenance, click the actual in-app Update control, and observe native package replacement plus automatic relaunch. The driver must not launch the new app or manually start the relaunch waiter as the pass signal. New process identity, payload provenance, version/commit, backend health, and preserved user/plugin state must all agree. Recordings and logs use the existing per-leg artifact/report conventions.

### Windows: an OLD without the gateway drain

The background gateway the app starts (`gateway ensure`) outlives the app and runs from inside the package, so Windows refuses the swap with `0x80073D02` while it runs. Since #168133 the app pauses that gateway before it quits for an update, and the relaunch waiter waits for it. The swap is performed by OLD's code, so a release without that drain (v1.0.0 to v1.0.2) cannot be fixed by NEW. Before pressing Update now, the Windows leg reads OLD's installed tree (`windows-old-gateway-stop.ps1`):

- If OLD has `hermes_cli/windows_package_update_gateways.py`, its gateway keeps running, so the leg exercises the real drain.
- Otherwise the leg does what those users are told to do: it runs `gateway stop` through OLD's own CLI app execution alias (the name a user types; the manifest's alias for the `hermes` launcher). Started by path from outside the package, the payload's Python is refused with Access is denied. The leg then continues the normal update and data checks. A non-zero exit fails the leg, and so does a stop still running after 2 minutes (the leg first logs the OLD package's processes and, if the CLI's Python is the one stuck, every thread's stack). The stop reads no console input. It runs after NEW has downloaded but before NEW is in the leg's feed: a CLI launched with NEW in the feed sits behind App Installer's blocking "Update Hermes Agent?" prompt and never starts (run 48937542108's recording).

The job log has a `::notice title=OLD gateway stopped before the update::` line when the stop runs, and `proof/old-gateway.json` records `hasDrain`, `stopped`, `exitCode` and `timedOut`, beside the stop's own `old-gateway-stop.out.log` / `.err.log`. Once the published stable release has the drain, the stop no longer runs.

## When an arm fails

Both drivers record the OLD app's own stdout and stderr (`old-app-output.log` on macOS, `proof/app-output.log` on Windows). When the macOS update phase fails, `update-evidence/` in its artifact holds what separates OLD crashing on quit, NEW crashing at launch and a swap that never ran: ShipIt's logs and a listing of its cache (from the sandbox and the runner's real home), crash reports written since the phase began, the installed bundle's version, stamp, signature and Gatekeeper verdict, the app's Hermes logs, matching processes and the unified log for ShipIt, the app and ReportCrash. The job log prints a summary of the same.

Unit tests of feed/manifest helpers use transport fixtures only. Passing them does not prove native signing, deployment, update, or relaunch. A green merge/typecheck does not establish those properties either. Each release acceptance claim needs a real native run and its parsed receipts.
