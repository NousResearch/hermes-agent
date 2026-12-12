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

The background gateway the app starts (`gateway ensure`) outlives the app and runs from inside the package, so Windows refuses the swap with `0x80073D02` while it runs. Since #168133 the app pauses that gateway before it quits for an update, and the relaunch waiter waits for it. The swap is performed by OLD's code, so a release without that drain (v1.0.0 to v1.0.2) cannot be fixed by NEW. The user advice for those releases is: **"If the update fails, run `hermes gateway stop`, then click Install in the App Installer window."** The Windows leg does exactly that (`windows-old-gateway-stop.ps1`, driven from `windows-bundled-drive-update.ps1`):

- If OLD's installed tree has `hermes_cli/windows_package_update_gateways.py`, nothing is stopped, so the leg exercises the real drain.
- Otherwise the leg presses Update now as usual and waits, bounded, for OLD's app to quit. Stopping the gateway earlier does not hold: the open app starts a new one within a second.
- OLD's relaunch waiter (`update-relaunch-waiter.ps1`, the same in v1.0.0 and v1.0.2) has a short window. It polls for the app to exit every 500 ms, then tries the staged registration 5 times 1 s apart while it fails with `0x80073D02` (about 5 s). Then it opens the App Installer descriptor and waits up to 900 s for the version to change before it launches NEW.
- So the stop lands in the App Installer window's wait. The leg runs `hermes.exe gateway stop` through OLD's CLI app execution alias. A launch by path from outside the package is refused (`Access is denied`) or hangs. With NEW in the feed, App Installer can hold that launch behind its own "Open now / Finish updating" prompt. A CLI that has not finished in 60 s is given up: the leg logs a `::warning title=OLD gateway killed::`, stops the gateway `python.exe` running from OLD's package by PID and creation time, and closes the prompt that held the CLI.
- The leg then clicks Install/Update in the waiter's App Installer window. If the package had already changed (the waiter's own retries won), there is nothing to click.
- `::notice title=OLD update route::` names the stop path (`cli`, `kill` or `none`) and the route that completed (`appinstaller-install` or `waiter-retry`). `click.json` and `proof/old-gateway-stop.json` record the same.
- The leftover-process check stays as strict as before: after the swap, no process may run from OLD's package.

The live v1.0.0 → v1.0.2 x64 run (48940779102) completed through `kill` and `appinstaller-install`: the swap, the automatic relaunch, the leftover check, NEW health and data carry-over all passed. The CLI launch never started, because App Installer answered it with a second "Update Hermes Agent?" window. So what that run proved for users is: end the Hermes gateway process (`python.exe`), then click **Update** in the App Installer window. `hermes gateway stop` is not proven at that point.

Every leg's final chat launches NEW by path, because Playwright has to own the process to drive the chat (bf75bc25166). Before that launch the leg waits, bounded to 120 s and logged, until AppX deployments are idle (`windows-appx-settle.ps1`). Idle means no App Installer process, no AppXDeploymentServer event for 5 s, and App Installer's version unchanged across two reads. A launch refused with "Access is denied" is retried twice, after a settle and a 15 s, then 30 s backoff, with a `::warning title=NEW launch denied::` each time. In run 48940779102 the runner's pending App Installer self-update re-registered Microsoft.DesktopAppInstaller as soon as App Installer closed, and the launch 1 s later was denied. Any other launch failure fails the leg as before.

## When an arm fails

Both drivers record the OLD app's own stdout and stderr (`old-app-output.log` on macOS, `proof/app-output.log` on Windows). When the macOS update phase fails, `update-evidence/` in its artifact holds what separates OLD crashing on quit, NEW crashing at launch and a swap that never ran: ShipIt's logs and a listing of its cache (from the sandbox and the runner's real home), crash reports written since the phase began, the installed bundle's version, stamp, signature and Gatekeeper verdict, the app's Hermes logs, matching processes and the unified log for ShipIt, the app and ReportCrash. The job log prints a summary of the same.

Unit tests of feed/manifest helpers use transport fixtures only. Passing them does not prove native signing, deployment, update, or relaunch. A green merge/typecheck does not establish those properties either. Each release acceptance claim needs a real native run and its parsed receipts.
