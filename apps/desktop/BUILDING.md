# Building the Desktop Installers

Use the complete bundle builder for release artifacts. Ordinary `dist:*`
commands package the current desktop build; they do not stage a fresh runtime.

## Artifact and update ownership

| Target | Artifact | Update owner |
|---|---|---|
| Windows x64 / ARM64, sideload | Signed per-architecture MSIX packages, combined into a universal `.msixbundle`; `.appinstaller` descriptor | Windows App Installer |
| Windows x64 / ARM64, Store | Store-identity MSIX packages and a separate Store bundle | Microsoft Store |
| macOS ARM64 (Apple Silicon) | Signed, notarized `Hermes Agent.app` in DMG and ZIP artifacts | `electron-updater` with Squirrel.Mac |
| Linux x64 / ARM64 | AppImage (`x86_64` and `arm64`), built and install-smoked on canary tags and opt-in `--with linux` stable claims; the local builder (`scripts/build-bundle.sh`) builds them without the smoke | Canary and opt-in stable builds: `electron-updater` (`AppImageUpdater`) from `releases/linux/<channel>/<channel>-linux{,-arm64}.yml`, published only when both arches pass smoke (stable reconciled post-publication via `linux-evidence.json`). Local builds without a baked feed URL: external replacement |

The current MSIX manifest requires Windows 11 22H2 (`10.0.22621.0`) for both
sideload and Store builds (x64 and ARM64). The macOS bundle requires macOS 13
Ventura (`13.0`) or later on Apple Silicon (`arm64`; Electron 44 dropped macOS
11/12, and Intel macOS release bundles were dropped in `#148622`). The Linux
AppImage bundles enforce a glibc floor audited at build time: Ubuntu 22.04 /
Debian 12 (`glibc 2.35`) on `x86_64` (optional x86_64 CUDA/ROCm local inference
engines require `glibc 2.38`), and Ubuntu 24.04 / Debian 13 (`glibc 2.39`) on
`arm64`. On the first launch of each build, an AppImage run from its FUSE mount
unpacks its bundled `agent-payload` into
`$XDG_DATA_HOME/hermes/bundles/<version>-<commit>-<build time>/`
(`~/.local/share/hermes/bundles/` when `XDG_DATA_HOME` is unset), so CLI
symlinks and the background gateway survive after the AppImage exits. An
extracted AppImage (`--appimage-extract-and-run`, or a `--appimage-extract`
tree) makes no copy and runs the payload in place; `--appimage-extract-and-run`
deletes its temporary extraction when the app quits (unless `NO_CLEANUP` is
set), and the CLI links and gateway stop working with it.
The source-script support ranges (`install.ps1` / `install.sh`) are separate
from these package floors.
Windows desktop packaging uses MSIX, not NSIS or MSI.

`bundled` carries the local runtime. `store` carries the same runtime under
Partner Center's package identity. `light` is the default desktop download: the
app without an agent inside. It carries tools for remote agents that work on this computer
(`resources/device-tools`: Python, Node, uv, ripgrep, cua-driver, and Git on macOS
and Linux). Every canary and stable release builds and smoke-tests it for macOS, Windows and Linux
(`desktop-release-light.yml`). On stable, a red macOS or Windows one blocks the
release. For signed Light packages of a pushed commit, run
`python scripts/release.py --build-commit REV --with light --remote origin --publish`.

## Testing Hermes Light

Use `scripts/build-bundle.sh --variant light` on Linux or macOS from a clean
checkout. The underlying driver also supports Windows: run
`python scripts/bundles/desktop.py --commit=FULL_SHA --variant=light --clean`
from the repository root, substituting the full checked-out commit. These
commands package the commit, **not** uncommitted changes. For a working-tree
smoke test, run `HERMES_DESKTOP_VARIANT=light pnpm run pack` in `apps/desktop`
with the desktop dependencies installed. That produces an unpacked app, not a
release installer. It also needs `build/device-tools`, and on Windows
`build/portable-git.sfx`. `python scripts/bundles/desktop.py --variant=light
--commit=FULL_SHA --prepare-only` fetches both; packaging stops without them.

Check `resources/install-stamp.json` for `payload: light` and confirm that
`resources/agent-payload` is absent. Start with a fresh OS user or isolated
home and app data directory. Test these paths separately:

- **Sign in with Nous Portal** opens the system browser if needed. With no
  agents, open Portal and refresh the list manually. Signing in must not create
  an agent. With more than ten agents, filter the list and check that earlier
  selections survive. Connect and resume the first selected agent after restart.
- The welcome screen shows all three choices without expanding anything. Before
  signing in, choose **Connect to a self-hosted agent**. Test an unreachable
  gateway URL, correct it, then connect. Disconnect the last saved connection.
  Setup should return without starting a local gateway.
- **Run Hermes on this computer** opens the full Desktop download page. It does
  not install a runtime, change the Light build, or start an existing CLI.
- **Side by side:** launch Light and full Desktop in both orders under the same
  test user, without a user-data override. Both windows should stay responsive.
  Stable Light uses `HermesLight` for Electron state and the single-instance
  lock. It does not copy full Desktop's `Hermes` directory. This separation
  does not change the shared Hermes home or connection registry.

Light asks before an agent runs anything on this computer, as full Desktop
does: the first time an agent reaches for it, a card in the chat asks.
**Allow** is saved for that agent on that exact gateway; if the saved
connection later points somewhere else, Light asks again; **Don't allow**
stays. On a gateway with no saved connection nothing is saved: **Allow**
covers that chat. Released Light canaries up to `1.1.2` start **off** instead
and send `on_profiles`, so gateways must keep `device_bridge_allowlist`.

Light carries the tools a remote agent needs here (`scripts/bundles/light_tools.py`,
`electron/light-tools.ts`), at the versions PM pins: Python, Node, uv, ripgrep,
`cua-driver` and on macOS and Linux `portable-git`, and on Windows PM's Git, still
packed (374 MB unpacked, under `%LOCALAPPDATA%`). They are put outside the app when access is allowed, and Git also
when a plugin cannot be read without it. The first command waits for that. If it
fails or is cancelled, commands run with what the computer has, except on Windows
without Git Bash, where they are refused. Having the tools grants no access, and
they can be removed with access off. The computer's own working Python, Node, uv,
ripgrep and Git come first (`toolsPrelude` in `electron/user-device/executor.ts`).
On macOS and Linux, private or uncatalogued desktop plugins use the Git inside the
app where the computer has none that works.

Full Desktop gives agents on other machines the same tools, apart from cua-driver
and Git Bash, which it runs from its payload. `resources/device-tools` holds only
`toolkit.json`, which names the payload tools to copy, and on Linux the launchers
and libraries their copy needs. Before the first grant of a run, the app runs the
prelude's own check in a login shell; only when this computer, and the folders where
PM installs tools, lack one does it copy the set to `device-tools` in its data
folder. The local agent keeps using the payload.

On Linux two tools need libraries a stock Ubuntu lacks: Node needs libatomic, and
Git's https helper needs libcurl. Staging copies both from the build machine, so it
needs `libatomic1` and `libcurl4`.

To exercise the Linux unpacked build above, run this in `apps/desktop` with
an isolated test interpreter that can run the checkout's gateway:

```sh
HERMES_DESKTOP_VARIANT=light HERMES_E2E_REQUIRE_PACKAGED=1 \
  HERMES_E2E_PYTHON=/path/to/test/python xvfb-run -a pnpm exec playwright test \
  -c e2e/core/playwright.config.ts packaged-smoke.spec.ts --trace=off
```

The test connects through the setup form, persists the first chat on a
separate gateway, and checks that the client has no local backend or chat DB.
It then reopens the app with the gateway offline, clicks Retry, and checks that
the same chat resumes when the gateway returns, without opening History.

## Payload contents

The bundled payload contains:

- The release's source snapshot without `.git`.
- Pinned CPython and uv, plus a ready Python dependency tree.
- Node.js, npm, supported managed tools, and prebuilt TUI/dashboard assets.
- A manifest, tool facts, the installed feature list, and build provenance.
- Generated CLI launchers from the archived project's script declarations.

`pm/lock.json` owns managed-tool pins. `pyproject.toml` and `uv.lock` own Python
requirements. Native staging uses `--all-extras`, subject to platform markers,
minus the extras `[tool.hermes] opt-in-extras` names (installed only when the
user selects them). This is broader than the source installer's extra named `all`.

The backend runs from app resources. Launchers execute the store interpreter
with the source and dependency paths; they do not boot through a relocated
venv executable. Startup can create user-state records and CLI links.
Provider calls, model downloads, and optional integration setup can still use
the network.

Git is a platform exception: Windows stages Git for Windows with Bash, and the
local agent uses it. On macOS and Linux it uses the system's Git, so a Mac without
Command Line Tools can need them. The payload's `portable-git` there is only for
remote agents that work on this computer, and is never on the local agent's PATH.

User data remains outside the package. Optional additions use writable PM
storage and complete Python environment generations, not writes into the app.
See [Package management](../../apps/docs/content/en/reference/package-management.md).

## Python runtime contract

The PM bundle builder records interpreter and dependency paths in the payload
manifest. `scripts/write-build-stamp.mjs` copies that runtime contract into the
desktop stamp. The desktop build embeds the stamp in Electron.
`electron/payload-backend.ts` reads `runtime.sitePackages` from this stamp.
It does not select a Python version or search for dependency directories.

Staging does not prove native startup or package replacement. Those checks
use the [bundled-update acceptance suite](../../tests/install/BUNDLED_UPDATES.md).
Acceptance requires a native run with the actual signed release artifacts.

Packaged tool facts describe the final bytes, not only the staged archives.
Windows refreshes the tool digests after sanitization and batch signing.
The macOS custom signer retains the builder's entitlements and file selection.
It refreshes digests after child signatures and before the outer app signature.
Unsigned macOS builds refresh them at the end of `afterPack`.
Do not refresh facts in `afterSign`: that changes resources covered by the signature.

electron-builder copies the payload with builder-util, whose `walk()` drops
`.gitkeep` and `.DS_Store` files and whose `copyDir()` never creates empty
directories. The resource copy, the AppImage stage and the MSIX file map all
use them, and tool digests cover those files. `run-electron-builder.mjs`
therefore starts the builder with `scripts/patch-electron-builder-copy.mjs`,
which removes both omissions in memory. Before relocation, framework repair
and signing change anything, `afterPack` fails the pack unless the packaged
payload has the prepared payload's entries, types, file sizes and link targets.

## Local test build

To build the commit you have checked out, without a tag and without pushing:

```sh
scripts/build-bundle.sh            # macOS DMG/ZIP, Linux AppImage
```

```powershell
scripts\build-bundle.ps1           # Windows sideload MSIX
scripts\build-bundle.ps1 -Store    # Windows Store MSIX
```

The checkout must be clean, because the build packages `HEAD`. Both scripts pass
`--clean` to the driver. The driver removes the previous outputs only after it holds
the checkout lock, so a second run cannot delete a build that is still going. Output
goes to `apps/desktop/release/`.

The scripts do not sign or notarize. They remove `AZURE_SIGN_*` (Windows) and the
`CSC_*`/`APPLE_*` signing variables (macOS, Linux) from the build, and restore your
Windows shell afterward. macOS can still sign nested binaries when it finds a
Developer ID in your keychain.

`-Store` allocates a local claim tag `rc.<N>-vX.Y.Z` (N starts at 900) for the
next patch after the newest published stable tag, and deletes it when the
build ends. The tag is never pushed. Each architecture builds on its own host.
`-Store` prints the claim timestamp as `HERMES_RELEASE_EPOCH=<n>`. To combine the
x64 and arm64 Store packages, copy both `Store-*.msix` files into one
`apps/desktop/release`, then run this on that host:

```powershell
$env:HERMES_RELEASE_EPOCH = '<n from the build>'
node scripts/bundle-store-msixbundle.mjs --tag vX.Y.Z
```

Use the epoch from ONE claim for both architectures. The tag is already deleted, so
without the epoch the bundle step finds no release timestamp. On Windows, use a
short checkout path such as `C:\hsb`.

## Complete native build

From a clean checkout whose `HEAD` equals the release tag, run:

```sh
python scripts/bundles/desktop.py --tag=vX.Y.Z
```

Replace `vX.Y.Z` with an actual immutable tag. Stable tags must match the
version in `pyproject.toml`. Canary tags use the release script's tag grammar.
Start with host Python 3.11+ and Git. Use `python3` if that is your host's command.
Preparation asks PM for the pinned Python, Node, pnpm and private installer;
preinstalling a separate Node/pnpm/uv toolchain is not required. Native dependency
builds still need the platform's compiler, SDK and libraries. Windows ARM64 uses
the shared Visual Studio/Clang/Rust/static OpenSSL preparation provider, which
can require Administrator permissions for missing system components. macOS
requires its native developer tools. This is not a hermetic host SDK.

The builder:

1. Admits the clean source revision and prepares managed tools in isolated build state.
2. Prepares the locked JS workspace union, icon environment, Electron-native bindings,
   packaging utilities, and the application/independent PM environments when selected.
3. Compiles icons and the selected TUI, dashboard and desktop products.
4. Assembles the PM payload, places JS assets, relocates links, and generates launchers.
5. Consumes the prepared Electron archive and utilities to package the current OS.

Use `--variant store` with a stable tag on Windows, or `--variant light` for Hermes Light.
Arguments after `--` go to the prepared wrapper, which rejects overrides of
the admitted target, tools, output and configuration. `electron-builder.config.cjs`
is the sole packaging configuration. The wrapper disables automatic publishing;
the release workflow owns uploads and channel promotion.

`pm bundle --out DIR --ref REF` stages the native runtime only.
`scripts/bundles/stage.py` also builds the TUI, dashboard and Webapp unless the
TUI and dashboard products are supplied explicitly. Both generate launchers; neither creates an Electron installer.
The launcher stage checks the payload and records its relative launch paths.
The Electron build bakes these paths into its stamp. Desktop startup does not
inspect, create, or repair a PM payload. Non-bundled builds carry no placeholder payload.
See [shared bundle builds](../../docs/shared-bundle-builds.md) for Termux reuse.

### Prepare once, then build

CI and local builds share the same split interface:

```sh
python scripts/bundles/desktop.py --tag vX.Y.Z --variant bundled --prepare-only \
  --work "$PWD/.build/desktop-job" --cache "$PWD/.cache/desktop-inputs"
python scripts/bundles/desktop.py --prepared "$PWD/.build/desktop-job/prepared.json"
```

The displayed paths are the defaults. Use separate build-owned work/cache roots;
do not pre-create the work directory. `prepared.json` is published after every
provider succeeds and contains absolute paths for this job, not a portable cache.
After relocation or a source/lock/tool change, prepare again. Consumption rejects
missing or changed dependencies without repairing or downloading them. Stable
Windows builds can consume one preparation for `--variant bundled` and then
`--variant store`; light and commit preparations cannot switch to Store.

Release jobs restore candidates, prepare, save reusable inputs, and only then
build/sign. Job-local environments, credentials, products and signature results
are not dependency snapshot inputs. The signature cache retains its own lifetime.
Commit jobs request token-enforced read-only cache access; the conditional YAML
mode still needs GitHub acceptance (see the
[cache-policy caveat](../../docs/shared-bundle-builds.md#cache-ownership)). A
separate key or skipped save alone would not protect release caches. Archival remains an independent
prerequisite, and R2 upload credentials are not exposed to desktop preparation.

Strict consumption means no dependency acquisition, not offline signing.
Timestamp services, Azure signing, Apple notarization and publication remain
online operations. Validate unsigned packaging with dependency networking denied
on each target, then verify signed installers and launchers on their native hosts.

macOS packaging retains the caller's login `HOME` for keychain import and signing.
An explicit keychain path does not make Security.framework work under a scratch
home. Dependency preparation and product compilation still use the isolated home.
Hermes state and explicit dependency-cache paths remain build-owned during packaging.

## Commit-only builds

To preview a build for a pushed revision, run:

```sh
python scripts/release.py --build-commit REV --remote origin
```

The command fetches the remote and resolves `REV` to a full commit SHA.
It prints the dispatch command without changing local branches, tags, or releases.
Add `--publish` to dispatch that build. This flag does not publish a release
in commit-build mode.

Use repeatable `--bundle-env NAME=VALUE` options to bake non-secret runtime
defaults into the desktop app, for example:

```sh
python scripts/release.py --build-commit REV --remote fork --publish \
  --bundle-env HERMES_PREVIEW_FULL_CONNECTORS=1 \
  --bundle-env HERMES_DATA_DIR_SUFFIX=magic-test \
  --bundle-unset HERMES_HOME
```

These defaults run before Electron initializes its paths and are inherited by
local backend processes. Explicit runtime environment values win, including
empty values. Do not pass secrets: the values are visible in the workflow inputs
and packaged JavaScript. This option affects desktop bundles, not Termux.
The suffix is appended literally; include a leading hyphen if desired.
`--bundle-unset NAME` explicitly clears an inherited value at app launch, even
if the caller supplied it. Internally it sets the value to an empty string, not
an absent key. Clearing `HERMES_HOME` also disables the Windows registry fallback:
older installers saved that variable permanently, which otherwise takes priority
over the test suffix. It does not edit the registry or the existing install.
For full data-path isolation, also clear `HERMES_DESKTOP_USER_DATA_DIR` if that
machine uses an explicit Electron directory. Ordinary defaults still preserve
runtime overrides; `--bundle-env HERMES_HOME=` is a default, not a forced clear.

For local commit builds, `HERMES_BUNDLE_ENV_JSON` accepts a JSON object whose
string values are defaults and whose `null` values are explicit clears. For example,
`{"HERMES_HOME":null,"HERMES_DATA_DIR_SUFFIX":"magic-test"}`. Only
`HERMES_HOME`, `HERMES_DATA_DIR_SUFFIX`, `HERMES_DESKTOP_USER_DATA_DIR`,
`HERMES_SHARED_AUTH_DIR`, and `HERMES_PREVIEW_FULL_CONNECTORS` are accepted. Process-control variables such as `NODE_OPTIONS` and `PATH`
are rejected. These settings are not applied to the build runner itself.
Commit archive keys still use the SHA, so use a fresh commit for different
defaults: an existing artifact is never overwritten with different bytes.

The workflow must exist on the repository's default branch. Admission requires
a default-branch `workflow_dispatch` and repository write, maintain, or admin
permission for both the original actor and the actor who reruns it.
It rejects mixed tag, release-phase, channel-publication, and upgrade inputs.

Builder jobs check out the admitted SHA. Their artifacts and completion receipts
go to `releases/commit/FULL_SHA/`, separate from tag archives and update channels.
The run summary lists Windows sideload packages and their universal bundle, macOS DMG/ZIP
files, and the Termux package. Commit builds skip the Linux legs, which are listed
as skipped. Only receipt-listed artifacts that exist in storage get download
links. Missing receipts show the failed or incomplete leg.

Each commit build also writes a downloads page to
`releases/commit/<FULL_SHA>/index.html` on the R2 public origin; a tag run
writes its channel page instead (`releases/stable/index.html` or
`releases/canary/index.html`). Pages list only objects the build actually
staged, and a re-run of an older tag never replaces a newer channel page.
`release.py --build-commit` prints the commit page URL before dispatching.

Commit builds require the signing credentials used by their release legs.
They do not produce Store packages or submit to Partner Center. No GitHub
release, updater feed, or APT channel is changed.
An identical upload retry can succeed. Different bytes at an existing commit
object key fail rather than replace that object.

For a local native build, check out the exact SHA and run:

```sh
python scripts/bundles/desktop.py --commit=FULL_SHA --variant=bundled
```

The builder uses that commit's project version. Sideload MSIX versions append
`.0`. The shared MSIX version helper can derive Store versions from commit timestamps,
but this desktop preparation interface only admits Store packaging for stable tags.
Commit-built stamps disable automatic release-channel updates. Local command and transport tests do not
replace signed-package installation and update acceptance on each native host.

## Windows signing and App Installer

The signing jobs provide `AZURE_SIGN_ENDPOINT`, `AZURE_SIGN_ACCOUNT`,
`AZURE_SIGN_PROFILE`, `AZURE_SIGN_PUBLISHER`, and `AZURE_CLIENT_ID`, plus
Azure authentication. Do not pass publisher names through shell-split `-c`
arguments. Local unsigned builds are not release-acceptance artifacts.

The packaging hooks sanitize invalid PE certificate tables, then sign and
timestamp payload EXEs/DLLs. The product EXE receives its signature after
resource edits. `scripts/sign-msix.mjs` signs the sideload package envelope.
Store package envelopes remain unsigned for Partner Center to sign.

Unchanged payload files reuse verified signatures from
`${ELECTRON_BUILDER_CACHE}-payload-signatures`. The key binds input bytes,
Azure policy, signing tools, and timestamp policy. Filenames and release
versions do not determine identity. A hit must match executable content and
pass Authenticode publisher/timestamp checks. Invalid entries become misses.
The product EXE and package envelopes still receive fresh signatures.

The `before-build.mjs` hook generates MSIX extensions from payload launcher
names. One execution-alias extension carries the CLI aliases. The manifest
also registers the Copilot hardware-key provider. Its minimum Windows version
is part of the package contract.

The release job combines only matching sideload packages from both architectures.
Store packages never enter the sideload bundle. It publishes bundle bytes before
the channel descriptor at `releases/win32/CHANNEL/CHANNEL.appinstaller`.
Light uses `releases/win32/light/CHANNEL/`.

Windows records the descriptor source at installation. The app checks that
registered source through WinRT and distinguishes an unknown result from no
update. Apply downloads the descriptor before teardown, then opens the local
`.appinstaller` file. It does not require the disabled `ms-appinstaller:` protocol.
The app registers a detached relaunch waiter before handoff.

The build stamp declares `updateMechanism`: `app-installer` for sideload bundles,
`microsoft-store` for Store builds, `electron-updater` for macOS packages, and
`self` for source-built apps. Settings shows Microsoft Store for a Store build.
The runtime does not infer Store ownership from Electron flags or carry a
second Store boolean. A Light release, canary or stable, declares the same mechanism as
full Desktop on each platform. Light has no Python, so on Windows it asks PowerShell for the
registered source and reads that feed itself
(`electron/updater/light-app-installer.ts`). Any other Light build
declares `external`, because only releases publish a Light feed to check.

Store builds use `Windows.Services.Store.StoreContext` to check, download,
and request installation inside Hermes. The native consent UI attaches to the
current desktop window. Download finishes before backend shutdown; the existing
relaunch waiter is registered before the install request. Unknown checks,
cancellation and request failures do not count as successful updates. Native
acceptance requires a Store-acquired package or flight, not a sideloaded MSIX.

On Windows bundles, PM builds dependency generations on a verified writable
copy of the bundled Python in its user store. A venv's `Scripts\python.exe` is a
redirector outside the package. Windows refuses it (WinError 5) when it starts the
packaged interpreter, and uv runs that redirector during every lock, sync and
`pip check`. Hermes never runs a venv's own executables. The app and execution
aliases keep their signed bundled launchers, and children that need a
generation's packages start through `pm.environments.venv_command`: the bundled
Python with `-S` plus `pm/_venv_entry.py`, which attaches the generation's
site-packages. Processes started from the bundled Python keep package access to
the bundled git, rg and the PM worker. The new venv's generated console scripts
must not replace the launchers, and are kept off `PATH`.

Sideload stable versions are `X.Y.Z.0`. Canary revisions derive from elapsed
minutes after the stable baseline. The release script rejects ambiguous or
overflowing cuts. Store versions use `year.hour-of-year.second-of-hour.0` in UTC,
with the fourth component reserved for Microsoft. App semver and package
version are different facts. `scripts/msix-shared.mjs` owns these derivations.

## macOS signing and updates

`CSC_LINK` and `CSC_KEY_PASSWORD` supply the Developer ID identity.
The notarization hook accepts `APPLE_API_KEY`, `APPLE_API_KEY_ID`, and
`APPLE_API_ISSUER`, or a keychain profile. CI materializes the API key from
`APPLE_API_KEY_P8`.

The app and nested Mach-O binaries, including Chromium, must be signed before
notarization. The existing after-sign hook owns submission and stapling.
Publication checks signatures, the stapled ticket, and Gatekeeper assessment.
Unsigned local builds do not satisfy these gates.

Both DMG and ZIP artifacts are required by the release pipeline. The ZIP is
the update artifact, not an optional duplicate of the download DMG.
See [macOS bundle updates](../../docs/macos-bundle-updates.md) for feed validation
and native-event ordering.

### DMG detach diagnostics

The builder wrapper reports `[dmg-detach]` snapshots when dmgbuild cannot detach
its staging image. It runs `lsof` before the supplier retries or performs forced
cleanup. The snapshot identifies the mounted filesystem, backing image and
devices, then lists process names, PIDs, parent PIDs, users, descriptors and paths.

The queries use noninteractive `sudo` when available. Permission failures and
query timeouts are reported explicitly. Empty output does not prove that the
image has no holder. The shim does not stop processes or change detach results,
retry settings, signing or notarization. Explicit `CUSTOM_DMGBUILD_PATH`
overrides outside the prepared path are not an escape hatch for strict builds.
Prepared packaging supplies the admitted dmgbuild path to the diagnostics shim.
Changes to its preparation provider need native DMG/detach and
signing/notarization acceptance; a successful download is not native execution proof.

## Development, assets, and verification

Prepare and activate the [PM developer environment](../../apps/docs/content/en/reference/package-management.md#developer-workflow)
first. Use Bash `source ./activate` or PowerShell `. .\activate.ps1`, and keep a
separate development home. Activation supplies the toolchain, not `node_modules`.

From the repository root:

```sh
pnpm install --frozen-lockfile
pnpm --dir apps/desktop run dev
```

For an ordinary package of that desktop build, use the workspace's
`dist:win`, `dist:mac`, `dist:linux`, or `pack` command. Those commands do not
replace the complete tagged build described above.

Icons are generated from `assets/nous-girl-*.svg` and `assets/backgrounds/`.
`node scripts/generate-icons.mjs` renders them with the Hermes runtime Python
(`HERMES_PYTHON`, else `python` on PATH); Pillow and resvg-py are core
dependencies. Generated PNG/ICO/ICNS files are not source assets.

[Stable release admission](../../docs/stable-releases.md) requires the full
pipeline, not just successful packaging. Native signed-package update tests
live in the [existing install/update family](../../tests/install/BUNDLED_UPDATES.md).
A helper test or unpacked-app smoke is not proof of native install, update,
or automatic relaunch. Historical receipts and current unresolved gates are
separate in [PM audit status](../../docs/pm-audit-status.md).
