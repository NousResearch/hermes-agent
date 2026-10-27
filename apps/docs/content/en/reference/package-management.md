---
title: "Package Management"
description: "PM tool pins, Python environments, optional dependencies, and installation ownership"
---

# Package management

`hermes pm` manages Hermes tool binaries and Python dependency environments.
It is not the application updater. Use the installation's
[update method](../getting-started/updating.md) to update Hermes itself.

## Pins, installed state, and runtime selection

Each file has a separate role:

| File | Role |
|---|---|
| `pm/lock.json` | Exact managed-tool versions, target-specific URLs, and SHA-256 hashes. |
| `pm/pyproject.toml` and `pm/uv.lock` | The dependency manager's independent Python requirements and locked resolution. |
| `pyproject.toml` and `uv.lock` | Python requirements, extras, platform markers, and the committed Python resolution. |
| Tool-store `facts.json` | Installed tool entries, their identities, environment exports, and realized-file digests. |
| Per-install `facts.json` | The selected Python environment, its input stamp, and enabled extras. |
| Payload `manifest.json` | Relative payload layout and the completed launch contract from the bundle builder. |
| `install-stamp.json` | Build provenance and the declared distribution/update owner. |

A lockfile entry does not prove that a package is installed. `hermes pm doctor`
compares the installed state with the lock and checks the realized bytes.
Startup uses a cheaper check. It does not query upstream versions on every launch.
For self-managed source installs, the pre-import launcher compares PM's recorded
successful dependency stamp with the current inputs. Missing or stale completion
state triggers a sync, then the same command restarts on the managed Python before
loading application dependencies. Failed syncs keep the previous selection and
retry on the next launch; no pending-update marker is required. Developer checkouts
and packaged installations retain their existing owner.

Historical updaters can still execute old Python code after replacing the source
tree. Compatibility entry points start a fresh child, wait for completion, and
return its exit status. The child bootstrap asks PM to provision required tools
and select the Python generation before application imports. Completion runs in
that interpreter with the update context and receipt. The parent does not clear
`sys.modules`, import the new application graph, or resume a pip fallback.

Current source updates hand the selected checkout to a fresh completion owner.
Its bootstrap Python disables site-package initialization before asking PM to
sync the recorded extras and enabled plugins. The selected Python then owns
frontend builds, agent/configuration maintenance, gateway restarts and runtime
verification. Git, already-current retries and ZIP fallback use this same path.
The original command keeps the update lock while waiting; a missing or failed
completion result cannot report success. Correlated PM failures remain in the
update receipt, and interrupted restarts retain their fleet obligation.
Dependency or build failures never retry through pip or a source re-download.
Use `hermes pm repair` for damaged dependency files. See the developer
[source completion ownership note](../developer-guide/source-update-completion.md).

## Source installs and packaged builds

Source installers provision the required tools plus Python. They select the
`all` Python extra. Named optional tools install when requested.

For a canonical source installation, Desktop checks and runs the published
installation launcher. PM owns its interpreter and dependency selection. Desktop
does not replace that command with a guessed `venv` path. Developer overrides
retain their selected interpreter.

Native desktop bundles stage the supported tool set and all target-compatible
Python extras before packaging. `--extra all` and `--all-extras` are not
synonyms. Platform markers still exclude dependencies that cannot run on a target.

The complete desktop builder composes PM with the Node/native packaging providers.
From a clean checkout at a release tag, `python scripts/bundles/desktop.py --tag vX.Y.Z`
prepares dependencies and builds the installer. Add `--prepare-only` to stop after
preparation; consume its job-local result with
`python scripts/bundles/desktop.py --prepared .build/desktop-job/prepared.json`.
`--work` and `--cache` select separate build-owned roots. Preparation, not the
caller, creates the work directory. A full commit SHA can replace the tag through
`--commit`; the checkout must match.

Preparation uses isolated PM state, pinned tools, fresh path-bound Python
environments, the complete JS workspace union, native bindings and packaging
utilities. Reusable dependency caches are not live installations or portable
virtual environments. The prepared result binds the source, target and paths;
missing or changed inputs fail consumption rather than trigger a download.
Reprepare after a move or input change. Signing and notarization can still use
the network. See the
[desktop build guide](https://github.com/NousResearch/hermes-agent/blob/main/apps/desktop/BUILDING.md)
for native compiler requirements and release verification limits.

A packaged application's base payload is immutable. Hermes runs its backend
from that payload, rather than copying a source checkout on first launch.
The bundle builder checks its files and writes the launch paths into the desktop
build stamp. Electron uses those paths without probing or repairing the payload.
Additional pinned tools can use the writable tool store. Python additions use
a complete writable environment outside the signed package. Its first generation
retains the shipped extras along with the new requirements. Later generations
use the recorded extra selection as their baseline.

An in-app update installs a new payload with no environment of its own. On its
first launch, when an enabled plugin declares `python_dependencies` the shipped
environment cannot satisfy, startup syncs those plugin dependencies
automatically, with a bounded number of retries. With
`security.allow_lazy_installs: false`, that automatic sync is refused; run
`hermes pm repair` to build the environment explicitly.

Termux uses a separate bionic build and a sealed APT package. Docker bakes its
runtime into the image and disables on-demand dependency installation. Nix
provides its runtime through derivations. See the
[Termux](../getting-started/termux.md), [Docker](../user-guide/docker.md), and
[Nix](../getting-started/nix-setup.md) guides for their limits.

## Writable state

The platform default data root is `~/.hermes` on POSIX and
`%LOCALAPPDATA%\hermes` on Windows. `HERMES_HOME` and agents can change
which data root a process uses.

| State | Default location |
|---|---|
| Shared writable tool entries | `tools/` under the resolved default Hermes root. |
| Resumable downloads | `cache/partials/` under that root, not inside a signed payload. |
| Per-install selection and journal | `installs/INSTALL_KEY/` under the dependency-state root. |
| Python generations | `installs/INSTALL_KEY/environments/`. |
| PM runtime generations | `installs/INSTALL_KEY/pm-runtime/generations/`. |
| Generation leases | `installs/INSTALL_KEY/leases/environments/GENERATION/` and `leases/pm-runtime/GENERATION/`. |
| Install and runtime-preparation locks | `installs/INSTALL_KEY/locks/`. |
| Sync and update receipts | `logs/update_receipts/` under the active home. |

The install key derives from the canonical source or payload-repository path.
Separate checkouts therefore have separate Python selections. Agents that
share an installation can contribute dependencies to the same environment.
Their configuration and credentials remain agent-scoped.

Do not edit facts or generation paths manually. Launchers resolve the selected
environment before third-party imports. Processes retain their existing imports
until they restart. Garbage collection preserves selected generations and
lease-managed generations with live readers.

A launch writes its leases and locks beside the generations, never inside
them. A sandbox (Landlock, a rootless container mount, systemd
`ReadOnlyPaths=`) can therefore keep `environments/` and
`pm-runtime/generations/` read-only and grant write access to
`installs/INSTALL_KEY/leases/` and `installs/INSTALL_KEY/locks/` alone. Those
two paths do not change between builds, so the policy needs no new exception
after an update. Both directories exist after the first launch on a writable
install. Processes started on an earlier release keep leasing inside each
generation (`.leases/`) and locking `installs/INSTALL_KEY/.install.lock` and
`pm-runtime/.prepare.lock` until they exit. Garbage collection honours a lease
in either place, and installers also lock the old files whenever they can open
them.

Downloads share a lock per partial URL. A failed or paused transfer cannot
publish a partial destination, and garbage collection cannot delete a live
transfer's files. Resume reuses ranges only when their recorded length,
validator, and optional hash still match. Without a strong ETag or pinned
hash, an interrupted transfer restarts instead of mixing different versions.
The small `.locks/` files remain after completion so waiting processes use
the same lock.

## Optional Python dependencies and plugins

A built-in feature requests a project extra through `pm.ensure_import`.
Directory plugins declare Python requirements in `pyproject.toml`. Without an
authored project file, PM combines the legacy `pip_dependencies` and
`python_dependencies` lists from `plugin.yaml` or `plugin.yml`. An old
PM-generated project file does not override those lists. Consent, dependency
membership, and currency checks use the same declaration reader.

PM prepares core requirements, enabled extras, and enabled plugin requirements
together. It seeds resolution from the existing lock. Compatible transitive
versions can change, but declared constraints and exact pins remain binding.
Core's lock still takes precedence over that seed: when core's `uv.lock` moves a
package past both the previous environment's pin and the core lock that
environment was built from (a security release of a transitive, say), the
package moves to core's version for the installing interpreter's fork
(`uv lock -P name==version`), and a plugin that cannot accept it is disabled by
an update like any other plugin that no longer builds. Pins core did not move,
packages core's lock does not pin, and conflicts between plugins keep the
incumbent environment's versions.
An environment built before PM recorded core's lock beside its seed (no
`core-uv.lock`) cannot tell a core bump from a plugin's upper bound holding a
package below core's pin. When such an upgrade conflicts, PM retries once with
core's versions as ceilings (`name<=version`), so the package moves as far as
the plugins allow. The new environment records core's lock, so later updates
apply core's exact versions again; an upgrade that resolves, or a seed that
already has the record, never takes the fallback.
Each candidate gets a fresh workspace with explicit source, lock seed, and
prepared environment inputs. Plugin snapshots keep a plugin's runtime dependencies
and the optional extras this install selects (or the plugin's own requirements name);
its `dependency-groups`, legacy uv development dependencies and unselected extras
(`dev`, `test`) are left out, together with the `tool.uv.sources` entries scoped to
them, because PM never installs them yet uv would still
resolve them against core's pins. The original plugin metadata and core development
pins are unchanged; genuine runtime conflicts still refuse admission. A plugin with no
build backend gets a unique `hermes-plugin-…` name in its snapshot, and its references to
its own extras (`myplugin[runtime]`) are renamed with it. Hermes itself always comes from
the checkout: a plugin requirement naming `hermes-agent` (a runtime dependency in
`pyproject.toml` or `plugin.yaml`, or an extra this install selects, such as
`hermes-agent[web]>=0.20`) is satisfied by it, whatever its version specifier says. PM
therefore checks that specifier itself against the running Hermes version (the one
`requires_hermes` reads), with standard PEP 440 comparison and the requirement's environment
marker; a requirement in an unselected extra or one whose marker is false on this machine is
not checked, and with no known version (`unknown`) nothing is. A plugin that excludes the
running version is treated like one whose `requires_hermes` does: enabling or installing it is
refused, and one already enabled is left out of the environment and skipped at load, with its
config untouched, until Hermes reaches a version it accepts. The two checks compare differently:
`requires_hermes` compares only `major.minor.patch` (pre/post-release suffixes are dropped, and a
clause it cannot parse passes), while a `hermes-agent` requirement is compared as any Python
requirement would be (`>=0.27.0.post1` excludes 0.27.0). Either one can keep a plugin out.
The generated workspace and extended lock remain
outside shipped source. The workspace is solved only for the platform and
architecture of the interpreter it installs into, so a plugin dependency with no
wheels for another platform (onnxruntime or torch on Android) does not block it;
the shipped lock keeps its full platform coverage. Repair copies the recorded workspace and lock, including
plugin build inputs, rather than resolving against edited live manifests.

Plugin enablement and staged code updates are submitted as data to the isolated
PM worker. Under the installation lock, it discovers the proposed dependency
union, validates the candidate, and publishes configuration or plugin files and
metadata with the environment selection. It rejects inputs changed during
preparation. A durable journal permits recovery before application imports,
including code-only updates that do not require a new environment.
The default-plugins pass that installs a plugin into every agent sends all of
its requests to one PM worker, one at a time; each request still carries its
own agent's environment and is validated and published alone.

Plugin selection changes, including pack enables, use the same admission
transaction. PM reads the latest selection under its shared lock before applying
each change. A failed candidate does not replace the selected environment or
silently disable other plugins. If preparation succeeds, a running Hermes process
can still require a restart to activate the new environment.

Ordinary Hermes application updates preserve user plugin directories. Explicit
plugin updates can change the selected plugin's files. A wrapper with no Python
dependency declaration does not join the shared environment. Its external
sidecar remains separately owned. See the
[Python dependencies](../developer-guide/plugins/index.md#python-dependencies) section of the plugin guide.

The first PM generation that replaces a pre-PM `venv/` or `.venv` also carries
the extras that venv held (Matrix, FAL, ...), so features that worked keep
working. Those extras are carried, not requested: if one no longer builds (a
native package whose compiler or CMake is
missing), the update installs everything else, prints which extra it left out,
and records that beside the install's dependency state, so a later scan of the
old venv does not carry it again. `hermes pm install --extra NAME` adds it back
once the build is fixed. A carried extra that fails only for the moment (a
download or a missing tool) is never dropped: the update fails before it
publishes anything, so the next update scans the old venv again and retries
it. An extra you request yourself still fails the install when it cannot build.
Only a venv that holds Hermes and that PM did not build counts as the old
install. Every environment PM builds carries `hermes-pm-built = true` in its
`pyvenv.cfg`, on any interpreter (`pm.build_env --python` included); one built
before that key existed runs PM's own Python (its `pyvenv.cfg` `home` is in
PM's tool store). Neither is ever carried, and neither is an empty `uv venv`. Any other in-tree `venv/` or `.venv/` with Hermes
installed is read, a developer venv built by hand with `uv` included.

### Lazy-install policy

`security.allow_lazy_installs` controls on-demand installation. Already installed
dependencies remain usable when this setting is false.

```bash
hermes config set security.allow_lazy_installs false
```

Explicit install commands are distinct from on-demand installation. However,
a bundle's frozen feature list still restricts requested Python extra names
when lazy installs are disabled. Explicit plugin admission is a separate
operation, not an on-demand feature request. Do not treat this setting as a
sandbox or a blanket prohibition on manual package installation.
Docker additionally sets the internal lazy-install disable flag in the image.

PM is a dependency manager, not a sandbox for plugin code. Installing a plugin
requires trust in that plugin and its dependencies.

## Optional security tools

PM owns the pinned `bws` and `iron-proxy` packages in
`pm/security_packages.py`. Their versions, artifact URLs, and SHA-256 hashes
come from `pm/lock.json`. Downloads and publication use the shared tool store,
not private installers under `$HERMES_HOME/bin`.

For iron-proxy, PM also acquires pinned signature files and checks that the
release checksums cover the pinned archive. Package staging calls the
integration's signature checker. The GPG check remains conditional on an
available executable. Locked provenance files must still be available and
match their hashes. An explicit signature rejection aborts installation.
External executables remain outside PM's hash and signature guarantees.

`bws` and iron-proxy honor an executable on `PATH` before checking PM selection.
Lazy installation obeys PM policy. Explicit install commands check
and repair managed entries, including requests with `--force`.

## Developer workflow [#developer-workflow]

Activation asks PM to prepare or sync the toolchain for a source checkout, then
makes it available in the shell. It does not select your editor's Python
interpreter or redirect an installed desktop app to this checkout.

### Prepare a checkout

Use an ordinary terminal outside the packaged Hermes app. Leave any existing
Python virtual environment first. On Windows, use native PowerShell with Git.
On ARM64, PM prepares Visual Studio C++ tools, Clang, native Rust, and static
OpenSSL development libraries before every dependency build from a checkout:
setup, `activate.ps1`, `install.ps1`, `hermes update`, and repair alike. It
reuses existing installations and installs missing prerequisites. Missing
Visual Studio components need administrator rights: an interactive install
asks through a UAC prompt, while CI, ssh and scheduled runs need an
Administrator PowerShell. OpenSSL uses
vcpkg's `arm64-windows-static-md` triplet. A damaged shared installation
produces a repair error, not automatic deletion. Compiler and OpenSSL
environment variables apply only to PM's dependency build, never to your shell.

Other platforms still require the native compiler tools and libraries needed
by dependencies without compatible wheels.

For the pinned macOS Python, PM defaults `AR` to `/usr/bin/ar`: the distributed
interpreter's sysconfig still points at its supplier's temporary LLVM directory.
This applies to source and bundle builds alike. Explicit `AR` and `CC` values
remain authoritative; PM does not change the toolchain of a caller-supplied
interpreter such as Nix Python. No `CC` default is needed for the current pin.

The pinned Linux Python records `clang`/`clang++` as `CC`/`CXX` and the same
temporary `llvm-ar` as `AR`. When a recorded compiler is not on `PATH` but its
GCC equivalent is (`gcc`/`g++`, as on stock Debian, Ubuntu and WSL), PM points
`CC`/`CXX` and the matching `LDSHARED`/`LDCXXSHARED` at it, keeping flags such
as `-pthread`, and defaults `AR` to the host's `ar`. A `CC`, `CXX`, `LDSHARED`,
`LDCXXSHARED` or `AR` you set yourself wins. With no compiler at all, a source
build fails with a hint to install one (`sudo apt install build-essential`).

Clone the repository and select your branch before preparing dependencies:

```bash
git clone https://github.com/NousResearch/hermes-agent.git
cd hermes-agent
```

For isolated development, select a separate data home before the first PM
command. Keep the same values when returning to this checkout.

Bash, from the repository root:

```bash
export HERMES_HOME="$HOME/hermes-dev-data"
export HERMES_RUNTIME_DIR="$HERMES_HOME/tools"
source ./activate
```

PowerShell, from the repository root:

```powershell
$env:HERMES_HOME = Join-Path $HOME 'hermes-dev-data'
$env:HERMES_RUNTIME_DIR = Join-Path $env:HERMES_HOME 'tools'
. .\activate.ps1
```

`HERMES_RUNTIME_DIR` in these examples is a process-local development override.
It makes the bootstrap and PM use the same writable store. Do not persist a
path into an installed MSIX or macOS bundle. Activation runs the setup script's
runtime-only path to provision tools and sync the `all` Python extra. It does
not select `dev` or install JS workspaces. It maintains installation-local
commands and repairs existing owned PATH wrappers, but does not create new PATH
conveniences or load application configuration. It also skips setup's user-facing
installation work: shell configuration, `.env`, and bundled skills.
Run the setup script separately if you want that full installation workflow.

Before Python exists, the shell bootstrap acquires the pinned interpreter.
Once Python can run, it hands dependency work to PM. PM's private engine
prepares its small, locked runtime before resolving application dependencies.
Its project is independent of the application workspace: a broken application
dependency must not prevent the dependency manager from starting.

uv is a private PM implementation detail. Application code, setup flows, and
build callers request Python operations, not uv executables or command arguments.
Do not mutate a Hermes environment with raw pip or uv commands.

PM's runtime contains `ruamel.yaml`, `packaging`, `tomli-w`, and `truststore`, not the application
dependency tree. CLI commands and application-requested installs and repairs run
there. Read-only path and installed-tool lookups remain local. A file-backed
source launch answers its environment currency check in-process, importing the
checker from the committed application environment it is about to activate.
On a non-file config backend, or when that environment cannot answer, the
launch's pre-activation check (the one that drives repair) and the public
`pm.venv_is_current` use a ready PM worker; the later startup diagnostic in
`check_runtime` still checks in-process when it has no verdict to reuse, as
before. PM never adds its dependencies to an
already-running agent's imports. First-party YAML
readers and writers use ruamel; third-party packages can still require PyYAML in
the application environment. Failure receipts remain stdlib-only.

PM's CLI and worker activate `truststore` before importing their HTTPS clients.
This uses the platform certificate store even when bootstrap Python's compiled-in
OpenSSL paths do not locate it. No application dependencies or certificate-path
override are required. After the first install, PM rebuilds its small environment
against the managed Python on the next invocation; subsequent invocations reuse it.

`pm.venv_is_current()` checks through an existing PM worker, even when lazy
installs are disabled. It never bootstraps PM for a probe. If the manager
runtime is unavailable, it returns false without downloading tools or
dependencies. Run an explicit `hermes pm install` to prepare PM first.

Native bundles and Docker images stage this same PM lock through the shared
runtime builder. Termux supplies its verified offline wheelhouse to that
builder. Nix builds the PM lock as a separate derivation. Packaged workers use
only their recorded PM dependency directory, never the application's libraries.

### Activate an existing installation

In each new shell, restore your development-home values and enter the checkout.
Then activate it; there is no separate setup command to remember:

| Shell | Enter | Leave |
|---|---|---|
| Bash | `source ./activate` | `deactivate` |
| fish | `source ./activate.fish` | `deactivate` |
| PowerShell | `. .\activate.ps1` | `deactivate` |

The leading dot and space in PowerShell are required. Executing
`.\activate.ps1` without dot-sourcing does not provide the same session scope.
`activate` uses Bash syntax. Use Bash for this recipe rather than `sh`, or
assuming that a Zsh startup file has Bash semantics; fish has its own
`activate.fish`, which behaves the same.

Each activation invokes PM's install/sync path and trusts the recorded tool
digest instead of re-hashing every entry. PM still installs a missing tool and
rebuilds a stale dependency generation; a deliberate install keeps the byte
check. Run `python -m pm.cli install` or `hermes update` to re-check realized
bytes. A setup failure returns an error before changing the activated shell
environment, including when re-sourcing an already active environment.

After sync, activation prepends installed PM tools to `PATH` and sets
`PYTHONPATH` to this checkout and its selected dependency tree. It also
defines `hermes` as a shell function for this worktree. The function runs
this checkout's CLI and hides the installed command, including an MSIX alias.
It runs only while the shell is inside this worktree and refuses outside it,
so a sibling worktree does not inherit the command. The prompt gains a prefix
naming the branch, and drops it outside the tree. It does not
change an OS-wide PATH or install a conventional venv prompt.
Start in a clean shell rather than nesting this inside another venv.
`deactivate` restores the environment values captured by the activation script,
and removes the function and the prompt prefix.
It does not uninstall packages or stop processes that you started.

To run one command or script in that environment without activating a shell,
prefix it with `scripts/run-in-hermes-env`. It applies the same environment to
that command only, syncing first when there is none to inherit or the inherited
one is stale, and leaves your shell untouched. `scripts/run_tests.sh` re-runs
itself this way, and the repo's Python scripts hand themselves to it from their
shebang.

```bash
scripts/run-in-hermes-env python scripts/release.py --help
```

Verify the interpreter and source before doing work:

```bash
python -c "import sys, pm; print(sys.executable); print(pm.__file__)"
python -c "import httpx; print(httpx.__file__)"
node --version
pnpm --version
hermes --version
```

`python` must resolve to the PM store interpreter. `pm.__file__` must point
into this checkout. Dependencies come from the selected environment, which can
live outside the repository. A missing import means setup or selection needs
attention, even if `source ./activate` itself returned successfully.

### Work on this source tree

`hermes` is this worktree's CLI while the shell is inside it. Outside the
worktree the function refuses, so it cannot run another checkout's tree or
fall through to an installed command:

```bash
hermes setup
hermes
hermes --tui
python -m pm.cli status
```

These commands use the selected development home. A source-file edit is visible
to the next process. Restart the affected CLI, gateway, or backend after edits.
Reinstalling every dependency is unnecessary for a Python-only source change.

For the JavaScript workspaces, run `pnpm install --frozen-lockfile` once at the
repository root, then run the relevant workspace command. For example:

```bash
pnpm --dir ui-tui run build
pnpm --dir apps/desktop run dev
```

`just` lists these developer commands as recipes (`just js-install`, `just desktop`,
`just tui`, `just check`, `just test <paths>`); each recipe calls the command shown
here. See [Developer commands](../developer-guide/contributing.md#developer-commands).

Activation provides the pnpm version `pm/lock.json` pins. An install that runs
lifecycle scripts refuses any other pnpm, a direct or filtered `pnpm install`
included: the root `preinstall` script requires the `pm/lock.json` pnpm and refuses
`npm install`, and pnpm 10 and 11 also refuse the root `engines.pnpm` range (`^12`;
pnpm 12 does not compare `engines.pnpm` with itself). pnpm 12 runs no root
`preinstall` under `--ignore-scripts`, `--lockfile-only` (install, add, remove and
update) or `pnpm fetch`, so another pnpm 12 passes those. The backstop for a
lockfile written that way is CI: every change to `pnpm-lock.yaml` runs the JS checks,
which install it with the pinned pnpm under `--frozen-lockfile` (with
`--lockfile-only` when the installed tree is cached). That proves the lockfile matches
the manifests and the release-age policy, not which pnpm wrote it. The preinstall
reads the user agent pnpm reports, so a `pnpm_config_user_agent` override is
refused unless it names the pinned version.

In the repository root and the JS workspace folders, npm refuses every command that
installs or resolves dependencies (`npm install` with or without `--ignore-scripts`,
`--package-lock-only` or `--force`, `npm ci`, `update`, `dedupe`, `uninstall`,
`link`): each of these folders has an `.npmrc` with `engine-strict=true`, and its
`package.json` declares an `engines.npm` that no npm satisfies. `npm rebuild` and
`npm pkg set` are not refused. An explicit `--engine-strict=false` overrides the
refusal.

`npx`, `npm exec` and `npm run` keep working, so MCP servers and tools still start.
But `engine-strict` applies anywhere in the checkout: in these folders, and through
the root `.npmrc` in every folder without a `package.json` of its own (`agent/`,
`tools/`, the Docker image's `/opt/hermes`). There `npx` refuses to install a package
when it or any non-optional dependency it pulls in declares `engines` the current Node
or npm does not satisfy, where it would only warn outside the checkout.

The website is a separate npm project: `npm ci --prefix website`, then
`npm run build:fast --prefix website` (`just docs-install`, `just docs-build`). PM activation supplies tools, not these
`node_modules` directories or built assets. Native desktop builds have additional
requirements in the [desktop build guide](https://github.com/NousResearch/hermes-agent/blob/main/apps/desktop/BUILDING.md).

### Refresh dependencies without changing branches

After a branch or lockfile change, source the activation script again to sync
and select the new dependencies (`source ./activate` in Bash or
`. .\activate.ps1` in PowerShell). To sync without activating a shell:

```bash
python -m pm.cli install
```

After a standalone sync, reactivate the environment. Restart affected processes.
Use `python -m pm.cli doctor` for tool diagnostics and `python -m pm.cli status`
for the latest sync receipt. Do not run `hermes update` just to refresh a
feature branch: it is an application update and can change the source branch.

Managed tool names and Python extra names are different interfaces:

```bash
python -m pm.cli install chromium
python -c "from pm import sync_venv; sync_venv(['anthropic'], explicit=True)"
```

The first command installs a tool. The second adds a declared runtime extra
to this installation's existing Python selection. Extras accumulate through PM
sync. The `dev` and `test` dependency groups belong only to the separate test
environment, not the selected application venv. After changing extras, reactivate
before starting another Python process.

### Syncing after you edit pyproject.toml

1. Edit `pyproject.toml`. Pin every dependency as the
   [Dependency Pinning Policy](https://github.com/NousResearch/hermes-agent/blob/main/pm/AGENTS.md#dependency-pinning-policy)
   requires. Express platform limits with PEP 508 markers, or gate a whole
   extra in `[tool.hermes.extras-platforms]`.
2. Relock:

   ```bash
   hermes pm lock
   ```

   This re-resolves `uv.lock` from `pyproject.toml` with the same settings CI
   checks, including the 3-day `exclude-newer` release-age check. It changes no
   environment. When the lock is already current, it says so and writes
   nothing. (`hermes pm lock --bump NAME VERSION` is a different operation: it
   pins a managed tool in `pm/lock.json` and does not touch `uv.lock`.)
3. Source the activation script again (`source ./activate`, or
   `. .\activate.ps1` in PowerShell) to sync the application venv and the test
   interpreter to the new lock. Activation covers `[all]`. If you added an
   opt-in extra outside `[all]`, `hermes pm lock` prints the command that also
   puts it in the test interpreter, for example
   `source ./activate --test-extras all,NAME`.
4. Commit `pyproject.toml` and `uv.lock` together.

For JS dependencies, update the owning package manifest and lock. Do not edit
PM facts or generated workspaces, and do not install packages directly into a
selected generation.

### Test and editor environments

`source ./activate` (or `. .\activate.ps1` in PowerShell) and both direct
`setup-hermes` scripts prepare an isolated test interpreter from the locked
`dev` and `test` dependency groups. `scripts/run_tests.sh` uses that interpreter,
re-activating if the checkout or its dependency inputs changed. The application
venv, installers, and bundles select neither group. The developer default
covers `[all]`; to change test coverage, pass `--test-extras=anthropic` to POSIX
activation or `-TestExtras anthropic` to PowerShell;
those arguments select runtime extras *in the test interpreter only*.

In an isolated environment where activation is unavailable (for example, a Nix
dev shell), a caller can explicitly supply `HERMES_PYTHON` with pytest, or build
an independent disposable environment:

```bash
python -m pm.build_env --source . --out .venv --group dev --group test
```

The output must not exist. To regenerate it, stop its processes and intentionally
remove only that disposable environment first. The runner never selects this
fresh build on its own, and `HERMES_PYTHON` is honored only in an unactivated
shell: an activated one keeps using the managed test environment above. Run the
supported `deactivate` first, or use a terminal not started from an activated
shell (a nested shell or editor launched from one inherits the activation but
not `deactivate`), rather than hand-editing activation's exports. Then select
the interpreter explicitly:

- POSIX: `export HERMES_PYTHON="$PWD/.venv/bin/python"`
- PowerShell: `$env:HERMES_PYTHON = "$PWD\.venv\Scripts\python.exe"`

Run `scripts/run_tests.sh` (through Bash on Windows). It prints
`▶ not activated — using HERMES_PYTHON: …` when the override applies; without
that line it ran under the managed environment. The test dependency group
includes native launcher tests and never enters a packaged runtime.

For editor debugging, select that independent interpreter, set the working
directory to this checkout, and launch `hermes` as the script. Keep its
`HERMES_HOME` separate from production. Terminal activation does not configure
an editor that was already running. Do not point an editor at a transient PM
generation or a signed application's Python executable.

### Python operation interfaces

Use the public `pm` module for Python dependency work:

| Operation | Ownership |
|---|---|
| `pm.sync_venv(extras, explicit=True)` | Prepare and select the complete application dependency union, including enabled plugins. |
| `pm.sync_venv(repair=True, explicit=True)` | Replay the recorded dependency set in a new application generation. |
| `pm.build_environment(source=..., out=..., explicit=True)` | Build and validate a fresh caller-owned output. No plugin discovery or application selection. |
| `pm.lock_project(source, explicit=True)` | Refresh an explicit project's lock without selecting an environment. |
| `pm.ensure_environment(name, requirements, explicit=True)` | Prepare and select an isolated dependency generation. Return its Python path. |
| `pm.ensure_project_environment(name, project, extras=..., explicit=True)` | Prepare and select an isolated generation of a project's locked dependencies, without installing the project. Return its Python path. |
| `pm.ensure_python_tool(name, requirements, executable, explicit=True)` | Prepare an isolated tool and return its executable path. |
| `pm.environment_python(name)` / `pm.python_tool(name, executable)` | Read selected paths without installing anything. |
| `pm.venv_is_current()` | Ask a ready PM worker whether application dependencies are current. Return false if the manager runtime is unavailable. |

`pm.stage_manager_runtime(...)` is the bootstrap exception. It stages PM's own
locked runtime through the direct private engine because that runtime cannot
build itself through its worker. It does not expose uv to the caller.

`pm.build_env` is the command-line interface for explicit builds and lock work.
Run `python -m pm.build_env --help` for its supported options. By default, project
builds use the committed lock. `--resolve` resolves before building. `--python`
selects an explicit build interpreter. `--sealed` removes build-time `.pth`
references. `--offline` and `--cache` control dependency acquisition.

For application environment builds, PM must already be able to start in the
invoking Python. These builds are not an interpreter bootstrap. They do not modify a running application's
imports or replace its selected environment. Nix's declarative uv2nix builds
remain Nix-owned: `nix develop` still builds its dependencies with uv2nix, then
re-homes that venv onto the interpreter `pm/lock.json` pins (uv2nix cannot build
against a tarball interpreter). The shell's uv, node, npm, ripgrep and ffmpeg are
the lock's builds too.
Package-manager commands for unrelated projects or agent
sandboxes do not manage Hermes itself.

## Commands

```bash
hermes pm --help
hermes pm doctor
hermes pm status
hermes pm install
hermes pm install chromium
```

| Command | Effect |
|---|---|
| `pm install [names...]` | Install named packages. With no names, provision required tools plus Python, put those tools on PATH, and then sync the `all` extra. A bare install also installs the default optional tools (`chromium`, the browser Hermes launches, and `cua-driver`); a failed download of these prints a warning and does not fail the install. Naming a package you declined earlier undoes that choice. |
| `pm install --without NAME` | Do a bare install without the default optional package `NAME` (`chromium` or `cua-driver`), and record that choice. Later bare installs and `hermes update` also leave it out. The installers' `--skip-browser` / `-SkipBrowser` and `--skip-computer-use` / `-SkipComputerUse` (`--without cua-driver`) use this. The browser opt-out passes the legacy name `--without agent-browser`, which every PM release accepts and this one reads as `chromium`; a choice recorded under that name still skips `chromium`. |
| `pm install --without EXTRA` | Drop a recorded Python extra that `[all]` does not include (for example `matrix`, which a migration from a pre-PM venv carries forward when that venv held its packages). The bare install's sync builds a generation without it, and the choice is recorded beside the install's dependency state: `hermes update`, the pre-PM venv scan, the update's install of configured platforms' extras, and a lazy install at first use never add it back. Packages another recorded extra also pulls in (a recorded `messaging` includes Slack, Telegram and Discord) stay until that extra goes too. `pm install --extra EXTRA` opts back in. Extras inside `[all]` (`web`, `mcp`, ...) are refused, since every sync selects them. |
| `pm install --tools-only` | Install that tool closure and put it on PATH, then stop. The venv sync does not run. |
| `pm env [names...]` | Print installed packages' PM-contributed environment values as JSON. It does not install missing packages, though a cold Hermes launch may prepare its own Python runtime first. |
| `pm doctor` | Check installed tool identities, files, and digests against the lock, and look for corrupt entries in PM's uv cache. `--repair` removes those entries so they are fetched again. |
| `pm repair` | Rebuild the recorded Python dependency set in a new generation, validate it, then select it. Does not update pins, features, or plugin configuration. |
| `pm environment NAME --extra EXTRA` / `--requirement REQ` | Make the isolated side environment `HERMES_HOME/environments/NAME` current and print only its Python path on stdout (progress goes to stderr), for shell callers such as skills: `PY="$(hermes pm environment documents --extra documents --extra documents-pdf)"`. `--extra` installs the pinned requirements of extras declared in `pyproject.toml`; `--requirement` takes bounded ad hoc requirements. The environment records its own lock, and only a changed requirement set or Python pin builds a new generation. Concurrent calls serialize on the environment's lock, and a rebuild lands in a new generation, so a caller already using the previous one keeps its files. An explicit install: it runs even where lazy installs are off. Never `pip install` into the result. |
| `pm status` | Print the latest sync/update receipt as JSON, or report that no receipt exists. |
| `pm gc` | Remove unreferenced tool-store entries, eligible download partials, unused lease-managed Python generations, and the `installs/INSTALL_KEY/` state of deleted checkouts (a worktree removed from a `.worktrees/` dir that still exists, or a clone under the data root; a missing checkout anywhere else, such as a host install viewed from a container sharing the data root, is kept until its state has gone unused, with no sync and no launch, for `worktrees.install_state_retention_days` (default 14, 0 = forever); state whose install lock or generation lease is still held is always kept). The worktree pruner that runs at startup reclaims those orphaned state dirs too. |

`pm env` excludes inherited process variables, including credentials. Its
output can still reveal local installation paths; review it before sharing.

### Maintainer commands

These commands change dependency inputs or stage build artifacts. They are
not substitutes for an installed application's update mechanism.

| Command | Effect |
|---|---|
| `pm lock` | Relock `uv.lock` from `pyproject.toml`. Changes no environment; writes nothing when the lock is current. |
| `pm lock --bump NAME VERSION` | Resolve and hash supported target artifacts, write the tool pin to `pm/lock.json`, and regenerate the bootstrap pins in `scripts/install.sh` and `scripts/install.ps1`. |
| `pm update [names...]` | Query upstream versions, change tool pins, regenerate the installers' bootstrap pins, and install changed tools. |
| `pm update --check` | Query without writing. Exit 1 can mean updates exist; inspect output to distinguish an error. |
| `pm update --target TARGET` | Resolve versions for the specified target. |
| `pm update --skip-target TARGET` | Leave TARGET's pins unchanged (repeatable), for example `linux-arm64-bionic` while the termux pool lags upstream. Later runs still report the package as current. `pm lock --bump NAME VERSION` re-pins every target at a version, and `pm update --termux` repins a retired `linux-arm64-bionic` row. |
| `pm update --uv` / `--pnpm` | Also refresh the Python dependency resolution (`uv.lock`) or the JavaScript one (`pnpm-lock.yaml`). |
| `pm update --termux [--check]` | Repin the termux pool archives the rolling pool has retired (the runtime-lib pin table and the bionic lock rows). `--check` reports without writing and exits 1 when a pin is retired. |
| `pm install --test-environment[=EXTRAS]` | Also make the checkout's isolated test environment current, including the developer tools the lockfile pins. `EXTRAS` is comma-separated; without it, `[all]` is selected. `source ./activate` runs this for you. Checkouts of one data root whose lockfile, `pyproject.toml`, extras and Python match share one environment under `installs/test-environments/`, built once and never modified; each checkout still imports its own code. Sharing applies only where it is provably isolated; otherwise the checkout keeps its own private environment as before: on Windows, under a custom state folder, or when the lockfile or `pyproject.toml` resolves anything from the filesystem (a local, editable or workspace package besides the project, a local wheel directory, a `uv.toml`, or `[tool.uv]` index, `find-links` or `no-index` settings). An environment no live checkout selects and no running test run uses is deleted after a day unused. Only runs through `scripts/run_tests.sh` count as using one: a tool pointed straight at its interpreter, such as an IDE, does not keep it. A damaged environment a running test run still uses is never rebuilt under it; the sync fails until that run ends. It does not take package names, `--extra`, `--target` or `--tools-only`. |
| `pm install --trust-recorded` | Used by shell activation only: trusts the recorded tool digests instead of re-hashing every entry, installs the default closure, then stops. A deliberate `hermes pm install` always re-checks the bytes. |
| `pm install --target TARGET NAME...` | Stage explicit cross-target packages without recording them as the host's installed runtime. The win32 `git` target pins a self-extracting PortableGit archive: staging it runs the vendor extractor and therefore requires a Windows host. |
| `pm bundle --out DIR [--ref REF]` | Stage a source snapshot, native tools, facts, and Python dependencies. It does not produce a signed desktop installer. |

The Nix flake pins the pnpm store that `pnpm-lock.yaml` resolves to with one
fixed-output hash, `nix/pnpm-deps-hash`. `pm update --pnpm` does not refresh it:
after any change to `pnpm-lock.yaml`, run `nix run .#update-pnpm-lockfile`
([Nix setup](../getting-started/nix-setup.md#updating-the-pnpm-lockfile)) or
copy the hash the `nix` workflow's `pnpm-deps-hash` job reports.

The complete desktop builder also builds the JavaScript surfaces, generates
launchers, and invokes native packaging. Maintainers can read
[Building the Desktop Installers](https://github.com/NousResearch/hermes-agent/blob/main/apps/desktop/BUILDING.md).

## Network retries

PM retries transient HTTP failures during tool downloads, artifact hashing and
version lookups. Probes and non-resumable transfers get at most four attempts.
Their backoff waits are 1, 2 and 4 seconds. A `Retry-After` header can extend
these waits up to 30 seconds. Resumable transfers renew their retry budget
when they save new progress; four failures without new progress stop retries.
With a pinned mirror available, waits above 30 seconds switch to that mirror.
The last source honors `Retry-After` up to five minutes and stops for longer waits.
Each retry logs its cause, delay and consecutive failures without progress.

Retryable HTTP statuses are 408, 429, 500, 502, 503 and 504. Connection resets,
timeouts, temporary DNS failures and interrupted response bodies also retry.
Ranged downloads checkpoint every five seconds and after each attempt. A failed
periodic checkpoint logs a warning and retries later; the final checkpoint is required.
Servers without range support require a fresh stream. Pause interrupts backoff
and preserves the partial download.

PM does not retry bad hashes, certificate failures, local filesystem errors or
other permanent failures. A successful probe followed by a range GET 403 or 404
retains the CDN fallback: one serial attempt at the missing ranges. Extraction,
verification and publication are not repeated. Python and JavaScript package
requests remain under uv and pnpm's own retry policies.

## Release age and package mirrors

Every Python package Hermes itself depends on must be at least three days old
when Hermes locks it (uv's `exclude-newer`, enforced by CI's lock check), so a
freshly published, possibly compromised release cannot reach `uv.lock`. Users
install from that lock, and installing or enabling a plugin never re-checks
dates, so package mirrors that publish no upload times work. The one exemption
is CA trust stores (`certifi`): a release that distrusts a compromised CA is
locked the day it ships, since waiting keeps the bad root trusted. Set a mirror with `index-url` in `pip.conf`,
which Hermes passes to uv, or with `UV_INDEX_URL`.

Ambient `UV_*` settings cannot redirect the project, interpreter or cache Hermes
installs into. Regular builds keep uv's index settings (including
`UV_EXTRA_INDEX_URL` and named-index credentials) and these transport settings:
`UV_NATIVE_TLS`, `UV_INSECURE_HOST`, `UV_HTTP_TIMEOUT`, `UV_HTTP_RETRIES` and
`UV_CONCURRENT_DOWNLOADS`. The pinned runtime build keeps only the transport
settings. On a slow link where `hermes update` times out downloading several
large wheels at once, set `UV_CONCURRENT_DOWNLOADS=1` before raising
`UV_HTTP_TIMEOUT`. An update started from an older Hermes may drop both while
it hands off; if that update times out, run `hermes update` again.

`hermes pm lock` is the one step that applies the check. Run against a mirror
without upload times, it stops with `has no publish time`; use
`https://pypi.org/simple` for that step.

JavaScript workspace dependencies follow the same rule through
`minimumReleaseAge` in `pnpm-workspace.yaml` (in minutes: `20160` is 14 days).
When a range's only matches are younger than that, `hermes pm update --pnpm`
stops and prints the entries that would let it through, for example
`- pele@1.13.0  # <why it cannot wait>` (it lists them by repeating the update
on a scratch copy of the manifests and lock). To exempt one, add it to
`minimumReleaseAgeExclude` as that exact `name@version` (never a bare name or a
glob, which would exempt every future release), with the reason as an inline
comment on the same line, then run the update again. The update drops an entry
once the lockfile no longer holds that version, in the same change as the lock.
pnpm's own `minimumReleaseAgeExcludePrune` stays off, because it would rewrite
`pnpm-workspace.yaml` on every install, users' builds included. CI enforces the
policy when it installs `pnpm-lock.yaml`; source, bundle and Docker installs
trust the committed lock.

PM's own npm-hosted tools (pnpm and npm) are pinned to `registry.npmjs.org`
URLs in `pm/lock.json`, but PM downloads them from your npm registry:
`npm_config_registry`, else `registry=` in the npmrc that `npm_config_userconfig`
names, else `$HERMES_HOME/npmrc` when it exists, else `~/.npmrc`. That registry may be plain `http://` (a LAN Verdaccio or
Nexus). The bytes must match the lock's SHA256 before PM uses them, a plain-http
download over 256 MiB is abandoned, and a plain-http redirect must stay on the
registry's host. When the registry is unreachable, lacks the file, sends too much
or redirects elsewhere, PM falls back to its own pinned HTTPS archive. Every other
download stays HTTPS-only. To refuse the plain-http registry too, set
`security.require_https_downloads: true` in `config.yaml` (`hermes config set
security.require_https_downloads true`): PM then fails the download with
`refusing non-https url` instead of using it, so point `registry=` at an
`https://` mirror.

## Diagnostics

- **Slow Python dependency builds:** PM's streamed uv commands enable verbose output. Bundle and build logs show package activity and build-backend stdout/stderr while the build runs, not only after failure.
- **Missing or outdated tool:** read `hermes pm doctor`, then use an explicit PM install on a writable installation.
- **New environment requires restart:** restart the affected Hermes process. Do not add a second site-packages tree to its live imports.
- **Dependency conflict:** read `hermes pm status`. Correct the plugin requirements before retrying admission.
- **Damaged Python dependencies:** run `hermes pm repair`, then restart Hermes. Repair replays the selected generation's saved workspace and lock without parsing plugin configuration. An unreadable record or missing saved lock fails without selecting a reduced dependency set. Before a generation exists, repair uses the shipped or committed lock and recorded feature set.
- **Corrupt cached package** (`The wheel is invalid`, `RECORD file is invalid`): a machine stop during an install can leave a uv cache entry whose files are empty or NUL-filled. Installs remove the damaged package from PM's uv cache and retry on their own; `hermes pm doctor` reports such entries and `hermes pm doctor --repair` removes them. If the same package is still invalid after a fresh download, the package source is serving a broken wheel.
- **Interrupted dependency install:** startup requests the same PM repair before dependency activation. Automatic attempts are bounded; `pm repair` retries explicitly. A failed repair preserves the previous selection and its retry marker.
- **Damaged Python executable or application source:** repair or reinstall through the package owner. PM cannot run without those files. Signed payload files are never modified by dependency repair.
- **Unknown package or extra:** use the declared name. `pm install` takes package names, not Python extra names or pip specifications.
