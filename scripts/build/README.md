# Shared product builders

These modules compile frontends and assemble a runnable agent from prepared
inputs. They do not replace pnpm, uv, PM, or Nix.
[Shared bundle builds](../../docs/shared-bundle-builds.md) describes the
providers and distribution adapters.

This reference describes the current interfaces, not completed artifact
acceptance. A successful parser or helper test does not prove a distribution
build or a target-native runtime.

## Ownership

| Layer | Owns | Examples |
|---|---|---|
| Dependency provider | Tools, locked dependencies, native libraries and build environments | `node-deps.mjs`, PM Python operations, Nix `fetchPnpmDeps`/uv2nix, Termux wheelhouse |
| Product builder | Compilation or application assembly from prepared inputs | `tui.mjs`, `web.mjs`, `desktop.mjs`, `agent.py`, `../generate_icons.py` |
| Distribution adapter | Product selection, target preparation, package layout, signing and publication | `../bundles/`, `../../Dockerfile`, `../../nix/`, `../termux/` |

`node-deps.mjs` and `pm.build_environment` prepare dependencies. Unlike the product
builders, they can access package registries. There is no universal installer,
all-products dispatcher, or cross-platform Python environment.

## Complete desktop preparation

`../bundles/desktop.py` composes these providers for local and CI packaging:

```sh
python scripts/bundles/desktop.py --tag vX.Y.Z --variant bundled --prepare-only \
  --work "$PWD/.build/desktop-job" --cache "$PWD/.cache/desktop-inputs"
python scripts/bundles/desktop.py --prepared "$PWD/.build/desktop-job/prepared.json"
```

Start from a clean checkout at that tag (or use `--commit FULL_SHA`). A host
Python and Git bootstrap preparation; PM selects the pinned tools. Native
compiler/SDK prerequisites are still platform-specific. Omitting `--prepare-only`
runs both phases. Defaults use the same `.build/desktop-job` and
`.cache/desktop-inputs` roots. Do not pre-create the work directory: preparation
claims it and publishes its job-local path selection only after success.

Preparation covers the exact workspace union, icon Python environment, runtime
and independent PM dependencies, Electron-native bindings, Electron archive and
selected packaging utilities. Light omits the runtime and TUI/web union.
Compilation and packaging consume those inputs, refusing missing/stale inputs
rather than acquiring replacements. The result is tied to this source revision,
target and absolute paths; it must not be restored as an authoritative CI cache.
Stable bundled/Store variants can share it. Product compilation still reruns.

The desktop cache action derives reusable paths from provider declarations and
saves them after preparation, before compilation/signing. It excludes job-local
environments and products. Native wheel reuse additionally depends on measured
compiler/SDK inputs. Signing-result caches remain separate. Strict dependency
consumption is not offline signing: timestamps, notarization and publication can
still require network access. Native unsigned network-denied packaging and final
signed launch acceptance are distinct verification gates.

## Prepared JavaScript workspace

Run commands from the repository root. Replace the absolute example paths with
build-owned paths.

```sh
node scripts/build/node-deps.mjs --source /work/source \
  --workspace ui-tui --workspace web
```

`--source` and at least one `--workspace` are required. A workspace is its
importer path in `pnpm-lock.yaml` (`ui-tui`, `apps/desktop`); an unknown path
fails. The provider deduplicates the selection and runs one root
`pnpm install --frozen-lockfile --trust-lockfile --prod=false` filtered to the
selected workspaces and their workspace dependencies. The root project is always
included. It includes development and optional dependencies. pnpm enforces the
root `engines` pin; the provider enforces the exact `pm/lock.json` pnpm version
(`pmOnFail: ignore` keeps any pnpm pin out of the lockfile). pnpm runs dependency
build scripts only for the packages `allowBuilds` in `pnpm-workspace.yaml` names
(`strictDepBuilds` fails the install on any other). The lockfile is trusted
here: the `minimumReleaseAge` policy is verified in CI, where it is written.
Every install starts from empty trees, which also clears a `node_modules` tree that
npm installed. The previous trees are moved to `.cache/node-deps-previous` and deleted
only once the install and the Electron preparation succeed; a failed install puts them
back, and the run after a killed one recovers them. Both generations are on disk while
pnpm runs. A tree that cannot be moved (a mount point, or a `.cache` on another
filesystem) is deleted in place as before and cannot be restored. Runs in one checkout
are serialised by `.cache/node-deps.lock` (`node-deps-lock.mjs`, with its heartbeat,
watcher and relay programs beside it). Its owner refreshes the lock's mtime every
second (a failed refresh is retried on the next beat), and a lock that nobody has
refreshed for 30 s is broken, whatever pid, host or PID namespace it names; the run that
breaks it replaces it in one rename and waits 2 s before touching the trees. An owner
stopped for longer (Ctrl-Z) loses the lock. pnpm and Electron's installer run under a
watcher outside the job (a session of its own; on Windows, `taskkill /T /F`) that re-reads
the lock every 250 ms and kills the child's process tree once the lock is no longer its
run's, so a stopped pnpm is killed while still stopped and never resumes into the new
owner's trees; pnpm itself stays in the job, so Ctrl-C and Ctrl-Z reach it as before, and
on POSIX a SIGTERM aimed at node-deps alone is passed on to it. Between those children, the run
re-reads the lock before every move, restore, delete and receipt write and exits without
touching the trees once it is no longer its own. What is left: a run stopped (or a
container frozen, watcher included) between one of those checks and the step after it can,
once resumed, do that one step in the new owner's trees; a freeze that also stops the
watcher lets the resumed pnpm write for up to one poll (250 ms) before it is killed; and a
process pnpm started that left its tree (daemonized) is not killed; nor is pnpm when
node-deps, its relay and the watcher are all SIGKILLed at once (`pkill -9 node`), and it
keeps writing into whatever tree the next owner certifies. `hermes update`, or
deleting `node_modules`, repairs a tree left that way. A live owner is waited for at most
10 minutes; then the run fails. Downloads retry with pnpm's defaults, except for a source
launch (`hermes --tui`, the dashboard), which retries once unless the user set a count
where pnpm 12 reads one (`pnpm_config_fetch_retries`, or `fetchRetries` in pnpm's
`config.yaml` or `pnpm-workspace.yaml`; pnpm 12 ignores `fetch-retries` in an npmrc and
`npm_config_fetch_retries`), so an unreachable registry fails it in about 10 s instead of 70 s.
`--pnpm ARGS...` instead runs the same resolved pnpm with `ARGS`.

The prepared source needs these inputs:

- Root `package.json`, `pnpm-lock.yaml`, and `pnpm-workspace.yaml`.
- Selected workspace manifests and their `workspace:` dependency sources.
- Source files and configuration for the selected product.
- Resolved dependencies: each workspace's `node_modules` links into the root
  `node_modules/.pnpm` virtual store; root `node_modules` holds only root
  dependencies.

Request the complete workspace union once. A later, narrower install can
remove dependencies that another product needs. This provider modifies the
prepared workspace. It does not build a frontend.
Nix supplies dependencies through `fetchPnpmDeps` (its fixed-output hash is `nix/pnpm-deps-hash`) instead of this command.

`--reuse` opts into reusing a completed dependency install. Desktop bundles use
this with CI's cached `node_modules` tree. The receipt lives inside that tree
and matches the lockfile, `pnpm-workspace.yaml`, local package manifests,
project `.npmrc`, `pnpm_config_*`/`npm_config_*` settings, Node/pnpm versions,
OS/architecture, and the install arguments (the exact workspace union). It also
checks pnpm's installed-tree lock (`node_modules/.pnpm/lock.yaml`) and the
manifest of every package in the virtual store.
A missing or mismatched receipt runs `pnpm install` again. A failed install leaves
the previous trees and their receipt, which is reused only for the inputs it names;
the receipt is written only when pnpm's installed-tree lock holds this lockfile's
entries. Omit `--reuse` to always run the install. `--reuse --reinstall`
(`hermes desktop --force-build`) installs even over a matching receipt, which
checks only package manifests, and writes a fresh one.
Source launchers add `--no-install` when PM's lazy-install policy is disabled.
That mode still reuses a matching completed receipt, but rejects stale or missing
dependencies before mutating the tree. Explicit build/update operations may install.
The receipt does not validate arbitrary edits inside installed packages and
never skips product compilation. CI saves the prepared tree before packaging
can mutate it, and before unrelated build/signing failures can discard it.

## Frontend products

```sh
node scripts/build/tui.mjs --source /work/source --out /work/products/tui
node scripts/build/web.mjs --source /work/source \
  --icons /work/products/icons --out /work/products/web
node scripts/build/webapp.mjs --source /work/source --out /work/products/webapp
node scripts/build/desktop.mjs --source /work/source \
  --icons /work/products/icons --stamp /work/install-stamp.json \
  --native-deps /work/native-deps --out /work/products/desktop
```

| Builder | Required CLI arguments | Additional CLI arguments | Product contents |
|---|---|---|---|
| `tui.mjs` | `--source`, `--out` | None | `dist/entry.js`, gateway/clipboard Python helpers in `dist/scripts/`, and `package.json` with `type: module` |
| `web.mjs` | `--source`, `--out`, `--icons` | None | `index.html`, Vite assets, and public assets |
| `webapp.mjs` | `--source`, `--out` | None | The browser-hosted Desktop renderer: `index.html`, Vite assets and `renderer-manifest.json`. The CLI compiles in the source's own installed `apps/desktop` dependencies; source installs use `apps/desktop/scripts/build-webapp.mjs`, which prepares a private workspace |
| `desktop.mjs` | `--source`, `--out`, `--icons`, `--stamp`, `--native-deps` | `--typecheck`, `--platform` | Renderer assets, `electron-main.mjs`, `electron-preload.js`, and native `node_modules` |

Each output is the product directory itself. The desktop output is a `dist`
directory, not an application package. The exported functions are `buildTui`,
`buildWeb`, and `buildDesktop`. They return output paths and publish the build-input
receipt described below.

Each compiler publishes `hermes-build.json` inside its output (inside `dist/`
for TUI). `freshness.mjs` owns this receipt and all source input selection.
TUI inputs are its source tree, the Ink source alias, shared sources, their
manifests and TypeScript configuration, dependency locks, and its compiler and
shared compiler helpers, plus the shipped Python runtime helpers. Tests, workspace documentation, dependency-provider
recipes, and other products' compiler recipes do not invalidate the TUI.
It records product/host identity, content hashes of workspace/shared sources and
build inputs, and the exact supplied icon directory, desktop install stamp, and
native-dependency tree. The desktop stamp is hashed as its provenance identity
rather than its raw bytes: `write-build-stamp.mjs` rewrites the `builtAt` clock on
every build, so hashing it byte-for-byte let a second build racing this one kill
it with "inputs changed" for a difference the build machinery itself made
(#123308). The clock is not dropped, only excluded from that comparison: the
receipt records it as `stampClock`, the value the bake actually embedded, because
packaging copies the live stamp file into the bundle *after* the receipt is
written. A product whose packaged clock disagrees with the clock baked into its
main process must not be reported current — `detectBundleSwap` would otherwise
offer a relaunch for a bundle that was never replaced. A receipt predating the
field is compared by hash alone until the next build rewrites it. Inputs are
checked again before publication: a concurrent provenance change fails the build
and preserves the previous output. Output validation
checks renderer/main/preload/public bytes and the native file inventory; native
bytes may change through signing after compilation. Native ABI verification remains
with the native provider and desktop compiler.

Source launchers query this owner without provisioning tools:

```sh
node scripts/build/freshness.mjs --source /work/source --product web --out /work/products/web
node scripts/build/freshness.mjs --source /work/source --product tui --out /work/products/tui/dist
```

The result is a JSON boolean. Missing receipts, changed inputs (including supplied
inputs outside source), missing prepared trees, or damaged outputs are stale.
Receipts describe a source build, not a portable dependency cache; immutable
distributions use their existing prebuilt launch path instead. They replace the
old Python per-profile hashes and TUI mtime lists, not PM's dependency receipts.

The compilers resolve modules from the supplied workspace. They do not run
pnpm, uv, PM installation, or icon preparation. TypeScript/Vite scratch files
stay outside source inputs. Compilation uses a private output directory next
to the destination. A successful compile replaces the destination. A failed
compile leaves the previous product in place and reports failure. Its presence
alone does not prove that the latest build succeeded.

Existing arbitrary output directories require the builder's `.hermes-product`
marker. Files, symlinks, and source directories are rejected. The exact pnpm
destinations (`ui-tui/dist`, `hermes_cli/web_dist`, `apps/desktop/dist`, and
`apps/desktop/build/native-deps`) remain rebuildable without a prior marker.
Other in-tree products live beneath `.build/` or `apps/desktop/build/products/`.
`frontend-common.mjs` classifies these destinations independently of which source
children already exist, so a warm desktop rebuild uses the same rule as a fresh
build. Explicit stamp, icon, native-tree and dependency inputs remain protected,
even when they live beneath a generated destination.

### Icons and native inputs

`--icons` names the generator's output root, not a directory of loose icons.
The web builder reads `web/public/` beneath it and requires `favicon.ico`.
The desktop builder reads `apps/desktop/public/` beneath it and requires
`apple-touch-icon.png`.

Run the generator with a Hermes runtime Python (Pillow and resvg-py are core
dependencies):

```sh
python scripts/generate_icons.py --source /work/source --out /work/products/icons
python scripts/generate_icons.py --source /work/source --out /work/products/icons --check
```

The generator reads artwork from `SOURCE/assets` and writes its declared paths
beneath `OUT`. These paths also include desktop packaging, the docs app, and
bootstrap-installer assets. `--check` regenerates targets in memory and checks
output image properties. It does not compare output bytes with regenerated bytes.
The generator writes targets directly, not through the frontend
publication helper.

The convenience wrapper runs the same generator on `HERMES_PYTHON` (else
`python` on PATH) and never installs anything:

```sh
node scripts/generate-icons.mjs --source /work/source --out /work/products/icons
```

Both icon commands accept `--check`. Without explicit paths, they use the
source checkout as the output root. Builders without a runtime environment
prepare one with `scripts/build/icon_environment.py`.

The desktop native tree contains prepared packages, including `node-pty` with
its compiled binding. `get-windows` is optional only on Windows: when staging
degraded it away the app ships without window enumeration. On macOS and Linux a
missing package fails the build, and a macOS tree must include its `main` helper. The provider owns
the architecture and Electron ABI match. `--platform` defaults to the running
Node platform and controls native-file checks. It does not cross-compile a
binding. `--typecheck` enables the desktop renderer TypeScript check and defaults
to false. The web builder always runs its TypeScript project check.

The supplied install stamp controls the desktop main/preload build identity.
The compiler does not create an install stamp, build the dashboard, package
Electron, or sign native files.

### Source-development entrypoints

Existing workspace scripts use these recipes:

```sh
pnpm --dir ui-tui run build
pnpm --dir web run build
pnpm --dir apps/desktop run build
```

| Command | Output | Preparation outside the product compiler |
|---|---|---|
| TUI build | `ui-tui/dist/entry.js` | Existing installed workspace dependencies |
| Web build | `hermes_cli/web_dist/` | npm `prebuild` prepares icons |
| Desktop build | `apps/desktop/dist/` | Icons, root-install assertion, install stamp, and native-dependency staging |

Compositions prepare icons once and pass `pnpm run build --icons /prepared/root`
to the desktop's source-development driver. It copies prepared packaging artwork
and passes the same root to the compiler. A standalone `pnpm run build` still
prepares its own icons. Source desktop launch runs the already-prepared Electron
binary directly; `--skip-build` does not provision Node, pnpm, or Electron.

TUI and web scripts support a no-argument development mode. Explicit product
mode requires the arguments in the earlier table. The desktop product script
has no no-argument mode. The Node product parsers expose no `--help` flag.

## Python dependency provider

```sh
python -m pm.build_env --source /work/source \
  --python /work/tools/python --out /work/venv --sealed \
  --extra all --extra messaging
```

| Argument | Contract |
|---|---|
| `--source`, `--out` | Required prepared source and fresh environment destination |
| `--python` | Optional build interpreter; otherwise PM selects its pinned Python |
| `--cache` | Optional build cache directory; otherwise PM selects its cache |
| `--group` | Repeatable build/test dependency-group selection |
| `--sealed` | Prune build-time editable and virtualenv marker `.pth` files |
| `--extra` | Repeatable extra selection |
| `--all-extras` | Select all extras instead of `--extra` |
| `--no-install-project` | Exclude the root application install, but retain workspace-member installation |
| `--offline` | Prohibit uv network access. Required artifacts must already be available |

`OUT` must not exist. Failure removes this invocation's environment, not a
pre-existing environment. Success prints its Python executable. The CLI is an
explicit build request. The Python
function `pm.build_environment` accepts the same semantic inputs and an optional
explicit build `env` mapping. It returns the same executable as a `Path`.

PM owns pinned installer acquisition, environment creation, frozen workspace
sync, dependency checks, and failure cleanup. Callers never resolve or pass a uv
executable. It preserves project policy, uses the supplied interpreter, and
disables interpreter downloads. It does not discover user plugins or publish a
live PM selection. Nix retains its declarative dependency provider. Termux builds
native wheels separately, then uses PM's requirements-environment operation with
an explicit bionic interpreter and an offline wheelhouse. The build cache remains
available after this call.

Other build adapters use the same command with `--requirements FILE` (or repeated
`--requirement SPEC`) for a caller-owned dependency list, `--manager-runtime` for
the independent PM graph, `--check-lock` for non-mutating CI lock validation, and
`--export-requirements FILE` for marker-preserving frozen export. Cache teardown
uses `python -m pm.build_env --prune-cache --cache PATH`; add `--ci` only when the
cache will not be packaged for offline installation.

Native bundle staging keeps its HOME and PM state temporary, but not its uv
cache. `scripts.bundles.stage --cache PATH` (or `hermes pm bundle --cache PATH`)
selects the persistent cache explicitly. Direct staging also accepts the
provider's `UV_CACHE_DIR`; otherwise it uses the output parent's `.uv-cache`.
The PM runtime and application dependency builds receive this same cache.
General PM staging uses `setup-pm`, which restores and saves it automatically on
success. Desktop composition
instead prepares the full dependency set before its single dependency snapshot
save. The packaged `uv-cache/` is a copy, not the writable build cache.

### Windows ARM64 build prerequisites

`scripts/windows-build-deps.ps1` owns Visual Studio ARM64, Clang, Rust, and
static OpenSSL preparation. PM calls it through `pm/native_build.py` before any
dependency build from a checkout, so every source install path gets it. Native
build adapters use the same `scripts/build/windows-deps.ps1` entrypoint through
`pm.native_build`, before
isolating HOME or compiling Node/Python dependencies. CI uses the same script
through `setup-windows-build-deps`, with an OpenSSL cache outside the product.
The product compilers and assembler do not install these prerequisites.

The PowerShell entrypoint accepts `-StateRoot` for persistent build-tool state
and `-EnvironmentFile` for its prepared environment. The Python adapter passes
that environment only to build children. Rust's original toolchain homes stay
explicit, so temporary HOME isolation cannot hide an initialized toolchain.
General CI setup exports that compiler environment to later steps. Desktop
preparation keeps it child-scoped and records native cache identity there.
Warm OpenSSL reuse validates both static libraries and its development header.

## Runnable agent assembly

```sh
python -m scripts.build.agent --inputs /work/agent-inputs.json --out /work/agent
```

The only builder arguments are `--inputs` and `--out`. Python entrypoints also
accept argparse's `-h`/`--help`. The library interface is
`assemble(AgentInputs(...), out)`. The input JSON rejects unknown fields.

### Input fields

All supplied filesystem input paths must be absolute and exist. `repo` and
`bin_dir` are output-relative names, not filesystem inputs.

| Field | Required | Meaning |
|---|---|---|
| `project` | Yes | `pyproject.toml` with static project metadata and `[project.scripts]` |
| `code` | Yes | Prepared source tree, or installed code root for reference placement |
| `repo` | Yes | Code/resource location beneath `OUT`, such as `hermes-agent`, `.`, or `share/hermes-agent` |
| `placement` | Yes | `contained`, `fixed`, or `references` |
| `target` | Yes | `linux-x64`, `linux-arm64`, `darwin-x64`, `darwin-arm64`, `win32-x64`, `win32-arm64`, or `linux-arm64-bionic` |
| `python` | Yes | Prepared target interpreter file |
| `site_packages` | Yes | Prepared application dependency directory |
| `environment` | Yes | Prepared application environment root |
| `pm_runtime` | Yes | Independent PM runtime directory with `pm-runtime.json` |
| `bin_dir` | No | One output-relative directory name. Default: `bin` |
| `tools` | No | Prepared runtime tool directory. The manifest defaults to `tools` if omitted |
| `command_dir` | For `references` | Directory of prepared commands declared by the project |
| `resources` | No | Resource-name to directory mapping |
| `frontends` | No | `tui`, `web` and/or `webapp` product paths |
| `ref` | No | Source identity copied to the completion manifest |
| `stamp` | No | Prepared install stamp copied to `OUT/repo/install-stamp.json` |
| `features` | No | Prepared feature inventory copied to `OUT/enabled-features.json` |
| `env` | No | Additional environment values in the reference-placement command map |

Recognized resource names are `skills`, `optional-skills`, `plugins`, `locales`, and `plugin-catalog`. Distribution adapters supply the required resources.
The generic assembler does not infer a missing resource mapping. TUI inputs
require `dist/entry.js` and `package.json`. Web inputs require `index.html`.

The PM marker supplies `python` and `sitePackages` paths relative to its runtime
directory, or absolute store references. These paths must resolve to real
inputs. If a supplied stamp declares `nix` or `docker`, its `pmRuntime` must
match the supplied PM runtime. The assembler does not create that environment.

### Placement and output

- **`contained`:** The provider prepares the interpreter, dependencies, PM
  runtime, and tools inside `OUT`. Assembly copies source/resources, plants
  frontends, and calls the portable link helper.
- **`fixed`:** The provider owns final-prefix preparation. Assembly copies or
  reuses source/resources and generates launchers without portable relocation.
  Docker and Termux use this placement.
- **`references`:** Assembly references installed code and commands without
  copying Python code or replacing wheel metadata. It links explicit resources
  and frontends, then emits `command-map.json`. Nix creates its native wrappers
  from this map.

Source-layout placement writes project distribution metadata without building
a Hermes wheel. It also writes `site_packages/hermes-agent.pth` with a relative
code path. Source-layout placement therefore requires an output-owned dependency
directory, including in `fixed` mode. Reference placement does not write this file.

Commands derive from `[project.scripts]`, not a second command
list. POSIX launchers use the supplied runtime paths. Windows launcher minting
runs the target interpreter and therefore needs a runnable native environment.
A target label alone does not prove ABI compatibility.

For copied frontends, the assembler places TUI files at
`OUT/repo/hermes_cli/tui_dist/`, web files at `OUT/repo/hermes_cli/web_dist/`
and Webapp files at `OUT/repo/apps/desktop/dist-webapp/`. Reference placement
links TUI at `OUT/ui-tui`, web at `OUT/repo/web_dist` and the Webapp at
`OUT/repo/webapp_dist`, and records their environment bindings.

After structural assembly, `manifest.json` records `schema`, `target`, `repo`,
`venv`, `store`, `launchers`, and `runtime`, plus `ref` when supplied. Its
`runtime` contains `repoDir`, `toolsDir`, `storePython`, `sitePackages`, and
`commands`. Reference placement also emits command sources, destinations,
entrypoints, and environment values in `command-map.json`.

Agent assembly modifies its output in place. It removes old completion records
before work and writes the manifest last. This is not the frontend builder's
atomic-directory publication contract. A failed assembly can leave partial
files. The manifest is not evidence of a target-native launch or signed-package
acceptance.

## Implementation references

These locations define the interfaces described here:

| Contract | Source |
|---|---|
| Frontend arguments and publication | `frontend-common.mjs:31–79` |
| TUI product and development output | `tui.mjs:25–103` |
| Web inputs and TypeScript check | `web.mjs:8–71` |
| Desktop inputs and native checks | `desktop.mjs:11–69` |
| Locked workspace union | `node-deps.mjs` (`dependencyInputs`, `prepareNodeDependencies`) |
| Checkout lock and child supervision | `node-deps-lock.mjs`, `node-deps-heartbeat.mjs`, `node-deps-watcher.mjs`, `node-deps-relay.mjs` |
| Python provider | `../../pm/operations.py`, `../../pm/environment.py` |
| Agent input fields and checks | `inputs.py:30–115` |
| Agent assembly and outputs | `agent.py:76–168` |
| Launcher implementation | `launchers.py`, `launcher_wrapper.py`, `mint_launchers.py` |

## Verification still required

Parser checks and source inspection establish the documented call shapes.
They do not establish offline compilation, cache reuse, or runtime success.
Artifact acceptance still needs these checks:

- Real frontend builds from immutable prepared inputs without network access.
- Standalone TUI interaction and dashboard assets/backend behavior.
- Native Electron bindings under the packaged Electron version.
- Agent CLI, ACP, plugins, and catalogs from an unrelated working directory.
- Native payload relocation and offline mutable-environment reconstruction.
- Docker runtime probes as its non-root user and layer-content inspection.
- Actual Nix builds and commands through store-reference wrappers.
- Fresh network-disabled bionic installation and Android device acceptance.

Docker/Nix build execution belongs to the distribution verification work, not
this documentation pass. No build-pass claim follows from this reference.
