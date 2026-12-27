# Locked CI toolchains

Check out this repository, then use `./.github/actions/setup-pm`. The runner's
preinstalled Python bootstraps PM with the standard library only. PM downloads
and verifies the exact native artifacts from `pm/lock.json`. The action does
not resolve a version range, install another setup action, or modify the lock.

```yaml
- uses: useblacksmith/checkout@25227e61ff9dafe400e22fa487b673eac4e4409a  # v1
- uses: ./.github/actions/setup-pm
  with:
    toolchain: all
    extras: '[]'
    test-environment: 'true'
- run: python --version && node --version && pnpm --version
```

`toolchain` defaults to `python` (Python and PM's private installer). `node` installs Node, npm and
pnpm; `all` installs both sets. There are no version overrides. `extras` is a JSON
array because GitHub action inputs are strings. Omit it for tools only; `[]`
installs the core Python dependencies. Set `test-environment: 'true'` to build an
independent interpreter with the `dev` and `test` dependency groups; any `extras`
then select runtime features in that interpreter. PM checks `uv.lock`, installs
the requested dependencies, and validates the environment. Only non-test installs
publish an application selection. It does not enable plugins.

Subsequent steps get `python`, `python3`, `node`, `pnpm`, `npm` and `npx`
for the selected toolchain on PATH. The pinned npm precedes Node's bundled npm.
pnpm installs the workspace; npm serves the standalone npm projects (apps/docs/ and
the sidecars). `pnpm_config_store_dir` points pnpm's store into the runner's temp
dir, on the checkout's drive, so pnpm can hard-link from it on Windows too.
On Windows, PM selects the host architecture even if the bootstrap interpreter
runs under x64 emulation. A disposable command environment supplies the missing
`python3.exe` alias without changing the verified interpreter store.

For Python dependencies, the action exports `HERMES_PYTHON` and `VIRTUAL_ENV`.
Use `scripts/run_tests.sh`; do not activate `.venv`. The environment belongs to
PM under the runner's temporary home, not the checkout. No installer executable
or `UV_*` policy variables are exposed. Tool-only jobs can prepare small isolated
CI environments with `python -m scripts.ci.python_packages package==version`.
This exports the selected Python and tool entrypoints for subsequent steps;
append `-- -m module ...` to run a Python command directly and preserve its exit
status. Neither route modifies the cached tool store. Native builds still need their system libraries
and compiler, such as OpenSSL for Windows ARM64 cryptography.

## Caches

The official, SHA-pinned `actions/cache` transports three independent caches:

| Cache | Contents | Identity |
| --- | --- | --- |
| Tools | PM store and installed facts | Native target, toolchain and PM lock hash |
| Python | PM's actual uv download/build cache | Native target, OS version, Python version, prune policy and dependency-file hash |
| Node | pnpm's store (`pnpm_config_store_dir`), or `npm config get cache` | Runner OS, native architecture, package manager and dependency-lock hash |

All restores use the exact primary key, without fallback prefixes, matching
setup-uv and setup-node's npm behavior. Successful jobs save at teardown;
exact hits are not saved again. Only dependency-carrying callers
(`extras` set or `test-environment: 'true'`) auto-save the uv cache: a tool-only job never runs a
dependency operation, so letting it save would freeze an empty cache under
the production key, where an immutable exact hit blocks real saves forever.
PM re-verifies restored tools before use.
The Windows ARM64 OpenSSL cache that `setup-windows-build-deps` keeps follows
`save-python-cache`, so a pull request restores it and never saves.
Dependency caches never contain `node_modules` or virtual environments.
Keep an installed-tree cache in the caller if that job needs one.

`cache`, `cache-python` and `cache-node` independently disable the store, uv,
and node caches. Each defaults to `true`; language-specific caches run only for
that toolchain. `python-cache-dependency-glob` defaults to `pyproject.toml` and
`uv.lock`. `node-package-manager` selects whose downloads the node cache holds:
`pnpm` (default) for the workspace, `npm` for the standalone npm projects.
`node-cache-dependency-path` defaults to `pnpm-lock.yaml` and `pnpm-workspace.yaml`;
site jobs use `npm` with `apps/docs/package-lock.json`. Both accept multiline glob
strings. A node cache without a matching lockfile fails, rather than caching an
unversioned dependency set.

`prune-python-cache: true` registers PM's lock-exact cache-pruning operation at teardown,
after the caller's installs and before the cache save. It is skipped on an
exact hit. The default is `false`, as in setup-uv v9; migrated v8 callers opt in
to retain their former policy. The small nested JavaScript action exists only
because GitHub composite actions cannot declare their own post step. It uses
Node's standard library and has no bundled dependencies. Pruning deletes cache
entries the project's `uv.lock` cannot resolve (the same exactness contract the
bundle ship gate enforces) and keeps downloaded wheels the lock still needs —
`uv cache prune --ci` would discard them, leaving a snapshot that warms almost
nothing.

`python-cache-contents: built` (default `lock`) is the opposite trade, for hosts where
unpacking the cache costs more than downloading it: the teardown prune runs `uv cache
prune --ci` before the lock-exact pass, so the cache keeps only wheels built from source
and uv fetches every published wheel again. `built` always prunes before saving,
whatever `prune-python-cache` says. Built caches live under their own key
(`setup-pm-uv-v3-production-built-…`), so a `lock` consumer never restores one. The
Windows ARM64 OS tests use it: the full cache took ~45 s to restore there, the
published wheels ~5 s to fetch. On Windows ARM64 an exact hit, or in a restore-only
run (`save-python-cache: 'false'`, the pull-request default) any restore including a
prefix match, first tries the test-environment install without native build tools and
falls back to them when an sdist still needs compiling. A saving run's `actions/cache`
reports exact hits only, so there a prefix restore goes straight to the native tools.

Outputs include `python-version`, `uv-version`, `node-version`, `npm-version`, `pnpm-version`,
`python-path`, `venv`, `target`, and the three `*-cache-hit` flags.
Use the version outputs in installed-tree cache keys instead of repeating pins.

The tools cache key hashes `pm/**`, this action, and `scripts/ci/setup_toolchain.py`,
so a provisioning change re-runs the cold path on every lane that uses the action
(`tests-os.yml` covers macOS and both Windows architectures). `cache-suffix` is an
optional namespace for isolated cache experiments; it changes lookup, not storage.
