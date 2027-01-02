// Build-time guard: refuse to start a build the installed tree cannot finish.
//
// The desktop workspace's dependencies are linked into its own `node_modules`
// by the root install, so an install that only covers *part* of the workspace
// graph leaves this app importable-looking but unbuildable. The guard exists to
// turn that into one actionable line ("run pnpm install --frozen-lockfile from
// the repo root") instead of a failure deep inside vite.
//
// It runs from `prebuild`, ahead of `pnpm run clean`, so a tree that cannot
// build is rejected before the build starts deleting its own outputs. `build`
// re-runs it for anyone invoking the build steps directly; the check is pure
// filesystem lookups, so paying for it twice costs nothing.

import { existsSync, readFileSync } from "fs"
import { createRequire } from "module"
import { resolve, join, dirname } from "path"
import { isMain } from "./utils.mjs"

// Packages the build *consumes*, as opposed to merely declares. Each one is
// load-bearing for a distinct build step, and each one has been observed
// missing from a partial root install:
//
//   vite            — bundles the renderer (`vite build`).
//   katex           — `src/styles.css` imports `katex/dist/katex.min.css`, so
//                     the CSS transform fails before a single chunk is emitted.
//   electron        — the runtime electron-builder packages; without it `pack`
//                     cannot produce an unpacked app at all.
//   electron-builder — the packager `pnpm run builder` shells out to.
//
// Checking only `vite` (the original guard) passes a tree missing any of the
// others, which is how an incomplete install reached `vite build` and died on
// an unresolved `katex/dist/katex.min.css` with no hint that the install — not
// the source — was at fault (#86443).
//
// These four are the documented floor — always checked, even when the app's
// package.json cannot be read. The full class is wider: EVERY non-optional
// package the workspace manifest declares is something the build may import
// (`vite.config.ts` pulls `@rolldown/plugin-babel`, `@vitejs/plugin-react`,
// `@tailwindcss/vite`; `bundle-electron-main.mjs` pulls `esbuild`; the renderer
// imports the rest). A hand-maintained list drifts the moment a new import
// lands, so `checkRootInstall` unions the floor with the manifest's declared
// `dependencies` + `devDependencies` — a partial install is refused whichever
// package it happened to drop. `optionalDependencies` are excluded by design:
// pnpm legitimately skips them on platforms they do not support.
const BUILD_CRITICAL_PACKAGES = ["vite", "katex", "electron", "electron-builder"]
export { BUILD_CRITICAL_PACKAGES }

// Declared packages this check leaves to stage-native-deps.
// `get-windows` is a regular dependency only so pnpm does not skip it by name
// (pnpm-workspace.yaml allowBuilds); an interrupted Windows install can still
// leave it half-extracted (#90829). Staging then ships without
// read_window_below on win32 and fails elsewhere, printing the repair hint
// either way. Requiring it here would fail the win32 source build on the case
// staging exists to survive.
const SOFT_PACKAGES = new Set(["get-windows"])

// Resolve the way Node's own lookup does — walk `node_modules` upward — rather
// than through `require.resolve`. A package whose `exports` map does not expose
// `./package.json` is not resolvable by path even when correctly installed, and
// that must not read as "missing". Scoped names (`@scope/name`) are a nested
// directory under `node_modules`, which `join` handles.
function packageIsInstalled(name, fromDir) {
  let dir = fromDir
  for (;;) {
    if (existsSync(join(dir, "node_modules", name, "package.json"))) return true
    const parent = dirname(dir)
    if (parent === dir) return false
    dir = parent
  }
}

// A dependency declared with a local specifier (`file:../shared`, `workspace:*`,
// `link:`) is a workspace member, not something the registry installs: npm
// materialises it as `node_modules/<name>` -> that directory, and the desktop
// build resolves it through `vite.config.ts`'s explicit alias to the workspace
// source. So the hoisted copy is a convenience, not a requirement — and on
// Windows that link can be a reparse point the running token may not traverse
// (observed with a non-interactive/SSH token that treats foreign reparse points
// as untrusted), which made `existsSync` answer false for a package the repo
// owns. Checked by name here so the package-is-present test can be skipped for
// these, exactly when the workspace directory it points at really exists.
function localWorkspacePackages(appDir) {
  const local = new Map()
  let manifest
  try {
    manifest = JSON.parse(readFileSync(join(appDir, "package.json"), "utf8"))
  } catch {
    return local
  }
  const declared = { ...manifest.dependencies, ...manifest.devDependencies }
  for (const [name, spec] of Object.entries(declared)) {
    if (typeof spec !== "string" || !/^(file|link|workspace):/.test(spec)) continue
    // `file:`/`link:` name a path relative to this manifest; `workspace:` a range
    // npm resolves from the root `workspaces` globs. Only the former is resolvable
    // from here, so a workspace: spec counts only if its directory is found by name.
    const target = spec.replace(/^(file|link):/, "").replace(/^workspace:/, "")
    const candidate = /^[./]/.test(target) ? resolve(appDir, target) : null
    if (candidate && existsSync(join(candidate, "package.json"))) local.set(name, candidate)
  }
  return local
}

// Every package the workspace manifest at `appDir` declares as required
// (`dependencies` + `devDependencies`, minus SOFT_PACKAGES; never
// `optionalDependencies`). An unreadable or malformed manifest yields [] — the
// floor still applies, and the build's own manifest read fails loudly on its own.
export function requiredPackages(appDir) {
  try {
    const manifest = JSON.parse(readFileSync(join(appDir, "package.json"), "utf8"))
    return [
      ...Object.keys(manifest.dependencies ?? {}),
      ...Object.keys(manifest.devDependencies ?? {}),
    ].filter(name => !SOFT_PACKAGES.has(name))
  } catch {
    return []
  }
}

// Pure check — returns { ok: true } or { ok: false, error: "..." }.
// Kept side-effect-free so it can be unit tested without spawning a process.
export function checkRootInstall(appDir, rootDir) {
  const wanted = [...new Set([...BUILD_CRITICAL_PACKAGES, ...requiredPackages(appDir)])]
  // A workspace member declared with a local specifier does not need a traversable
  // hoisted copy: the build resolves it through vite's alias to its source.
  const localWorkspace = localWorkspacePackages(appDir)
  const missing = wanted.filter(pkg => !packageIsInstalled(pkg, appDir) && !localWorkspace.has(pkg))
  if (missing.length > 0) {
    return {
      ok: false,
      error:
        `the desktop build needs ${missing.join(", ")}, which the current install ` +
        `does not provide. A partial root install leaves the workspace looking ` +
        `present while the build cannot complete. Reinstall from the repo root: ` +
        `cd ${rootDir} && pnpm install --frozen-lockfile`
    }
  }

  // `vite.config.ts` aliases react/react-dom to whatever this workspace resolves,
  // and React refuses to run when the two come from different installed copies
  // ("Minified React error #527" — it throws before the first paint, so the app
  // window stays blank). npm stayed silent about the split because the hoisted
  // react still satisfied react-dom's caret peer range. Fail the build loudly
  // instead of shipping a white screen.
  const requireFromApp = createRequire(join(appDir, "package.json"))
  const installedVersion = pkg =>
    JSON.parse(readFileSync(requireFromApp.resolve(`${pkg}/package.json`), "utf8")).version

  let react
  let reactDom
  try {
    react = installedVersion("react")
    reactDom = installedVersion("react-dom")
  } catch (err) {
    // Both are in BUILD_CRITICAL_PACKAGES' spirit but not its list: they are
    // checked by version, and an unreadable package.json is a broken install
    // rather than an absent one. Report it as such instead of throwing.
    return {
      ok: false,
      error: `could not read the installed react/react-dom versions (${err.message}). Reinstall from the repo root: cd ${rootDir} && pnpm install --frozen-lockfile`
    }
  }

  if (react !== reactDom) {
    return {
      ok: false,
      error:
        `react@${react} / react-dom@${reactDom} version mismatch — React would fail ` +
        `with error #527 and render a blank window. Pin both to the same version ` +
        `in ${join(appDir, "package.json")}, then reinstall: cd ${rootDir} && pnpm install --frozen-lockfile`
    }
  }

  return { ok: true }
}

function main() {
  const app = resolve(import.meta.dirname, "..")
  const root = resolve(app, "..", "..")
  const result = checkRootInstall(app, root)

  if (!result.ok) {
    console.error(`✗ assert-root-install: ${result.error}`)
    process.exit(1)
  }
}

if (isMain(import.meta.url)) {
  main()
}
