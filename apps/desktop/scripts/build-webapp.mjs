// The source-development composition for the browser-hosted renderer.
//
// Dependencies are installed into a private workspace, never the checkout:
// a frozen install there would relink the native Desktop install (node-pty,
// Electron), and headless hosts have no toolchain for its lifecycle scripts.
// The workspace mirrors exactly the inputs the Webapp receipt covers and keeps
// its node_modules between builds, so pnpm reinstalls only when the lock changes.
import { constants, copyFileSync, mkdirSync, readFileSync, rmSync, statSync, utimesSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { isMain, repoRoot } from '../../../scripts/build/frontend-common.mjs'
import { sourceEntries } from '../../../scripts/build/freshness.mjs'
import { prepareNodeDependencies } from '../../../scripts/build/node-deps.mjs'
import { buildWebapp } from '../../../scripts/build/webapp.mjs'

// Files older than this window with matching size + mtime skip full byte reads;
// recently modified files never have their mtime mirrored onto the target so a
// same-tick same-size edit is guaranteed to compare bytes on the next run.
const MTIME_TRUST_AGE_MS = 2000

function setMtime(target, atimeMs, mtimeMs) {
  try {
    utimesSync(target, atimeMs / 1000, mtimeMs / 1000)
  } catch {
    // Non-fatal: the next mirror simply falls back to byte comparison.
  }
}

function mirrorFile(from, target, exists, now, trustMtime) {
  const srcStat = statSync(from)
  const trustedAge = trustMtime && now - srcStat.mtimeMs >= MTIME_TRUST_AGE_MS
  if (exists) {
    try {
      const dstStat = statSync(target)
      if (srcStat.size === dstStat.size) {
        // Sub-millisecond rounding in utimesSync can differ by <1 ms on POSIX/Windows.
        if (trustedAge && Math.abs(srcStat.mtimeMs - dstStat.mtimeMs) < 1) return
        if (readFileSync(from).equals(readFileSync(target))) {
          if (trustedAge) setMtime(target, srcStat.atimeMs, srcStat.mtimeMs)
          return
        }
      }
    } catch {
      // Fall through to copy.
    }
  }
  copyFileSync(from, target, constants.COPYFILE_FICLONE)
  // If the source is brand-new, shift the target's mtime back so it cannot match the
  // source's timestamp tick on a future run after a same-tick, same-size edit.
  const targetMtimeMs = trustedAge ? srcStat.mtimeMs : Math.max(0, srcStat.mtimeMs - MTIME_TRUST_AGE_MS)
  setMtime(target, srcStat.atimeMs, targetMtimeMs)
}

/** Make the workspace hash exactly like the checkout for the Webapp product. The filtered
 *  frozen install needs no other workspace's manifest, so none is copied. Pass
 *  ``trustMtime: false`` to force full byte comparison (e.g. recovering from an edit that
 *  preserved both size and mtime). */
export function mirrorWebappInputs(source, workspace, { trustMtime = true } = {}) {
  const wanted = new Map(sourceEntries(source, 'webapp').map(({ name, kind }) => [name, kind]))
  // Include excluded non-input files when scanning the existing workspace so upgrades from
  // older mirrors prune stale tests/e2e/docs/packaging while leaving node_modules intact.
  const current = sourceEntries(workspace, 'webapp', { includeExcluded: true })
  const existing = new Map()
  // Children before parents. Generated trees (node_modules) are never listed, so never removed.
  for (const { name, kind } of [...current].reverse()) {
    if (wanted.get(name) !== kind) rmSync(join(workspace, name), { recursive: true, force: true })
    else existing.set(name, kind)
  }
  const now = Date.now()
  const ensuredDirs = new Set()
  for (const [name, kind] of wanted) {
    const target = join(workspace, name)
    if (kind === 'directory') {
      if (existing.get(name) !== 'directory') mkdirSync(target, { recursive: true })
      ensuredDirs.add(target)
      continue
    }
    const parent = dirname(target)
    if (!ensuredDirs.has(parent)) {
      mkdirSync(parent, { recursive: true })
      ensuredDirs.add(parent)
    }
    mirrorFile(join(source, name), target, existing.get(name) === 'file', now, trustMtime)
  }
}

/** Mirror the inputs into the private workspace and install its dependencies, without compiling.
 *  On its own it lets an image cache the install in a layer that only the manifests key. */
export function prepareWebappWorkspace({
  source = repoRoot, workspace, install = true, prepare = prepareNodeDependencies, trustMtime = true,
} = {}) {
  source = resolve(source)
  workspace = resolve(workspace ?? join(source, '.build/webapp-workspace'))
  mkdirSync(workspace, { recursive: true })
  mirrorWebappInputs(source, workspace, { trustMtime })
  prepare({
    source: workspace, workspaces: ['apps/desktop'], reuse: true, install,
    env: { ...process.env, pnpm_config_ignore_scripts: 'true' },
    // The browser bundle never runs Electron, so its binary is not downloaded.
    electron: false,
  })
  return { source, workspace }
}

export async function buildSourceWebapp(options = {}) {
  const { source, workspace } = prepareWebappWorkspace(options)
  const out = join(source, 'apps/desktop/dist-webapp')
  try {
    return await buildWebapp({ source, workspace, out })
  } catch (error) {
    // Self-heal if a file was edited in place with identical size + mtime (e.g. `cp -p` / `touch -r`):
    // re-run preparation with full byte comparison so manifest/lockfile edits also refresh node_modules.
    if (error?.code !== 'EWEBAPPMIRROR') throw error
    prepareWebappWorkspace({ ...options, source, workspace, trustMtime: false })
    return buildWebapp({ source, workspace, out })
  }
}

if (isMain(import.meta.url)) {
  try {
    const { values } = parseArgs({ options: {
      'no-install': { type: 'boolean', default: false },
      'deps-only': { type: 'boolean', default: false },
    } })
    if (values['deps-only']) {
      const { workspace } = prepareWebappWorkspace({ install: !values['no-install'] })
      console.log(`prepared ${workspace}`)
    } else {
      const result = await buildSourceWebapp({ install: !values['no-install'] })
      console.log(`built ${result.index}`)
    }
  } catch (error) {
    console.error(error)
    process.exitCode = 1
  }
}
