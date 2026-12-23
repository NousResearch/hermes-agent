import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { afterEach, test } from 'vitest'
import {
  markIconsToolsetCommonJS,
  requiresWindowsSigningTools,
  resolveBuilderEnv,
  syncDirectoryTool
} from './prepare-packaging-tools.mjs'
import { treeDigest } from './prepared-packaging.mjs'

/** @type {string[]} */
const roots = []
afterEach(() => roots.splice(0).forEach(root => fs.rmSync(root, { recursive: true, force: true })))

/**
 * Mirrors the packaged layout that breaks without the fix: an `icons` toolset
 * whose nearest enclosing package.json declares "type":"module" (the desktop
 * app's), so Node treats a .js script in it as a module.
 * @returns {{ out: string, icons: string }}
 */
function iconsFixture() {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), 'packager-icons-'))
  roots.push(out)
  fs.writeFileSync(path.join(out, 'package.json'), '{"type":"module"}')
  const icons = path.join(out, 'icons')
  fs.mkdirSync(icons)
  fs.writeFileSync(path.join(icons, 'icon-tool.js'),
    'const fs = require("node:fs"); process.stdout.write("commonjs ran")\n')
  return { out, icons }
}

test('icons toolset is marked CommonJS so Node can run the bundled icon-tool.js', () => {
  const { out, icons } = iconsFixture()

  // Red on the base: without the marker the script is treated as ESM, so
  // require is undefined and the run fails (the #132172 failure).
  const before = spawnSync(process.execPath, [path.join(icons, 'icon-tool.js')], { encoding: 'utf8' })
  assert.notEqual(before.status, 0)
  assert.match(before.stderr, /require is not defined|ES module/i)

  markIconsToolsetCommonJS(out)

  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(icons, 'package.json'), 'utf8')), { type: 'commonjs' })
  const after = spawnSync(process.execPath, [path.join(icons, 'icon-tool.js')], { encoding: 'utf8' })
  assert.equal(after.status, 0)
  assert.match(after.stdout, /commonjs ran/)
})

test('marking the icons toolset CommonJS is idempotent', () => {
  const { out, icons } = iconsFixture()
  markIconsToolsetCommonJS(out)
  markIconsToolsetCommonJS(out)
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(icons, 'package.json'), 'utf8')), { type: 'commonjs' })
})

test('Windows signing tools are required only for packaged formats or explicit signing env', () => {
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', {}), false)
  assert.equal(requiresWindowsSigningTools(['msix'], 'win32', {}), true)
  assert.equal(requiresWindowsSigningTools(['zip'], 'win32', {}), true)
  assert.equal(requiresWindowsSigningTools(['dir', 'msix'], 'win32', {}), true)
  assert.equal(requiresWindowsSigningTools([], 'win32', {}), true)
  assert.equal(requiresWindowsSigningTools(['msix'], 'linux', {}), false)
  assert.equal(requiresWindowsSigningTools(['dmg'], 'darwin', {}), false)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { AZURE_SIGN_ENDPOINT: 'https://test.invalid' }), false)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { AZURE_SIGN_ENDPOINT: 'https://test.invalid', AZURE_CLIENT_ID: 'client' }), true)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { AZURE_SIGN_ENDPOINT: 'https://test.invalid', AZURE_SIGN_ACCOUNT: 'acct', AZURE_SIGN_PROFILE: 'prof' }), true)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { CSC_LINK: 'cert.pfx' }), true)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { WIN_CSC_LINK: 'cert.pfx' }), true)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { WIN_CSC_LINK: 'cert.pfx', CSC_IDENTITY_AUTO_DISCOVERY: 'false' }), true)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { CSC_LINK: 'cert.pfx', CSC_IDENTITY_AUTO_DISCOVERY: 'false' }), true)
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', { WIN_CSC_LINK: '', CSC_LINK: 'cert.pfx' }), false)
})

test('resolveBuilderEnv loads electron-builder.env without mutating input env or overriding own keys', () => {
  const repo = path.resolve(import.meta.dirname, '../../..')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'packager-env-'))
  roots.push(root)
  const emptySource = path.join(root, 'empty')
  fs.mkdirSync(emptySource)
  const base = { EMPTY_OVERRIDE: '', CSC_LINK: 'from-env.pfx' }
  assert.equal(resolveBuilderEnv(emptySource, base, root), base)

  const envFile = path.join(root, 'electron-builder.env')
  fs.writeFileSync(envFile, 'BASE=cert\nWIN_CSC_LINK=${BASE}.pfx\nEMPTY_OVERRIDE=from-file\nCSC_LINK=from-file.pfx\n')
  const resolved = resolveBuilderEnv(repo, base, root)
  assert.equal(resolved.WIN_CSC_LINK, 'cert.pfx')
  assert.equal(resolved.EMPTY_OVERRIDE, '')
  assert.equal(resolved.CSC_LINK, 'from-env.pfx')
  assert.deepEqual(base, { EMPTY_OVERRIDE: '', CSC_LINK: 'from-env.pfx' })

  fs.writeFileSync(envFile, 'WIN_CSC_LINK=\n')
  const disabled = resolveBuilderEnv(repo, { CSC_LINK: 'from-env.pfx' }, root)
  assert.equal(disabled.WIN_CSC_LINK, '')
  assert.equal(requiresWindowsSigningTools(['dir'], 'win32', disabled), false)

  fs.rmSync(envFile)
  fs.mkdirSync(envFile)
  assert.throws(() => resolveBuilderEnv(repo, base, root))
})

test('syncDirectoryTool preserves an identical runtime tree and replaces changed, stale, or linked trees', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'packager-sync-'))
  roots.push(root)
  const src = path.join(root, 'src')
  const dst = path.join(root, 'dst')
  fs.mkdirSync(path.join(src, 'resources'), { recursive: true })
  fs.writeFileSync(path.join(src, 'version'), 'v44.12.1')
  fs.writeFileSync(path.join(src, 'resources', 'app.bin'), 'electron-bytes')

  const copied = syncDirectoryTool(src, dst)
  assert.equal(copied.path, dst)
  assert.equal(copied.digest, null)
  const payload = path.join(dst, 'resources', 'app.bin')
  const initial = fs.statSync(payload)

  const reused = syncDirectoryTool(src, dst)
  assert.equal(reused.path, dst)
  assert.equal(reused.digest, treeDigest(src))
  const afterReuse = fs.statSync(payload)
  assert.equal(afterReuse.ino, initial.ino)
  assert.equal(afterReuse.mtimeMs, initial.mtimeMs)

  fs.writeFileSync(path.join(dst, 'stale.txt'), 'leftover')
  assert.equal(syncDirectoryTool(src, dst).digest, null)
  assert.equal(fs.existsSync(path.join(dst, 'stale.txt')), false)

  fs.writeFileSync(payload, 'corrupted')
  assert.equal(syncDirectoryTool(src, dst).digest, null)
  assert.equal(fs.readFileSync(payload, 'utf8'), 'electron-bytes')

  fs.rmSync(dst, { recursive: true, force: true })
  let linked = false
  try {
    fs.symlinkSync(src, dst, process.platform === 'win32' ? 'junction' : 'dir')
    linked = true
  } catch {
    linked = false
  }
  if (linked) {
    assert.equal(syncDirectoryTool(src, dst).digest, null)
    assert.equal(fs.lstatSync(dst).isSymbolicLink(), false)
    assert.equal(fs.lstatSync(dst).isDirectory(), true)
  }

  fs.writeFileSync(path.join(src, 'version'), 'v44.12.2')
  fs.writeFileSync(path.join(src, 'resources', 'app.bin'), 'newer-bytes')
  assert.equal(syncDirectoryTool(src, dst).digest, null)
  assert.equal(fs.readFileSync(path.join(dst, 'version'), 'utf8'), 'v44.12.2')
  assert.equal(fs.readFileSync(payload, 'utf8'), 'newer-bytes')
})