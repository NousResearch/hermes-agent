import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { test, vi } from 'vitest'

const stampExeIdentity = vi.hoisted(() => vi.fn().mockResolvedValue(undefined))
vi.mock('./set-exe-identity.mjs', () => ({ stampExeIdentity }))

const { default: afterExtract } = await import('./after-extract.mjs')

const require = createRequire(import.meta.url)
const desktopRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
// The builder config is electron-builder.config.cjs (package.json carries no `build` block).
const builderConfig = require(path.join(desktopRoot, 'electron-builder.config.cjs'))

// #105629: the identity stamp must run BEFORE electron-builder's ASAR-integrity
// rewrite of the exe (beforeCopyExtraFiles), i.e. from afterExtract, never from
// afterPack — rcedit cannot commit changes to the resedit-rewritten PE. And the
// fix must keep the integrity check on (no disableAsarIntegrity workaround).
test('the exe identity stamp is wired to afterExtract with ASAR integrity kept on', () => {
  assert.equal(builderConfig.afterExtract, 'scripts/after-extract.mjs')
  assert.equal(builderConfig.disableAsarIntegrity, undefined)
})

test('stamps the stock electron.exe on win32 only, before it is renamed to Hermes.exe', async () => {
  stampExeIdentity.mockClear()
  const appOutDir = path.join('tmp', 'win-unpacked')

  await afterExtract({
    appOutDir,
    electronPlatformName: 'win32',
    packager: { appInfo: { productFilename: 'Hermes' } }
  })
  assert.deepEqual(stampExeIdentity.mock.calls, [[path.join(appOutDir, 'electron.exe'), desktopRoot]])

  stampExeIdentity.mockClear()
  await afterExtract({
    appOutDir: path.join('tmp', 'linux-unpacked'),
    electronPlatformName: 'linux',
    packager: { appInfo: { productFilename: 'Hermes' } }
  })
  assert.equal(stampExeIdentity.mock.calls.length, 0)
})

test('only macOS Light carries both stock notices inside the app after builder removes the originals', async () => {
  const appOutDir = fs.mkdtempSync(path.join(os.tmpdir(), 'light-notices-'))
  const distMacOsAppName = 'Electron.app'
  const resources = path.join(appOutDir, distMacOsAppName, 'Contents', 'Resources')
  const context = { appOutDir, electronPlatformName: 'darwin', packager: { framework: { distMacOsAppName } } }
  try {
    fs.mkdirSync(resources, { recursive: true })
    vi.stubEnv('HERMES_DESKTOP_VARIANT', 'bundled')
    await afterExtract(context)
    assert.deepEqual(fs.readdirSync(resources), [])

    vi.stubEnv('HERMES_DESKTOP_VARIANT', 'light')
    await assert.rejects(afterExtract(context), /LICENSE/)
    const notices = ['LICENSE', 'LICENSES.chromium.html']
    for (const name of notices) fs.writeFileSync(path.join(appOutDir, name), `${name}\r\n`)
    await afterExtract(context)
    for (const name of notices) {
      fs.unlinkSync(path.join(appOutDir, name))
      assert.equal(fs.readFileSync(path.join(resources, name), 'utf8'), `${name}\r\n`)
    }
  } finally {
    vi.unstubAllEnvs()
    fs.rmSync(appOutDir, { recursive: true, force: true })
  }
})

// `--dir` on the host reuses an unpacked Electron, and builder copies only the app out of it.
test('macOS Light finds the notices beside an already unpacked Electron', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'light-unpacked-'))
  const [appOutDir, electronDist] = ['out', 'electron'].map(name => path.join(root, name))
  const resources = path.join(appOutDir, 'Electron.app', 'Contents', 'Resources')
  const notices = ['LICENSE', 'LICENSES.chromium.html']
  try {
    fs.mkdirSync(resources, { recursive: true })
    fs.mkdirSync(electronDist)
    for (const name of notices) fs.writeFileSync(path.join(electronDist, name), name)
    vi.stubEnv('HERMES_DESKTOP_VARIANT', 'light')
    await afterExtract({
      appOutDir,
      electronPlatformName: 'darwin',
      packager: { config: { electronDist }, framework: { distMacOsAppName: 'Electron.app' } }
    })
    for (const name of notices) {
      assert.equal(fs.readFileSync(path.join(resources, name), 'utf8'), name)
      assert.ok(fs.existsSync(path.join(electronDist, name)), 'the reused Electron keeps its own copy')
    }
  } finally {
    vi.unstubAllEnvs()
    fs.rmSync(root, { recursive: true, force: true })
  }
})
