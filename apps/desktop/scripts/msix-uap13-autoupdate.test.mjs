import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, expect, test, vi } from 'vitest'

import {
  appIdentity,
  embedAutoUpdateManifest,
  OUT_OF_STORE_PUBLISHER,
  renderEmbeddedAppInstaller,
  sideloadAutoUpdateFeed
} from '../../../scripts/msix-shared.mjs'
import { stageReleaseManifest, stageStoreManifest } from './before-build.mjs'

const roots = []
afterEach(() => {
  vi.unstubAllEnvs()
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true })
})

const desktop = fileURLToPath(new URL('../', import.meta.url))
const gitIdentityEnv = {
  GIT_AUTHOR_NAME: 'Test',
  GIT_AUTHOR_EMAIL: 'test@example.invalid',
  GIT_COMMITTER_NAME: 'Test',
  GIT_COMMITTER_EMAIL: 'test@example.invalid'
}

function makeFixture({ store = false, light = false, canary = false, tag = 'v0.27.1' } = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-uap13-'))
  roots.push(root)
  const app = path.join(root, 'apps', 'desktop')
  fs.mkdirSync(path.join(app, 'assets'), { recursive: true })
  fs.copyFileSync(path.join(desktop, 'assets/msix-manifest.xml'), path.join(app, 'assets/msix-manifest.xml'))
  const pascalSuffix = canary ? 'Canary' : ''
  fs.writeFileSync(
    path.join(app, 'product-identity.cjs'),
    `module.exports = ${JSON.stringify({
      store,
      light,
      appNamePascal: `HermesBundled${pascalSuffix}`,
      artifactNamePascal: 'HermesBundled',
      msixAppIdWithOrg: `NousResearch.HermesBundled${pascalSuffix}`
    })}\n`
  )
  fs.writeFileSync(path.join(app, 'package.json'), JSON.stringify({ name: 'hermes', version: '0.27.1' }))
  const env = {
    ...process.env,
    ...gitIdentityEnv,
    GIT_AUTHOR_DATE: '2026-09-07T00:18:00Z',
    GIT_COMMITTER_DATE: '2026-09-07T00:18:00Z'
  }
  const cmds = [
    ['init', '-q'],
    ['add', '.'],
    ['-c', 'commit.gpgsign=false', 'commit', '-qm', 'fixture']
  ]
  if (/^v\d/.test(tag)) cmds.push(['tag', tag])
  for (const args of cmds) {
    execFileSync('git', args, { cwd: root, env, stdio: 'pipe' })
  }
  return { root, app }
}

test.each([
  ['v0.27.1', false, 'stable', 'NousResearch.HermesBundled'],
  ['canary.20260907T001800Z-v0.27.1', true, 'canary', 'NousResearch.HermesBundledCanary']
])(
  'sideload release manifest %s embeds uap13:AutoUpdate and stages Update.appinstaller',
  (tag, canary, channel, expectedIdentity) => {
    const { app } = makeFixture({ canary, tag })
    if (canary) {
      fs.mkdirSync(path.join(app, 'build'), { recursive: true })
      fs.copyFileSync(path.join(app, 'assets/msix-manifest.xml'), path.join(app, 'build/msix-manifest.xml'))
    }
    const env = {
      ...process.env,
      HERMES_DESKTOP_VARIANT: 'bundled',
      HERMES_PAYLOAD_TAG: tag,
      CLOUDFLARE_R2_PUBLIC_URL: 'https://hermes-assets.nousresearch.com/'
    }
    const stagedPath = stageReleaseManifest(app, tag, env)
    const manifest = fs.readFileSync(stagedPath, 'utf8')
    const { version } = appIdentity(app, tag)

    expect(manifest).toContain('xmlns:uap13="http://schemas.microsoft.com/appx/manifest/uap/windows10/13"')
    expect(manifest).toMatch(/IgnorableNamespaces="[^"]*\buap13\b[^"]*"/)
    expect(manifest).toMatch(
      /<Properties>[\s\S]*<uap13:AutoUpdate>\s*<uap13:AppInstaller File="app\\resources\\Update\.appinstaller" \/>\s*<\/uap13:AutoUpdate>[\s\S]*<\/Properties>/
    )

    const aiPath = path.join(app, 'build', 'Update.appinstaller')
    expect(fs.existsSync(aiPath)).toBe(true)
    const aiXml = fs.readFileSync(aiPath, 'utf8')
    expect(aiXml).toContain(`Uri="https://hermes-assets.nousresearch.com/releases/win32/${channel}/${channel}.appinstaller"`)
    expect(aiXml).toContain(`Name="${expectedIdentity}"`)
    expect(aiXml).toContain(`Publisher="${OUT_OF_STORE_PUBLISHER}"`)
    expect(aiXml).toContain(`Version="${version}"`)
    expect(aiXml).toContain(
      `Uri="https://hermes-assets.nousresearch.com/releases/win32/${channel}/HermesBundled-${version}-win.msixbundle"`
    )
    expect(aiXml).toContain('<OnLaunch HoursBetweenUpdateChecks="12" />')
  }
)

test('Store, commit, dev, light, and channel-request builds strictly exclude uap13 and Update.appinstaller', () => {
  // Store manifest never gets uap13 and clears any stale Update.appinstaller.
  const storeFx = makeFixture({ store: true, tag: 'v0.27.1' })
  const staleAi = path.join(storeFx.app, 'build', 'Update.appinstaller')
  fs.mkdirSync(path.dirname(staleAi), { recursive: true })
  fs.writeFileSync(staleAi, '<stale/>', 'utf8')
  const storeManifest = fs.readFileSync(stageStoreManifest(storeFx.app, 'v0.27.1'), 'utf8')
  expect(storeManifest).not.toContain('uap13')
  expect(storeManifest).not.toContain('Update.appinstaller')
  expect(fs.existsSync(staleAi)).toBe(false)

  // Eligibility gate rejects every non-sideload-release mode.
  const base = 'https://hermes-assets.nousresearch.com'
  expect(sideloadAutoUpdateFeed({ tag: 'v0.27.1', store: true, light: false, channelRequest: null, publicUrl: base, variant: 'store' })).toBeNull()
  expect(sideloadAutoUpdateFeed({ tag: 'v0.27.1', store: false, light: true, channelRequest: null, publicUrl: base, variant: 'light' })).toBeNull()
  expect(sideloadAutoUpdateFeed({ tag: 'commit.20260907T001800Z-v0.27.1', store: false, light: false, channelRequest: null, publicUrl: base, variant: 'bundled' })).toBeNull()
  expect(sideloadAutoUpdateFeed({ tag: '', store: false, light: false, channelRequest: null, publicUrl: base, variant: 'bundled' })).toBeNull()
  expect(sideloadAutoUpdateFeed({ tag: 'v0.27.1', store: false, light: false, channelRequest: null, publicUrl: '', variant: 'bundled' })).toBeNull()
  expect(sideloadAutoUpdateFeed({ tag: 'v0.27.1', store: false, light: false, channelRequest: { channel: 'preview' }, publicUrl: base, variant: 'bundled' })).toBeNull()
  expect(sideloadAutoUpdateFeed({ tag: 'v0.27.1', store: false, light: false, channelRequest: null, publicUrl: 'http://insecure.example', variant: 'bundled' })).toBeNull()

  // Base assets/msix-manifest.xml stays untouched (no uap13 in dev builds).
  const baseTemplate = fs.readFileSync(path.join(desktop, 'assets/msix-manifest.xml'), 'utf8')
  expect(baseTemplate).not.toContain('uap13')

  // Helper sanity checks.
  const embedded = embedAutoUpdateManifest(baseTemplate)
  expect(embedded).toContain('<uap13:AppInstaller File="app\\resources\\Update.appinstaller" />')
  const ai = renderEmbeddedAppInstaller({
    identity: 'NousResearch.HermesBundled',
    publisher: OUT_OF_STORE_PUBLISHER,
    version: '2026.5761.123.0',
    selfUri: `${base}/releases/win32/stable/stable.appinstaller`,
    bundleUri: `${base}/releases/win32/stable/HermesBundled-2026.5761.123.0-win.msixbundle`
  })
  expect(ai).toContain('xmlns="http://schemas.microsoft.com/appx/appinstaller/2017/2"')
})

test('electron-builder win.extraResources includes Update.appinstaller only for sideload release builds', async () => {
  const { createRequire } = await import('node:module')
  const req = createRequire(import.meta.url)
  const identityPath = req.resolve('../product-identity.cjs')
  const configPath = req.resolve('../electron-builder.config.cjs')

  function loadConfig(env) {
    vi.unstubAllEnvs()
    for (const key of ['HERMES_DESKTOP_VARIANT', 'HERMES_PAYLOAD_TAG', 'HERMES_BUILD_COMMIT', 'CLOUDFLARE_R2_PUBLIC_URL', '_HERMES_CHANNEL_REQUEST_JSON']) {
      vi.stubEnv(key, env[key] ?? '')
    }
    delete req.cache[identityPath]
    delete req.cache[configPath]
    return req(configPath)
  }

  const base = 'https://hermes-assets.nousresearch.com'
  const hasAi = cfg => cfg.win.extraResources.some(r => r.to === 'Update.appinstaller')

  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_PAYLOAD_TAG: 'v0.27.1', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(true)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_PAYLOAD_TAG: 'canary.20260907T001800Z-v0.27.1', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(true)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'store', HERMES_PAYLOAD_TAG: 'v0.27.1', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(false)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'light', HERMES_PAYLOAD_TAG: 'v0.27.1', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(false)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_BUILD_COMMIT: 'a'.repeat(40), CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(false)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_PAYLOAD_TAG: '', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(false)
})
