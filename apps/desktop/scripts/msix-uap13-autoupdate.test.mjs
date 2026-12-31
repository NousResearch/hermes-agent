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
  const product = light ? 'HermesLight' : 'HermesBundled'
  fs.writeFileSync(
    path.join(app, 'product-identity.cjs'),
    `module.exports = ${JSON.stringify({
      store,
      light,
      displayName: light ? 'Hermes Light' : 'Hermes',
      appNamePascal: `${product}${pascalSuffix}`,
      artifactNamePascal: product,
      msixAppIdWithOrg: `NousResearch.${product}${pascalSuffix}`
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

/** @param {string} xml @param {string} tag */
function attributes(xml, tag) {
  const element = xml.match(new RegExp(`<${tag}\\b[^>]*>`))
  if (!element) throw new Error(`no <${tag}> in ${xml}`)
  return Object.fromEntries([...element[0].matchAll(/(\w+)="([^"]*)"/g)].map(([, key, value]) => [key, value]))
}

const assets = 'https://hermes-assets.nousresearch.com'

// Stable promotion points its feed at the receipt-bound archive copy of the bundle; canary
// publication keeps its copy beside the feed (scripts/bundles/release_artifacts.py).
test.each([
  ['v0.27.1', 'rc.2-v0.27.1', false, 'NousResearch.HermesBundled',
    'releases/win32/stable/stable.appinstaller', version => `releases/tag/rc.2-v0.27.1/HermesBundled-${version}-win.msixbundle`],
  // No archive ref: the bundle stages under the payload tag, as the workflow's handoff stage does.
  ['v0.27.1', '', false, 'NousResearch.HermesBundled',
    'releases/win32/stable/stable.appinstaller', version => `releases/tag/v0.27.1/HermesBundled-${version}-win.msixbundle`],
  ['canary.20260907T001800Z-v0.27.1', '', true, 'NousResearch.HermesBundledCanary',
    'releases/win32/canary/canary.appinstaller', version => `releases/win32/canary/HermesBundled-${version}-win.msixbundle`],
  ['canary.20260907T001800Z-v0.27.1', '', true, 'NousResearch.HermesLightCanary',
    'releases/win32/light/canary/canary.appinstaller', version => `releases/win32/light/canary/HermesLight-${version}-win.msixbundle`]
])(
  'sideload release manifest %s (archive "%s") embeds uap13:AutoUpdate and the descriptor its promotion publishes',
  (tag, archive, canary, expectedIdentity, feed, bundle) => {
    const light = expectedIdentity.includes('HermesLight')
    const { app } = makeFixture({ canary, light, tag })
    if (canary) {
      fs.mkdirSync(path.join(app, 'build'), { recursive: true })
      fs.copyFileSync(path.join(app, 'assets/msix-manifest.xml'), path.join(app, 'build/msix-manifest.xml'))
    }
    const env = {
      ...process.env,
      HERMES_DESKTOP_VARIANT: light ? 'light' : 'bundled',
      HERMES_PAYLOAD_TAG: tag,
      HERMES_ARCHIVE_TAG: archive,
      CLOUDFLARE_R2_PUBLIC_URL: `${assets}/`
    }
    const stagedPath = stageReleaseManifest(app, tag, env)
    const manifest = fs.readFileSync(stagedPath, 'utf8')
    const { version } = appIdentity(app, tag)

    expect(manifest).toContain('xmlns:uap13="http://schemas.microsoft.com/appx/manifest/uap/windows10/13"')
    expect(manifest).toMatch(/IgnorableNamespaces="[^"]*\buap13\b[^"]*"/)
    expect(manifest).toMatch(
      /<Properties>[\s\S]*<uap13:AutoUpdate>\s*<uap13:AppInstaller File="app\\resources\\Update\.appinstaller" \/>\s*<\/uap13:AutoUpdate>[\s\S]*<\/Properties>/
    )

    const aiXml = fs.readFileSync(path.join(app, 'build', 'Update.appinstaller'), 'utf8')
    expect(attributes(aiXml, 'AppInstaller')).toEqual({
      xmlns: 'http://schemas.microsoft.com/appx/appinstaller/2017/2',
      Uri: `${assets}/${feed}`,
      Version: version
    })
    expect(attributes(aiXml, 'MainBundle')).toEqual({
      Name: expectedIdentity,
      Publisher: OUT_OF_STORE_PUBLISHER,
      Version: version,
      Uri: `${assets}/${bundle(version)}`
    })
    expect(attributes(aiXml, 'OnLaunch')).toEqual({ HoursBetweenUpdateChecks: '12' })
  }
)

test('Store, commit, dev, stable Light, and channel-request builds strictly exclude uap13 and Update.appinstaller', () => {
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
})

test('a tagged build that is not an eligible sideload release clears a stale Update.appinstaller', () => {
  const { app } = makeFixture({ tag: 'v0.27.1' })
  const stale = path.join(app, 'build', 'Update.appinstaller')
  fs.mkdirSync(path.dirname(stale), { recursive: true })
  fs.writeFileSync(stale, '<stale/>', 'utf8')
  // No public feed base: the release environment an ineligible tagged build actually reaches
  // (electron-builder.config.cjs refuses a non-HTTPS base before this hook runs).
  const env = {
    ...process.env,
    HERMES_DESKTOP_VARIANT: 'bundled',
    HERMES_PAYLOAD_TAG: 'v0.27.1',
    CLOUDFLARE_R2_PUBLIC_URL: ''
  }
  const manifest = fs.readFileSync(stageReleaseManifest(app, 'v0.27.1', env), 'utf8')
  expect(manifest).not.toContain('uap13')
  expect(fs.existsSync(stale)).toBe(false)
})

test('uap13:AutoUpdate lands before the closing </Properties> at any indentation, or the manifest is refused', () => {
  const template = fs.readFileSync(path.join(desktop, 'assets/msix-manifest.xml'), 'utf8')
  const tabbed = template.replace(/^[ \t]*<\/Properties>/m, '\t</Properties>')
  expect(tabbed).not.toBe(template)
  expect(embedAutoUpdateManifest(tabbed)).toMatch(
    /<uap13:AutoUpdate>\s*<uap13:AppInstaller File="app\\resources\\Update\.appinstaller" \/>\s*<\/uap13:AutoUpdate>\s*<\/Properties>/
  )
  // A closing tag that does not start its line has no place to insert: refuse rather than drop the element.
  const inline = template.replace(/\n[ \t]*<\/Properties>/, '</Properties>')
  expect(inline).not.toBe(template)
  expect(() => embedAutoUpdateManifest(inline)).toThrow('</Properties>')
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
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'light', HERMES_PAYLOAD_TAG: 'canary.20260907T001800Z-v0.27.1', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(true)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_BUILD_COMMIT: 'a'.repeat(40), CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(false)
  expect(hasAi(loadConfig({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_PAYLOAD_TAG: '', CLOUDFLARE_R2_PUBLIC_URL: base }))).toBe(false)
})

test('stageReleaseManifest ignores leftover GUI launchers on light and bootstrap variants', () => {
  for (const [variant, light, expectAlias] of [
    ['bundled', false, true],
    ['bundled', true, false],
    ['light', true, false],
    ['bootstrap', false, false],
    ['', false, false]
  ]) {
    const { app } = makeFixture({ light })
    fs.mkdirSync(path.join(app, 'build', 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(app, 'build', 'agent-payload', 'manifest.json'),
      JSON.stringify({ guiLaunchers: ['hermes-gateway'] })
    )
    const staged = stageReleaseManifest(app, 'v0.27.1', { HERMES_DESKTOP_VARIANT: variant })
    const xml = fs.readFileSync(staged, 'utf8')
    expect(xml.includes('hermes-gateway.exe'), `variant=${variant} light=${light}`).toBe(expectAlias)
  }
})
