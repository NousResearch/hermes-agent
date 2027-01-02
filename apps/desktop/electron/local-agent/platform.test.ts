import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'

import { bundledBackend } from '../payload-backend'
import { aliasedPayload, packagedPayloads } from '../windows-package-alias'

import { currentReleaseTag, parseAgentRelease, releaseOrigin } from './release'
import { agentStoreRoot } from './store'

const STABLE = 'v1.2.0'
const CANARY = 'canary.20270101T000000Z-v1.2.0'
const ORIGIN = 'https://assets.example'

let tmp: string

beforeEach(() => void (tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agent-platform-'))))
afterEach(() => {
  vi.unstubAllGlobals()
  fs.rmSync(tmp, { recursive: true, force: true })
})

const manifest = (change: Record<string, unknown> = {}) => ({
  schema: 1,
  tag: STABLE,
  version: '1.2.0',
  commit: 'a'.repeat(40),
  platform: 'darwin',
  arch: 'arm64',
  archive: `rc.2-${STABLE}`,
  file: 'HermesAgent-1.2.0-darwin-arm64.tar.zst',
  size: 1,
  sha256: 'b'.repeat(64),
  unpackedSize: 1,
  ...change
})

describe('the release to download', () => {
  const mac = { platform: 'darwin', arch: 'arm64' }

  test('a stable release is fetched from the attempt that built it, and only from its own', () => {
    expect(parseAgentRelease(manifest(), STABLE, mac, ORIGIN).url).toBe(
      `${ORIGIN}/releases/tag/rc.2-v1.2.0/HermesAgent-1.2.0-darwin-arm64.tar.zst`
    )

    for (const change of [{ archive: 'rc.1-v9.0.0' }, { archive: `../${STABLE}` }, { platform: 'win32' }]) {
      expect(() => parseAgentRelease(manifest(change), STABLE, mac, ORIGIN)).toThrow(/not valid/)
    }
  })

  test('each system asks where its own admission is recorded, and stays on its channel', async () => {
    const pages: Record<string, string> = {
      '/releases/stable/release-candidates.json': JSON.stringify({ tag: STABLE }),
      '/releases/canary/release-candidates.json': JSON.stringify({ tag: STABLE }),
      '/releases/linux/stable/stable-linux-arm64.yml': 'version: 1.2.0\n'
    }
    vi.stubGlobal('fetch', async (url: string) => {
      const page = pages[url.slice(ORIGIN.length)]

      return new Response(page ?? null, { status: page ? 200 : 404 })
    })
    const win = { platform: 'win32', arch: 'x64' }
    expect(await currentReleaseTag(ORIGIN, 'v1.1.0', win)).toBe(STABLE)
    expect(await currentReleaseTag(ORIGIN, CANARY, win)).toBeNull()
    expect(await currentReleaseTag(ORIGIN, 'v1.1.0', { platform: 'linux', arch: 'arm64' })).toBe(STABLE)
  })

  test('the origin comes from the feed the build carries', () => {
    fs.writeFileSync(path.join(tmp, 'app-update.yml'), `url: ${ORIGIN}/releases/darwin/light/stable\n`)
    expect(releaseOrigin('', tmp, 'darwin')).toBe(ORIGIN)
    expect(releaseOrigin('', tmp, 'linux')).toBeNull()
    expect(releaseOrigin('', tmp, 'win32')).toBe('https://hermes-assets.nousresearch.com')
    fs.writeFileSync(
      path.join(tmp, 'Update.appinstaller'),
      `<AppInstaller xmlns="x" Uri="${ORIGIN}/releases/win32/light/canary/canary.appinstaller"><MainPackage Uri="https://other/x"/></AppInstaller>`
    )
    expect(releaseOrigin('', tmp, 'win32')).toBe(ORIGIN)
  })
})

test('the store is outside the app and the Hermes home, and stable and canary never share one', () => {
  const windows = { LOCALAPPDATA: '/u/Local' }

  for (const [env, home, platform] of [
    [windows, '/u/Local/hermes', 'win32'],
    [{}, '/u/.hermes', 'darwin'],
    [{}, '/u/.hermes', 'linux']
  ] as const) {
    const [stable, canary] = [STABLE, CANARY].map(tag => agentStoreRoot(env, '/u', home, tag, platform))
    expect(stable).not.toBe(canary)

    for (const root of [stable, canary]) {
      expect(root.endsWith('/hermes/light-agent')).toBe(true)
      expect(root.startsWith(`${home}/`)).toBe(false)
    }
  }
})

describe('full Desktop inside a Windows package', () => {
  const inside = () => path.join(tmp, 'WindowsApps', 'Hermes_1_x64', 'app', 'resources')

  const payload = () => {
    const root = path.join(inside(), 'agent-payload')

    return {
      root,
      repoDir: path.join(root, 'repo'),
      toolsDir: path.join(root, 'tools'),
      storePython: path.join(root, 'tools/python.exe'),
      sitePackages: path.join(root, 'site'),
      commands: { hermes: path.join(root, 'bin/hermes.exe') },
      shim: path.join(root, 'bin/hermes.exe')
    }
  }

  test('runs through its alias only, and not at all when its release cannot', () => {
    const aliases = [{ alias: '/alias/hermes.exe', program: payload().shim }]
    expect(packagedPayloads(aliases)).toEqual([inside()])
    expect(aliasedPayload(payload(), aliases)).toBeNull()

    fs.mkdirSync(path.join(payload().repoDir, 'hermes_cli'), { recursive: true })
    fs.writeFileSync(path.join(payload().repoDir, 'hermes_cli/run_code.py'), '')
    expect(aliasedPayload(payload(), [])).toBeNull()
    const backend = bundledBackend(aliasedPayload(payload(), aliases)!, ['serve'], {})
    expect(backend).toMatchObject({ command: '/alias/hermes.exe', viaAlias: true })
    // Windows refuses to start the packaged Python.
    expect(backend).not.toHaveProperty('ticketCommand')
  })
})
