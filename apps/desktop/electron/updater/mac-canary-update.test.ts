import fs from 'node:fs'
import http from 'node:http'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'

import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

const { nativeUpdater } = await vi.hoisted(async () => {
  const { EventEmitter } = await import('node:events')
  const emitter = new EventEmitter()

  return {
    nativeUpdater: Object.assign(emitter, {
      setFeedURL: vi.fn(),
      checkForUpdates: vi.fn(),
      quitAndInstall: vi.fn()
    })
  }
})

vi.mock('electron', () => ({ autoUpdater: nativeUpdater }))

const updaterRequire = createRequire(createRequire(import.meta.url).resolve('electron-updater/package.json'))
const electronPath = updaterRequire.resolve('electron')

let savedElectronCache: NodeJS.Module | undefined

beforeAll((): void => {
  savedElectronCache = updaterRequire.cache[electronPath]
  updaterRequire.cache[electronPath] = {
    id: electronPath,
    filename: electronPath,
    loaded: true,
    exports: { autoUpdater: nativeUpdater }
  } as NodeJS.Module
})

afterAll((): void => {
  if (savedElectronCache) {
    updaterRequire.cache[electronPath] = savedElectronCache
  } else {
    delete updaterRequire.cache[electronPath]
  }
})

import { CanaryAwareMacUpdater, createMacStrategy } from './mac-client'

/** Minimal Node HTTP executor so real electron-updater talks to a loopback server without Electron net. */
class LoopbackHttpExecutor {
  async request(options: {
    hostname?: string
    port?: number | string
    path?: string
    method?: string
    headers?: Record<string, string>
  }): Promise<string> {
    return new Promise<string>((resolve, reject): void => {
      const req = http.request(
        {
          hostname: options.hostname ?? '127.0.0.1',
          port: options.port,
          path: options.path,
          method: options.method ?? 'GET',
          headers: options.headers
        },
        res => {
          const chunks: Buffer[] = []
          res.on('data', (chunk: Buffer) => chunks.push(chunk))
          res.on('end', () => {
            const body = Buffer.concat(chunks).toString('utf8')

            if ((res.statusCode ?? 500) >= 400) {
              reject(new Error(`HTTP ${res.statusCode}: ${body}`))

              return
            }

            resolve(body)
          })
        }
      )

      req.on('error', reject)
      req.end()
    })
  }
}

let dir: string
let server: http.Server
let port: number
let servedFeedYaml: string
let activeUpdaters: CanaryAwareMacUpdater[]

function feedYaml(version: string): string {
  const filename = `HermesBundled-${version.replace(/\+/g, '_')}-mac-arm64.zip`

  return [
    `version: ${version}`,
    'files:',
    `  - url: /releases/tag/canary/${filename}`,
    '    sha512: AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==',
    '    size: 1234',
    `path: /releases/tag/canary/${filename}`,
    'sha512: AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==',
    "releaseDate: '2026-12-01T02:44:13.000Z'",
    ''
  ].join('\n')
}

function makeUpdater(currentVersion: string): CanaryAwareMacUpdater {
  const app: AppAdapter = {
    version: currentVersion,
    name: 'Hermes',
    isPackaged: true,
    appUpdateConfigPath: path.join(dir, 'app-update.yml'),
    userDataPath: dir,
    baseCachePath: dir,
    whenReady: async () => undefined,
    relaunch: vi.fn(),
    quit: vi.fn(),
    onQuit: vi.fn()
  }

  const httpExecutor = new LoopbackHttpExecutor()
  const updater = new CanaryAwareMacUpdater(app)
  Object.assign(updater, {
    httpExecutor,
    createProviderRuntimeOptions: () => ({
      isUseMultipleRangeRequest: true,
      platform: 'darwin' as const,
      executor: httpExecutor
    })
  })
  updater.logger = null
  activeUpdaters.push(updater)

  return updater
}

beforeEach(async (): Promise<void> => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mac-canary-check-'))
  servedFeedYaml = ''
  activeUpdaters = []
  nativeUpdater.removeAllListeners()
  nativeUpdater.setFeedURL.mockClear()

  server = http.createServer((_req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/yaml' })
    res.end(servedFeedYaml)
  })
  await new Promise<void>(resolve => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()

      if (!addr || typeof addr === 'string') {
        throw new Error('Failed to bind loopback server')
      }

      port = addr.port
      resolve()
    })
  })
})

afterEach(async (): Promise<void> => {
  for (const updater of activeUpdaters) {
    ;(updater as unknown as { closeServerIfExists(): void }).closeServerIfExists()
  }

  await new Promise<void>(resolve => {
    server.closeAllConnections()
    server.close(() => resolve())
  })
  fs.rmSync(dir, { recursive: true, force: true })
})

describe('real macOS electron-updater same-base canary checks', () => {
  it('offers an update when a newer macOS canary shares the same base version', async () => {
    const current = '0.23.5+canary.20261130T232922Z'
    const newer = '0.23.5+canary.20261201T024413Z'
    servedFeedYaml = feedYaml(newer)

    const updater = makeUpdater(current)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: current,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    const status = await strategy.check()
    expect(status.updateAvailable).toBe(true)
    expect(status.latestTag).toBe(`v${newer}`)
    // currentVersion is restored after the check instead of remaining pinned at 0.0.0.
    expect(updater.currentVersion.raw).toBe(current)
  })

  it('refuses older and equal same-base macOS canary stamps (never downgrades or loops)', async () => {
    const current = '0.23.5+canary.20261201T024413Z'
    const older = '0.23.5+canary.20261130T232922Z'
    const updater = makeUpdater(current)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: current,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    servedFeedYaml = feedYaml(older)
    expect((await strategy.check()).updateAvailable).toBe(false)

    servedFeedYaml = feedYaml(current)
    expect((await strategy.check()).updateAvailable).toBe(false)
    expect(updater.currentVersion.raw).toBe(current)
  })

  it('keeps normal SemVer ordering and never leaks a temporary version across consecutive checks', async () => {
    const current = '0.23.5+canary.20261130T232922Z'
    const updater = makeUpdater(current)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: current,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    // Newer same-base canary -> available.
    servedFeedYaml = feedYaml('0.23.5+canary.20261201T024413Z')
    expect((await strategy.check()).updateAvailable).toBe(true)

    // Older same-base canary -> still refused because currentVersion was restored.
    servedFeedYaml = feedYaml('0.23.5+canary.20261129T064533Z')
    expect((await strategy.check()).updateAvailable).toBe(false)

    // Older base version with a newer stamp -> still refused (allowDowngrade = false).
    servedFeedYaml = feedYaml('0.23.4+canary.20261202T000000Z')
    expect((await strategy.check()).updateAvailable).toBe(false)

    // Higher base version -> available.
    servedFeedYaml = feedYaml('0.23.6+canary.20261129T000000Z')
    expect((await strategy.check()).updateAvailable).toBe(true)
    expect(updater.currentVersion.raw).toBe(current)
  })

  it('preserves pinned 0.0.0 channel-build checks without reverting to the installed version', async () => {
    const installed = '0.0.41'
    const pinned = '0.0.42'
    servedFeedYaml = feedYaml(pinned)

    const updater = makeUpdater(installed)

    const strategy = createMacStrategy(
      {
        channel: 'preview',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        feed: {
          url: `http://127.0.0.1:${port}/releases/channel-builds/abc/darwin/latest-mac.yml`,
          channel: 'latest'
        },
        expectedVersion: pinned,
        appVersion: installed,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    const status = await strategy.check()
    expect(status.updateAvailable).toBe(true)
    expect(status.latestTag).toBe(`v${pinned}`)
    expect(updater.currentVersion.raw).toBe('0.0.0')
  })

  it.each([
    ['an older release', '0.28.1', '0.28.0', false],
    ['the same release', '0.28.1', '0.28.1', true],
    ['a newer release', '0.28.1', '0.28.2', true],
    ['an older canary of the same base', '0.23.5+canary.20261201T024413Z', '0.23.5+canary.20261130T232922Z', false],
    ['a newer canary of the same base', '0.23.5+canary.20261130T232922Z', '0.23.5+canary.20261201T024413Z', true],
    ['the stable build a retired preview moves to', '0.0.41', '0.28.1', true]
  ])('answers a pinned channel build that is %s', async (_label, installed, pinned, available) => {
    servedFeedYaml = feedYaml(pinned)

    const strategy = createMacStrategy(
      {
        channel: 'stable',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        feed: {
          url: `http://127.0.0.1:${port}/releases/channel-builds/abc/darwin/stable-mac.yml`,
          channel: 'stable'
        },
        expectedVersion: pinned,
        appVersion: installed,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      makeUpdater(installed)
    )

    expect((await strategy.check()).updateAvailable).toBe(available)
  })
})
