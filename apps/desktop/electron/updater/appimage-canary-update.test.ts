import fs from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'

import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AppImageStrategy } from './appimage'
import { RelaunchingAppImageUpdater } from './appimage-client'
import { isNewerSameBaseCanary } from './canary-version'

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
let savedAppImage: string | undefined
let server: http.Server
let port: number
let servedFeedYaml: string

function feedYaml(version: string): string {
  const filename = `HermesBundled-${version.replace(/\+/g, '_')}-linux-x86_64.AppImage`

  return [
    `version: ${version}`,
    'files:',
    `  - url: /releases/tag/canary/${filename}`,
    '    sha512: AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==',
    '    size: 1234',
    `path: /releases/tag/canary/${filename}`,
    'sha512: AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==',
    "releaseDate: '2026-11-29T06:45:33.000Z'",
    ''
  ].join('\n')
}

function makeUpdater(currentVersion: string, channel: 'canary' | 'stable' = 'canary'): RelaunchingAppImageUpdater {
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

  const updater = new RelaunchingAppImageUpdater(vi.fn(), app)
  Object.assign(updater, { httpExecutor: new LoopbackHttpExecutor() })
  updater.autoDownload = false
  updater.autoInstallOnAppQuit = false
  updater.channel = channel
  updater.allowPrerelease = channel === 'canary'
  updater.allowDowngrade = false
  updater.setFeedURL({
    provider: 'generic',
    url: `http://127.0.0.1:${port}/releases/linux/${channel}/`,
    channel
  })

  return updater
}

beforeEach(async (): Promise<void> => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-canary-check-'))
  savedAppImage = process.env.APPIMAGE
  process.env.APPIMAGE = path.join(dir, 'HermesBundled-0.23.5+canary.20261128T064458Z-linux-x86_64.AppImage')
  servedFeedYaml = ''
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
  if (savedAppImage === undefined) {
    delete process.env.APPIMAGE
  } else {
    process.env.APPIMAGE = savedAppImage
  }

  await new Promise<void>(resolve => {
    server.closeAllConnections()
    server.close(() => resolve())
  })
  fs.rmSync(dir, { recursive: true, force: true })
})

describe('isNewerSameBaseCanary', () => {
  it('accepts strictly newer canary stamps on the same base version and rejects equal, older, or non-canary metadata', () => {
    expect(isNewerSameBaseCanary('0.23.5+canary.20261128T064458Z', '0.23.5+canary.20261129T064533Z')).toBe(true)
    expect(isNewerSameBaseCanary('0.23.5+canary.20261129T064533Z', '0.23.5+canary.20261128T064458Z')).toBe(false)
    expect(isNewerSameBaseCanary('0.23.5+canary.20261128T064458Z', '0.23.5+canary.20261128T064458Z')).toBe(false)
    expect(isNewerSameBaseCanary('0.23.5+canary.20261128T064458Z', '0.23.6+canary.20261129T064533Z')).toBe(false)
    expect(isNewerSameBaseCanary('0.23.5', '0.23.5+canary.20261129T064533Z')).toBe(false)
    expect(isNewerSameBaseCanary('0.23.5+local.1', '0.23.5+local.2')).toBe(false)
  })
})

describe('real electron-updater same-base canary checks (#161393)', () => {
  it('offers an update when a newer canary shares the same base version', async () => {
    const current = '0.23.5+canary.20261128T064458Z'
    const newer = '0.23.5+canary.20261129T064533Z'
    servedFeedYaml = feedYaml(newer)

    const updater = makeUpdater(current, 'canary')

    const strategy = new AppImageStrategy({
      updater,
      channel: 'canary',
      appVersion: current,
      appImage: path.join(dir, `HermesBundled-${current}-linux-x86_64.AppImage`),
      feedUrl: `http://127.0.0.1:${port}/releases/linux/canary/`,
      beforeInstall: async () => undefined,
      onInstallFailure: async () => undefined,
      emitProgress: vi.fn()
    })

    const status = await strategy.check()
    expect(status.updateAvailable).toBe(true)
    expect(status.latestTag).toBe(`v${newer}`)
    // currentVersion is restored after the check instead of remaining pinned at 0.0.0.
    expect(updater.currentVersion.raw).toBe(current)
  })

  it('refuses older and equal same-base canary stamps (never downgrades or loops)', async () => {
    const current = '0.23.5+canary.20261129T064533Z'
    const older = '0.23.5+canary.20261128T064458Z'
    const updater = makeUpdater(current, 'canary')

    servedFeedYaml = feedYaml(older)
    const olderRes = await updater.checkForUpdates()
    expect(olderRes?.isUpdateAvailable).toBe(false)

    servedFeedYaml = feedYaml(current)
    const equalRes = await updater.checkForUpdates()
    expect(equalRes?.isUpdateAvailable).toBe(false)
  })

  it('keeps normal SemVer ordering and never leaks a temporary version across consecutive checks', async () => {
    const current = '0.23.5+canary.20261128T064458Z'
    const updater = makeUpdater(current, 'canary')

    // First check sees a newer same-base canary -> available.
    servedFeedYaml = feedYaml('0.23.5+canary.20261129T064533Z')
    expect((await updater.checkForUpdates())?.isUpdateAvailable).toBe(true)

    // Second check sees an older same-base canary -> still refused because currentVersion was restored.
    servedFeedYaml = feedYaml('0.23.5+canary.20261127T064458Z')
    expect((await updater.checkForUpdates())?.isUpdateAvailable).toBe(false)

    // Third check sees an older base version with a newer stamp -> still refused (allowDowngrade=false).
    servedFeedYaml = feedYaml('0.23.4+canary.20261130T064533Z')
    expect((await updater.checkForUpdates())?.isUpdateAvailable).toBe(false)

    // Fourth check sees a higher base version -> available.
    servedFeedYaml = feedYaml('0.23.6+canary.20261127T000000Z')
    expect((await updater.checkForUpdates())?.isUpdateAvailable).toBe(true)
  })
})
