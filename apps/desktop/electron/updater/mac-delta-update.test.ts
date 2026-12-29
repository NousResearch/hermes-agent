import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import http from 'node:http'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { gzipSync } from 'node:zlib'

import { CancellationToken } from 'electron-updater'
import { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'
import { dump } from 'js-yaml'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { previousMapUrls } from './mac-blockmap'
import { CanaryAwareMacUpdater, createMacStrategy } from './mac-client'

vi.mock('electron', () => ({ autoUpdater: {} }))

// MacUpdater requires Electron from CommonJS. Only the native Squirrel handoff is stubbed.
const updaterRequire = createRequire(createRequire(import.meta.url).resolve('electron-updater/package.json'))
const electronPath = updaterRequire.resolve('electron')
const savedElectron = updaterRequire.cache[electronPath]
const native = Object.assign(new EventEmitter(), { setFeedURL: vi.fn() })

beforeAll(() => {
  updaterRequire.cache[electronPath] = { exports: { autoUpdater: native }, loaded: true } as NodeJS.Module
})

afterAll(() => {
  if (savedElectron) {
    updaterRequire.cache[electronPath] = savedElectron
  } else {
    delete updaterRequire.cache[electronPath]
  }
})

function archive(text: string) {
  const bytes = Buffer.from(text)
  const checksums = Array.from(bytes, byte => createHash('sha256').update(Buffer.of(byte)).digest('base64'))
  const file = { name: 'file', offset: 0, checksums, sizes: checksums.map(() => 1) }

  return {
    bytes,
    map: gzipSync(JSON.stringify({ version: '2', files: [file] })),
    sha512: createHash('sha512').update(bytes).digest('base64')
  }
}

const oldZip = archive('abcdefghijklmnop')
const newZip = archive('abcDefghijKlmnop')
const dec10 = '1.0.0+canary.20261210T065530Z'
const dec11 = '1.0.1+canary.20261211T065518Z'
// MacUpdater excludes arm64 artifacts on x64 runners; use a universal fixture there.
const suffix = process.arch === 'arm64' ? '-mac-arm64.zip' : '-mac.zip'
const oldPath = `/releases/tag/canary.20261210T065530Z-v1.0.0/HermesBundled-1.0.0_canary.20261210T065530Z${suffix}`
const newPath = `/releases/tag/canary.20261211T065518Z-v1.0.1/HermesBundled-1.0.1_canary.20261211T065518Z${suffix}`

let dir: string
let cache: string
let server: http.Server
let origin: string
let feed: string
let artifacts: Map<string, Buffer>
let maps: string[]
let ranges: string[]
let full: string[]
let rangeFailure: number | null
let rangeFailures: number
let updaters: CanaryAwareMacUpdater[]
let events: string[]

function serve(req: http.IncomingMessage, res: http.ServerResponse): void {
  const pathname = new URL(req.url!, origin).pathname

  if (pathname.endsWith('.yml')) {
    res.end(feed)

    return
  }

  const data = artifacts.get(pathname)
  const range = req.headers.range

  if (pathname.endsWith('.blockmap')) {
    maps.push(pathname)
  } else if (!range) {
    full.push(pathname)
  }

  if (!data) {
    res.writeHead(404).end()
  } else if (!range) {
    res.end(data)
  } else {
    ranges.push(range)

    if (rangeFailure && ranges.length <= rangeFailures) {
      res.writeHead(rangeFailure, { 'Accept-Ranges': 'bytes' }).end(rangeFailure === 200 ? data : undefined)

      return
    }

    const parts = range
      .slice('bytes='.length)
      .split(',')
      .map(pair => pair.trim().split('-').map(Number))
    const headers = (start: number, end: number) => `bytes ${start}-${end}/${data.length}`

    if (parts.length === 1) {
      const [start, end] = parts[0]
      res.writeHead(206, { 'Content-Range': headers(start, end) }).end(data.subarray(start, end + 1))

      return
    }

    res.writeHead(206, { 'Content-Type': 'multipart/byteranges; boundary=fixture' })

    for (const [start, end] of parts) {
      res.write(`\r\n--fixture\r\nContent-Range: ${headers(start, end)}\r\n\r\n`)
      res.write(data.subarray(start, end + 1))
    }

    res.end('\r\n--fixture--\r\n')
  }
}

beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mac-delta-'))
  cache = path.join(dir, 'updater')
  fs.mkdirSync(cache)
  fs.writeFileSync(path.join(dir, 'app-update.yml'), 'updaterCacheDirName: updater\n')
  maps = []
  full = []
  ranges = []
  rangeFailure = null
  rangeFailures = Infinity
  updaters = []
  events = []
  artifacts = new Map()
  server = http.createServer(serve)
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const address = server.address()

  if (!address || typeof address === 'string') {
    throw new Error('No loopback address')
  }

  origin = `http://127.0.0.1:${address.port}`
})

afterEach(async () => {
  vi.useRealTimers()

  for (const updater of updaters) {
    ;(updater as unknown as { closeServerIfExists(): void }).closeServerIfExists()
  }

  native.removeAllListeners()
  server.closeAllConnections()
  await new Promise<void>(resolve => server.close(() => resolve()))
  fs.rmSync(dir, { recursive: true, force: true })
})

async function update(
  installed: string,
  version: string,
  url: string,
  previousTags?: Record<string, string>,
  token?: CancellationToken
) {
  const updater = new CanaryAwareMacUpdater({
    version: installed,
    name: 'Hermes',
    isPackaged: true,
    appUpdateConfigPath: path.join(dir, 'app-update.yml'),
    userDataPath: dir,
    baseCachePath: dir,
    whenReady: async () => undefined,
    relaunch: vi.fn(),
    quit: vi.fn(),
    onQuit: vi.fn()
  })
  updaters.push(updater)
  // Use the real executor (including full-download checksum verification) over Node loopback.
  const executor = Object.assign(new ElectronHttpExecutor(), {
    createRequest(options: http.RequestOptions, callback: (response: http.IncomingMessage) => void) {
      const request = http.request(options, callback)
      // Electron emits 'close' once the request is sent, before the response arrives.
      request.once('finish', () => request.emit('close'))

      return request
    }
  })
  Object.assign(updater, {
    httpExecutor: executor,
    createProviderRuntimeOptions: () => ({ isUseMultipleRangeRequest: true, platform: 'darwin', executor })
  })
  updater.logger = null
  updater.on('error', () => events.push('error'))
  updater.on('update-cancelled', () => events.push('update-cancelled'))
  const strategy = createMacStrategy(
    {
      appVersion: installed,
      channel: version.includes('+canary.') ? 'canary' : 'stable',
      light: false,
      feedBaseUrl: origin,
      log: vi.fn(),
      emitProgress: vi.fn(),
      beforeInstall: vi.fn(),
      onInstallFailure: vi.fn()
    },
    updater
  )
  const zip = url === oldPath ? oldZip : newZip
  feed = dump({ version, files: [{ url, sha512: zip.sha512, size: zip.bytes.length }], previousTags })
  expect(await strategy.check()).toMatchObject({ updateAvailable: true, latestTag: `v${version}` })
  await updater.downloadUpdate(token)
  expect(fs.readFileSync(path.join(cache, 'update.zip'))).toEqual(zip.bytes)
}

describe('macOS ZIP updates through the real generic provider', () => {
  it.each([
    ['absent', null],
    ['warm', oldZip.map],
    ['wrong size', archive('short').map],
    ['unreadable', Buffer.of(0)]
  ] as const)('uses the Dec 10 → 11 Canary paths (map: %s)', async (state, map) => {
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)

    if (map) {
      fs.writeFileSync(path.join(cache, 'current.blockmap'), map)
    }

    artifacts.set(`${oldPath}.blockmap`, oldZip.map)
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    artifacts.set(newPath, newZip.bytes)
    await update(dec10, dec11, newPath)
    expect(maps).toEqual(state === 'warm' ? [`${newPath}.blockmap`] : [`${newPath}.blockmap`, `${oldPath}.blockmap`])
    expect(full).toEqual([])
    expect(ranges).toEqual(['bytes=3-3, 10-10'])
    expect(fs.readFileSync(path.join(cache, 'current.blockmap'))).toEqual(newZip.map)
  })

  it('seeds the cache on the first full ZIP after a DMG and reuses it even if the old map is gone', async () => {
    artifacts.set(oldPath, oldZip.bytes)
    artifacts.set(`${oldPath}.blockmap`, oldZip.map)
    await update('0.23.6+canary.20261204T064749Z', dec10, oldPath)
    expect(fs.readFileSync(path.join(cache, 'current.blockmap'))).toEqual(oldZip.map)
    artifacts.clear()
    artifacts.set(newPath, newZip.bytes)
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    await update(dec10, dec11, newPath)
    expect(full).toEqual([oldPath])
    expect(maps).toEqual([`${oldPath}.blockmap`, `${newPath}.blockmap`])
    expect(ranges).toHaveLength(1)
  })

  it.each([
    ['rc.2-v1.0.1', 'rc.2-v1.0.1'],
    ['v1.0.1', undefined],
    ['v1.0.1', '../escape'],
    ['v1.0.1', 'rc.3-v1.0.2']
  ])('selects the installed stable archive %s with history %s', async (tag, history) => {
    const old = `/releases/tag/${tag}/HermesBundled-1.0.1${suffix}`
    const next = `/releases/tag/rc.3-v1.0.2/HermesBundled-1.0.2${suffix}`
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    artifacts.set(`${old}.blockmap`, oldZip.map)
    artifacts.set(`${next}.blockmap`, newZip.map)
    artifacts.set(next, newZip.bytes)
    await update('1.0.1', '1.0.2', next, history ? { '1.0.1': history } : undefined)
    expect(maps).toEqual([`${next}.blockmap`, `${old}.blockmap`])
    expect(full).toEqual([])
  })

  it('tries the encoded legacy + filename when the previous release predates _canary', async () => {
    const old = `/releases/tag/canary.20261204T064749Z-v0.23.6/HermesBundled-0.23.6%2Bcanary.20261204T064749Z${suffix}`
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    artifacts.set(`${old}.blockmap`, oldZip.map)
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    artifacts.set(newPath, newZip.bytes)
    await update('0.23.6+canary.20261204T064749Z', dec11, newPath)
    expect(maps).toEqual([`${newPath}.blockmap`, `${old.replace('%2B', '_')}.blockmap`, `${old}.blockmap`])
    expect(full).toEqual([])
  })

  it.each(['+', '%2B'])('reconstructs a same-base legacy Canary with %s filenames', async separator => {
    const old = `/releases/tag/canary.20261203T070141Z-v0.23.6/HermesLight-0.23.6${separator}canary.20261203T070141Z${suffix}`
    const next = `/releases/tag/canary.20261204T064749Z-v0.23.6/HermesLight-0.23.6${separator}canary.20261204T064749Z${suffix}`
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    artifacts.set(`${old}.blockmap`, oldZip.map)
    artifacts.set(`${next}.blockmap`, newZip.map)
    artifacts.set(next, newZip.bytes)
    await update('0.23.6+canary.20261203T070141Z', '0.23.6+canary.20261204T064749Z', next)
    expect(maps).toEqual([`${next}.blockmap`, `${old}.blockmap`])
    expect(full).toEqual([])
  })

  it('rewrites the production ARM64 archive and filename, not the host, prefix or query', () => {
    const url = new URL(
      'https://updates.example/prefix/releases/tag/canary.20261211T065518Z-v1.0.1/HermesBundled-1.0.1_canary.20261211T065518Z-mac-arm64.zip?build=1.0.1'
    )
    expect(previousMapUrls(url, dec10, { version: dec11 }, null)[0].href).toBe(
      'https://updates.example/prefix/releases/tag/canary.20261210T065530Z-v1.0.0/HermesBundled-1.0.0_canary.20261210T065530Z-mac-arm64.zip.blockmap?build=1.0.1'
    )
  })

  it.each([
    ['missing previous map', null],
    ['rejected ranges', 431],
    ['ignored ranges', 200],
    ['corrupt base', null]
  ] as const)('falls back to a verified full ZIP on %s', async (reason, status) => {
    const base = reason === 'corrupt base' ? Buffer.alloc(oldZip.bytes.length) : oldZip.bytes
    fs.writeFileSync(path.join(cache, 'update.zip'), base)

    if (reason !== 'missing previous map') {
      fs.writeFileSync(path.join(cache, 'current.blockmap'), oldZip.map)
    }

    rangeFailure = status
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    artifacts.set(newPath, newZip.bytes)
    await update(dec10, dec11, newPath)
    expect(full).toEqual([newPath])
    expect(ranges).toHaveLength({ 'missing previous map': 0, 'ignored ranges': 3 }[reason as string] ?? 1)
    expect(fs.readFileSync(path.join(cache, 'current.blockmap'))).toEqual(newZip.map)
  })

  it('retries the delta when the server ignores one range request', async () => {
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    fs.writeFileSync(path.join(cache, 'current.blockmap'), oldZip.map)
    rangeFailure = 200
    rangeFailures = 1
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    artifacts.set(newPath, newZip.bytes)
    await update(dec10, dec11, newPath)
    expect(ranges).toHaveLength(2)
    expect(full).toEqual([])
  })

  it.each(['cancel', 'timeout'])('closes a stalled blockmap request on %s', async action => {
    const token = new CancellationToken()
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    artifacts.set(newPath, newZip.bytes)
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    let closed = false
    server.removeAllListeners('request')
    server.on('request', (req, res) => {
      if (!req.url!.endsWith('.blockmap')) {
        serve(req, res)

        return
      }

      res.once('close', () => {
        closed = true
      })

      if (action === 'cancel') {
        token.cancel()
      } else {
        vi.advanceTimersByTime(60_001)
      }
    })

    const result = update(dec10, dec11, newPath, undefined, token)

    if (action === 'cancel') {
      await expect(result).rejects.toThrow(/cancel/i)
      expect(full).toEqual([])
    } else {
      await result
      expect(full).toEqual([newPath])
    }

    await vi.waitFor(() => expect(closed).toBe(true))
  })

  it.each(['cancel', 'timeout'])('stops a stalled range on %s, retrying only timeouts', async action => {
    const token = new CancellationToken()
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    fs.writeFileSync(path.join(cache, 'current.blockmap'), oldZip.map)
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    artifacts.set(newPath, newZip.bytes)
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    let closed = false
    server.removeAllListeners('request')
    server.on('request', (req, res) => {
      if (!req.headers.range) {
        serve(req, res)

        return
      }

      res.once('close', () => {
        closed = true
      })
      if (action === 'cancel') {
        token.cancel()
      } else {
        vi.advanceTimersByTime(120_001)
      }
    })

    const result = update(dec10, dec11, newPath, undefined, token)

    if (action === 'cancel') {
      await expect(result).rejects.toThrow(/cancel/i)
      expect(full).toEqual([])
      expect(events).toEqual(['update-cancelled'])
    } else {
      await result
      expect(full).toEqual([newPath])
    }

    await vi.waitFor(() => expect(closed).toBe(true))
  })

  it('falls back on a checksum mismatch and does not accept a corrupt full ZIP either', async () => {
    fs.writeFileSync(path.join(cache, 'update.zip'), Buffer.alloc(oldZip.bytes.length))
    fs.writeFileSync(path.join(cache, 'current.blockmap'), oldZip.map)
    artifacts.set(`${newPath}.blockmap`, newZip.map)
    artifacts.set(newPath, oldZip.bytes)
    await expect(update(dec10, dec11, newPath)).rejects.toMatchObject({ code: 'ERR_CHECKSUM_MISMATCH' })
    expect(full).toEqual([newPath])
    expect(ranges).toHaveLength(1)
    expect(fs.readFileSync(path.join(cache, 'current.blockmap'))).toEqual(oldZip.map)
  })

  it('does not promote an invalid map or leave the previous map beside a full replacement', async () => {
    fs.writeFileSync(path.join(cache, 'update.zip'), oldZip.bytes)
    fs.writeFileSync(path.join(cache, 'current.blockmap'), oldZip.map)
    artifacts.set(`${newPath}.blockmap`, archive('short').map)
    artifacts.set(newPath, newZip.bytes)
    await update(dec10, dec11, newPath)
    expect(full).toEqual([newPath])
    expect(fs.existsSync(path.join(cache, 'current.blockmap'))).toBe(false)
  })
})
