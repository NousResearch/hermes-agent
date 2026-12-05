import crypto from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import zlib from 'node:zlib'

import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import type { DownloadUpdateOptions } from 'electron-updater/out/AppUpdater'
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
const { CancellationToken, HttpExecutor } = updaterRequire('builder-util-runtime') as {
  CancellationToken: new () => DownloadUpdateOptions['cancellationToken']
  HttpExecutor: new () => {
    createRequest(options: http.RequestOptions, callback: (response: http.IncomingMessage) => void): http.ClientRequest
  }
}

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
import {
  cachePendingBlockMap,
  extractPreviousTags,
  parseMultipartBoundary,
  partitionMultipartBatches,
  type RangeHttpExecutor,
  resolveOldMacBlockMapUrl,
  runMacDifferentialDownload
} from './mac-differential'

class NodeLoopbackHttpExecutor extends HttpExecutor {
  createRequest(options: http.RequestOptions, callback: (response: http.IncomingMessage) => void): http.ClientRequest {
    return http.request({ ...options, hostname: options.hostname ?? '127.0.0.1' }, callback)
  }

  async download(url: URL, destination: string): Promise<string> {
    return new Promise<string>((resolve, reject): void => {
      const req = http.get({ hostname: url.hostname, port: url.port, path: `${url.pathname}${url.search}` }, res => {
        if ((res.statusCode ?? 500) >= 400) {
          res.resume()
          reject(new Error(`HTTP ${res.statusCode} for ${url.href}`))

          return
        }

        const out = fs.createWriteStream(destination)
        res.pipe(out)
        out.on('finish', () => resolve(destination))
        out.on('error', reject)
      })

      req.on('error', reject)
    })
  }
}

/** Keeps each range request by its Range header, so a test can read how many bytes its socket has taken in. */
class RecordingLoopbackHttpExecutor extends NodeLoopbackHttpExecutor {
  readonly requests = new Map<string, http.ClientRequest>()

  createRequest(options: http.RequestOptions, callback: (response: http.IncomingMessage) => void): http.ClientRequest {
    const request = super.createRequest(options, callback)
    // The range code always passes a header object, never the raw [name, value] array form.
    const range = (options.headers as http.OutgoingHttpHeaders | undefined)?.Range

    if (typeof range === 'string') {
      this.requests.set(range, request)
    }

    return request
  }
}

interface SyntheticZip {
  bytes: Buffer
  blockMapGz: Buffer
  sha512: string
}

function buildSyntheticZip(blockCount: number, mutatedBlocks: Record<number, number>, blockSize = 4096): SyntheticZip {
  const blocks: Buffer[] = []
  const sizes: number[] = []
  const checksums: string[] = []

  for (let i = 0; i < blockCount; i++) {
    const fill = mutatedBlocks[i] ?? i % 251
    const buf = Buffer.alloc(blockSize, fill)
    buf.writeUInt32BE(i, 0)
    buf.writeUInt32BE(fill, 4)
    blocks.push(buf)
    sizes.push(blockSize)
    checksums.push(crypto.createHash('sha256').update(buf).digest('base64'))
  }

  const bytes = Buffer.concat(blocks)
  const sha512 = crypto.createHash('sha512').update(bytes).digest('base64')
  const blockMap = { version: '2', files: [{ name: 'file', offset: 0, checksums, sizes }] }
  const blockMapGz = zlib.gzipSync(Buffer.from(JSON.stringify(blockMap)))

  return { bytes, blockMapGz, sha512 }
}

type MultiRangePolicy =
  | { kind: 'multipart'; maxRanges: number; maxHeaderBytes: number; leadingCrlf?: boolean }
  | { kind: 'reject'; statusCode: 400 | 501 }
  | { kind: 'ignore-to-200' }

interface ServerStats {
  multiRangeRequests: number
  singleRangeRequests: number
  fullDownloads: number
  zipBytesServed: number
  maxRangesInOneRequest: number
  maxRangeHeaderBytes: number
  blockMapRequests: string[]
  blockMap404s: string[]
}

let dir: string
let server: http.Server
let port: number
let stats: ServerStats
let servedFeeds: Map<string, string>
let servedArtifacts: Map<string, Buffer>
let multiRangePolicy: MultiRangePolicy
/** Answers any request itself (returns true) before the default routes. */
let requestHook: ((reqPath: string, res: http.ServerResponse) => boolean) | null
/** Answers a single-range request itself (returns true) instead of the default 206. */
let singleRangeHook: ((start: number, req: http.IncomingMessage, res: http.ServerResponse) => boolean) | null
let activeUpdaters: CanaryAwareMacUpdater[]

function parseByteRanges(header: string, totalLength: number): Array<{ start: number; end: number }> | null {
  if (!header.startsWith('bytes=')) {
    return null
  }

  const specs = header
    .slice('bytes='.length)
    .split(',')
    .map(s => s.trim())
    .filter(Boolean)

  if (specs.length === 0) {
    return null
  }

  const ranges: Array<{ start: number; end: number }> = []

  for (const spec of specs) {
    const match = /^(\d+)-(\d+)$/.exec(spec)

    if (!match) {
      return null
    }

    const start = Number(match[1])
    const end = Number(match[2])

    if (start > end || end >= totalLength) {
      return null
    }

    ranges.push({ start, end })
  }

  return ranges
}

function buildMultipartBody(
  data: Buffer,
  ranges: Array<{ start: number; end: number }>,
  boundary: string,
  leadingCrlf: boolean
): Buffer {
  const chunks: Buffer[] = []

  if (leadingCrlf) {
    chunks.push(Buffer.from('\r\n'))
  }

  for (const { start, end } of ranges) {
    chunks.push(
      Buffer.from(
        `--${boundary}\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes ${start}-${end}/${data.length}\r\n\r\n`
      ),
      data.subarray(start, end + 1),
      Buffer.from('\r\n')
    )
  }

  chunks.push(Buffer.from(`--${boundary}--\r\n`))

  return Buffer.concat(chunks)
}

function feedYaml(version: string, tag: string, zip: SyntheticZip, previousTags?: Record<string, string>): string {
  // Omit "arm64" so MacUpdater.filterFilesForArch keeps the entry on both x64 CI and arm64 hosts.
  const filename = `HermesBundled-${version}-mac.zip`
  const lines = [
    `version: ${version}`,
    'files:',
    `  - url: /releases/tag/${tag}/${filename}`,
    `    sha512: ${zip.sha512}`,
    `    size: ${zip.bytes.length}`,
    `path: /releases/tag/${tag}/${filename}`,
    `sha512: ${zip.sha512}`,
    "releaseDate: '2026-12-04T07:38:05.000Z'"
  ]

  if (previousTags && Object.keys(previousTags).length > 0) {
    lines.push('previousTags:')

    for (const [ver, prevTag] of Object.entries(previousTags)) {
      lines.push(`  '${ver}': ${prevTag}`)
    }
  }

  lines.push('')

  return lines.join('\n')
}

function makeUpdater(
  currentVersion: string,
  cacheRoot: string,
  channel: 'canary' | 'stable'
): { updater: CanaryAwareMacUpdater; cacheDir: string } {
  const resourcesDir = path.join(dir, `resources-${crypto.randomBytes(4).toString('hex')}`)
  const cacheDirName = `hermes-mac-test-${channel}`
  fs.mkdirSync(resourcesDir, { recursive: true })
  fs.writeFileSync(
    path.join(resourcesDir, 'app-update.yml'),
    [
      'provider: generic',
      `url: http://127.0.0.1:${port}/releases/darwin/${channel}/`,
      `channel: ${channel}`,
      `updaterCacheDirName: ${cacheDirName}`,
      ''
    ].join('\n')
  )

  const app: AppAdapter = {
    version: currentVersion,
    name: 'Hermes',
    isPackaged: true,
    appUpdateConfigPath: path.join(resourcesDir, 'app-update.yml'),
    userDataPath: cacheRoot,
    baseCachePath: cacheRoot,
    whenReady: async () => undefined,
    relaunch: vi.fn(),
    quit: vi.fn(),
    onQuit: vi.fn()
  }

  const httpExecutor = new NodeLoopbackHttpExecutor()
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

  return { updater, cacheDir: path.join(cacheRoot, cacheDirName) }
}

beforeEach(async (): Promise<void> => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mac-delta-update-'))
  stats = {
    multiRangeRequests: 0,
    singleRangeRequests: 0,
    fullDownloads: 0,
    zipBytesServed: 0,
    maxRangesInOneRequest: 0,
    maxRangeHeaderBytes: 0,
    blockMapRequests: [],
    blockMap404s: []
  }
  servedFeeds = new Map()
  servedArtifacts = new Map()
  multiRangePolicy = { kind: 'multipart', maxRanges: 499, maxHeaderBytes: 8192, leadingCrlf: true }
  requestHook = null
  singleRangeHook = null
  activeUpdaters = []
  nativeUpdater.removeAllListeners()
  nativeUpdater.setFeedURL.mockClear()

  server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '').split('?')[0]

    if (requestHook?.(reqPath, res)) {
      return
    }

    if (reqPath.endsWith('.yml')) {
      const yaml = servedFeeds.get(reqPath)

      if (!yaml) {
        res.writeHead(404)
        res.end('feed not found')

        return
      }

      res.writeHead(200, { 'Content-Type': 'application/yaml' })
      res.end(yaml)

      return
    }

    if (reqPath.endsWith('.blockmap')) {
      stats.blockMapRequests.push(reqPath)
      const data = servedArtifacts.get(reqPath)

      if (!data) {
        stats.blockMap404s.push(reqPath)
        res.writeHead(404)
        res.end('blockmap not found')

        return
      }

      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': String(data.length) })
      res.end(data)

      return
    }

    const artifact = servedArtifacts.get(reqPath)

    if (!artifact) {
      res.writeHead(404)
      res.end('artifact not found')

      return
    }

    const range = req.headers.range

    if (!range) {
      stats.fullDownloads += 1
      stats.zipBytesServed += artifact.length
      res.writeHead(200, {
        'Content-Type': 'application/zip',
        'Content-Length': String(artifact.length),
        'Accept-Ranges': 'bytes'
      })
      res.end(artifact)

      return
    }

    const ranges = parseByteRanges(range, artifact.length)

    if (!ranges) {
      res.writeHead(416)
      res.end('invalid range')

      return
    }

    stats.maxRangesInOneRequest = Math.max(stats.maxRangesInOneRequest, ranges.length)
    stats.maxRangeHeaderBytes = Math.max(stats.maxRangeHeaderBytes, range.length)

    if (ranges.length === 1 && singleRangeHook?.(ranges[0].start, req, res)) {
      return
    }

    if (ranges.length === 1) {
      const { start, end } = ranges[0]
      const slice = artifact.subarray(start, end + 1)
      stats.singleRangeRequests += 1
      stats.zipBytesServed += slice.length
      res.writeHead(206, {
        'Content-Type': 'application/zip',
        'Content-Range': `bytes ${start}-${end}/${artifact.length}`,
        'Content-Length': String(slice.length),
        'Accept-Ranges': 'bytes'
      })
      res.end(slice)

      return
    }

    stats.multiRangeRequests += 1

    if (multiRangePolicy.kind === 'reject') {
      res.writeHead(multiRangePolicy.statusCode, { 'Content-Type': 'text/plain' })
      res.end('multi-range rejected')

      return
    }

    if (
      multiRangePolicy.kind === 'ignore-to-200' ||
      ranges.length > multiRangePolicy.maxRanges ||
      range.length > multiRangePolicy.maxHeaderBytes
    ) {
      res.writeHead(200, {
        'Content-Type': 'application/zip',
        'Content-Length': String(artifact.length),
        'Accept-Ranges': 'bytes'
      })
      res.end(artifact)

      return
    }

    const boundary = '92878ac939b94eca'
    const body = buildMultipartBody(artifact, ranges, boundary, multiRangePolicy.leadingCrlf !== false)
    const rangeBytes = ranges.reduce((sum, r) => sum + (r.end - r.start + 1), 0)
    stats.zipBytesServed += rangeBytes
    res.writeHead(206, {
      'Content-Type': `multipart/byteranges; boundary=${boundary}`,
      'Content-Length': String(body.length),
      'Accept-Ranges': 'bytes'
    })
    res.end(body)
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

describe('macOS differential .zip.blockmap updates across tag-scoped URLs and CDN/R2 range policies', () => {
  it('resolves canary tag-scoped old blockmap when cached current.blockmap is absent', async () => {
    const oldVer = '0.23.6+canary.20261203T070141Z'
    const newVer = '0.23.6+canary.20261204T064749Z'
    const oldTag = 'canary.20261203T070141Z-v0.23.6'
    const newTag = 'canary.20261204T064749Z-v0.23.6'

    const oldZip = buildSyntheticZip(64, {})
    const newZip = buildSyntheticZip(64, { 4: 201, 22: 202, 51: 203 })

    servedArtifacts.set(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`, oldZip.blockMapGz)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip`, newZip.bytes)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip.blockmap`, newZip.blockMapGz)
    servedFeeds.set('/releases/darwin/canary/canary-mac.yml', feedYaml(newVer, newTag, newZip))

    const cacheRoot = path.join(dir, 'cache-canary')
    const { updater, cacheDir } = makeUpdater(oldVer, cacheRoot, 'canary')
    fs.mkdirSync(cacheDir, { recursive: true })
    fs.writeFileSync(path.join(cacheDir, 'update.zip'), oldZip.bytes)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: oldVer,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    expect((await strategy.check()).updateAvailable).toBe(true)
    await updater.downloadUpdate()

    expect(stats.blockMap404s).toEqual([])
    expect(stats.fullDownloads).toBe(0)
    expect(stats.multiRangeRequests).toBeGreaterThanOrEqual(1)
    expect(stats.zipBytesServed).toBeLessThan(newZip.bytes.length / 4)
    expect(fs.readFileSync(path.join(cacheDir, 'update.zip'))).toEqual(newZip.bytes)
  })

  it('resolves stable rc.N tag-scoped old blockmap via feed previousTags when cached current.blockmap is absent', async () => {
    const oldVer = '0.23.7'
    const newVer = '0.23.8'
    const oldTag = 'rc.2-v0.23.7'
    const newTag = 'rc.5-v0.23.8'

    const oldZip = buildSyntheticZip(64, {})
    const newZip = buildSyntheticZip(64, { 1: 191, 30: 192 })

    servedArtifacts.set(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`, oldZip.blockMapGz)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip`, newZip.bytes)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip.blockmap`, newZip.blockMapGz)
    servedFeeds.set(
      '/releases/darwin/stable/stable-mac.yml',
      feedYaml(newVer, newTag, newZip, { [oldVer]: oldTag, '0.22.0': 'rc.3-v0.22.0' })
    )

    const cacheRoot = path.join(dir, 'cache-stable')
    const { updater, cacheDir } = makeUpdater(oldVer, cacheRoot, 'stable')
    fs.mkdirSync(cacheDir, { recursive: true })
    fs.writeFileSync(path.join(cacheDir, 'update.zip'), oldZip.bytes)

    const strategy = createMacStrategy(
      {
        channel: 'stable',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: oldVer,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    expect((await strategy.check()).updateAvailable).toBe(true)
    await updater.downloadUpdate()

    expect(stats.blockMap404s).toEqual([])
    expect(stats.fullDownloads).toBe(0)
    expect(stats.zipBytesServed).toBeLessThan(newZip.bytes.length / 4)
    expect(fs.readFileSync(path.join(cacheDir, 'update.zip'))).toEqual(newZip.bytes)
  })

  it('caches current.blockmap on update #1 full download so update #2 runs differentially without fetching the old blockmap', async () => {
    const v1 = '0.23.6'
    const v2 = '0.23.7'
    const v3 = '0.23.8'
    const tag2 = 'rc.2-v0.23.7'
    const tag3 = 'rc.7-v0.23.8'

    const zip2 = buildSyntheticZip(64, {})
    const zip3 = buildSyntheticZip(64, { 10: 211, 40: 212 })

    const cacheRoot = path.join(dir, 'cache-dmg-to-u2')

    servedArtifacts.set(`/releases/tag/${tag2}/HermesBundled-${v2}-mac.zip`, zip2.bytes)
    servedArtifacts.set(`/releases/tag/${tag2}/HermesBundled-${v2}-mac.zip.blockmap`, zip2.blockMapGz)
    servedFeeds.set('/releases/darwin/stable/stable-mac.yml', feedYaml(v2, tag2, zip2))

    const run1 = makeUpdater(v1, cacheRoot, 'stable')

    const strategy1 = createMacStrategy(
      {
        channel: 'stable',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: v1,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      run1.updater
    )

    expect((await strategy1.check()).updateAvailable).toBe(true)
    await run1.updater.downloadUpdate()
    expect(stats.fullDownloads).toBe(1)
    expect(fs.existsSync(path.join(run1.cacheDir, 'update.zip'))).toBe(true)
    expect(fs.existsSync(path.join(run1.cacheDir, 'current.blockmap'))).toBe(true)

    servedArtifacts.delete(`/releases/tag/${tag2}/HermesBundled-${v2}-mac.zip.blockmap`)
    servedArtifacts.set(`/releases/tag/${tag3}/HermesBundled-${v3}-mac.zip`, zip3.bytes)
    servedArtifacts.set(`/releases/tag/${tag3}/HermesBundled-${v3}-mac.zip.blockmap`, zip3.blockMapGz)
    servedFeeds.set('/releases/darwin/stable/stable-mac.yml', feedYaml(v3, tag3, zip3))

    stats = {
      multiRangeRequests: 0,
      singleRangeRequests: 0,
      fullDownloads: 0,
      zipBytesServed: 0,
      maxRangesInOneRequest: 0,
      maxRangeHeaderBytes: 0,
      blockMapRequests: [],
      blockMap404s: []
    }

    const run2 = makeUpdater(v2, cacheRoot, 'stable')

    const strategy2 = createMacStrategy(
      {
        channel: 'stable',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: v2,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      run2.updater
    )

    expect((await strategy2.check()).updateAvailable).toBe(true)
    await run2.updater.downloadUpdate()

    expect(stats.blockMap404s).toEqual([])
    expect(stats.blockMapRequests).toEqual([`/releases/tag/${tag3}/HermesBundled-${v3}-mac.zip.blockmap`])
    expect(stats.fullDownloads).toBe(0)
    expect(stats.zipBytesServed).toBeLessThan(zip3.bytes.length / 4)
    expect(fs.readFileSync(path.join(run2.cacheDir, 'update.zip'))).toEqual(zip3.bytes)
  })

  it('bounds multipart range batch size under Cloudflare 499-range and Nginx 8 KiB header limits', async () => {
    const mutated: Record<number, number> = {}

    for (let i = 0; i < 1040; i += 2) {
      mutated[i] = 220
    }

    const oldZip = buildSyntheticZip(1040, {}, 512)
    const newZip = buildSyntheticZip(1040, mutated, 512)
    const oldVer = '0.23.6+canary.20261203T070141Z'
    const newVer = '0.23.6+canary.20261204T064749Z'
    const oldTag = 'canary.20261203T070141Z-v0.23.6'
    const newTag = 'canary.20261204T064749Z-v0.23.6'

    servedArtifacts.set(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`, oldZip.blockMapGz)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip`, newZip.bytes)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip.blockmap`, newZip.blockMapGz)
    servedFeeds.set('/releases/darwin/canary/canary-mac.yml', feedYaml(newVer, newTag, newZip))

    multiRangePolicy = { kind: 'multipart', maxRanges: 499, maxHeaderBytes: 8192, leadingCrlf: true }

    const cacheRoot = path.join(dir, 'cache-cf-cap')
    const { updater, cacheDir } = makeUpdater(oldVer, cacheRoot, 'canary')
    fs.mkdirSync(cacheDir, { recursive: true })
    fs.writeFileSync(path.join(cacheDir, 'update.zip'), oldZip.bytes)
    fs.writeFileSync(path.join(cacheDir, 'current.blockmap'), oldZip.blockMapGz)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: oldVer,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    expect((await strategy.check()).updateAvailable).toBe(true)
    await updater.downloadUpdate()

    expect(stats.fullDownloads).toBe(0)
    expect(stats.multiRangeRequests).toBeGreaterThanOrEqual(4)
    expect(stats.maxRangesInOneRequest).toBeLessThanOrEqual(200)
    expect(stats.maxRangeHeaderBytes).toBeLessThan(8192)
    expect(fs.readFileSync(path.join(cacheDir, 'update.zip'))).toEqual(newZip.bytes)
  })

  it.each<[string, MultiRangePolicy]>([
    ['HTTP 400 (direct R2)', { kind: 'reject', statusCode: 400 }],
    ['HTTP 501 (GitHub Releases)', { kind: 'reject', statusCode: 501 }],
    ['HTTP 200 full body (proxy ignoring multi-range)', { kind: 'ignore-to-200' }]
  ])(
    'falls back to single-range 206 instead of full ZIP download when multipart returns %s',
    async (_label, policy) => {
      const oldVer = '0.23.6+canary.20261203T070141Z'
      const newVer = '0.23.6+canary.20261204T064749Z'
      const oldTag = 'canary.20261203T070141Z-v0.23.6'
      const newTag = 'canary.20261204T064749Z-v0.23.6'

      const oldZip = buildSyntheticZip(64, {})
      const newZip = buildSyntheticZip(64, { 3: 181, 19: 182, 47: 183, 60: 184 })

      servedArtifacts.set(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`, oldZip.blockMapGz)
      servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip`, newZip.bytes)
      servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip.blockmap`, newZip.blockMapGz)
      servedFeeds.set('/releases/darwin/canary/canary-mac.yml', feedYaml(newVer, newTag, newZip))
      multiRangePolicy = policy

      const cacheRoot = path.join(dir, 'cache-fallback')
      const { updater, cacheDir } = makeUpdater(oldVer, cacheRoot, 'canary')
      fs.mkdirSync(cacheDir, { recursive: true })
      fs.writeFileSync(path.join(cacheDir, 'update.zip'), oldZip.bytes)
      fs.writeFileSync(path.join(cacheDir, 'current.blockmap'), oldZip.blockMapGz)

      const strategy = createMacStrategy(
        {
          channel: 'canary',
          light: false,
          feedBaseUrl: `http://127.0.0.1:${port}`,
          appVersion: oldVer,
          log: vi.fn(),
          emitProgress: vi.fn(),
          beforeInstall: async () => undefined,
          onInstallFailure: async () => undefined
        },
        updater
      )

      expect((await strategy.check()).updateAvailable).toBe(true)
      await updater.downloadUpdate()

      expect(stats.fullDownloads).toBe(0)
      expect(stats.multiRangeRequests).toBe(1)
      expect(stats.singleRangeRequests).toBe(4)
      expect(stats.zipBytesServed).toBe(4 * 4096)
      expect(fs.readFileSync(path.join(cacheDir, 'update.zip'))).toEqual(newZip.bytes)
    }
  )

  it('falls back safely to full download when cached update.zip bytes are corrupt', async () => {
    const oldVer = '0.23.6+canary.20261203T070141Z'
    const newVer = '0.23.6+canary.20261204T064749Z'
    const oldTag = 'canary.20261203T070141Z-v0.23.6'
    const newTag = 'canary.20261204T064749Z-v0.23.6'

    const oldZip = buildSyntheticZip(32, {})
    const newZip = buildSyntheticZip(32, { 5: 199 })

    servedArtifacts.set(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`, oldZip.blockMapGz)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip`, newZip.bytes)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip.blockmap`, newZip.blockMapGz)
    servedFeeds.set('/releases/darwin/canary/canary-mac.yml', feedYaml(newVer, newTag, newZip))

    const cacheRoot = path.join(dir, 'cache-corrupt')
    const { updater, cacheDir } = makeUpdater(oldVer, cacheRoot, 'canary')
    fs.mkdirSync(cacheDir, { recursive: true })
    const corrupt = Buffer.from(oldZip.bytes)
    corrupt[0] ^= 0xff
    fs.writeFileSync(path.join(cacheDir, 'update.zip'), corrupt)
    fs.writeFileSync(path.join(cacheDir, 'current.blockmap'), oldZip.blockMapGz)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: oldVer,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    expect((await strategy.check()).updateAvailable).toBe(true)
    await updater.downloadUpdate()

    expect(stats.fullDownloads).toBe(1)
    expect(fs.readFileSync(path.join(cacheDir, 'update.zip'))).toEqual(newZip.bytes)
  })

  it('ignores a stale cached current.blockmap whose size disagrees with update.zip and fetches the tag-scoped old blockmap', async () => {
    const oldVer = '0.23.6+canary.20261203T070141Z'
    const newVer = '0.23.6+canary.20261204T064749Z'
    const oldTag = 'canary.20261203T070141Z-v0.23.6'
    const newTag = 'canary.20261204T064749Z-v0.23.6'

    const staleZip = buildSyntheticZip(16, {})
    const oldZip = buildSyntheticZip(64, {})
    const newZip = buildSyntheticZip(64, { 7: 205, 41: 206 })

    servedArtifacts.set(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`, oldZip.blockMapGz)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip`, newZip.bytes)
    servedArtifacts.set(`/releases/tag/${newTag}/HermesBundled-${newVer}-mac.zip.blockmap`, newZip.blockMapGz)
    servedFeeds.set('/releases/darwin/canary/canary-mac.yml', feedYaml(newVer, newTag, newZip))

    const cacheRoot = path.join(dir, 'cache-stale-bm')
    const { updater, cacheDir } = makeUpdater(oldVer, cacheRoot, 'canary')
    fs.mkdirSync(cacheDir, { recursive: true })
    fs.writeFileSync(path.join(cacheDir, 'update.zip'), oldZip.bytes)
    fs.writeFileSync(path.join(cacheDir, 'current.blockmap'), staleZip.blockMapGz)

    const strategy = createMacStrategy(
      {
        channel: 'canary',
        light: false,
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: oldVer,
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      updater
    )

    expect((await strategy.check()).updateAvailable).toBe(true)
    await updater.downloadUpdate()

    expect(stats.fullDownloads).toBe(0)
    expect(stats.blockMapRequests).toContain(`/releases/tag/${oldTag}/HermesBundled-${oldVer}-mac.zip.blockmap`)
    expect(fs.readFileSync(path.join(cacheDir, 'update.zip'))).toEqual(newZip.bytes)
  })
})

describe('macOS differential range requests still waiting for headers', () => {
  const oldVer = '0.23.6+canary.20261203T070141Z'
  const newVer = '0.23.6+canary.20261204T064749Z'
  const zipPath = `/releases/tag/canary.20261204T064749Z-v0.23.6/HermesBundled-${newVer}-mac.zip`
  const blockSize = 4096

  // Three changed blocks, each its own download range, so the single-range path prefetches all of them at once.
  // Block 0 changes so the first operation is a download: the loop is already waiting on it when the server sees it.
  function runSingleRangeDownload(
    cancellationToken: DownloadUpdateOptions['cancellationToken'],
    logger = { info: vi.fn(), warn: vi.fn(), error: vi.fn() },
    httpExecutor: NodeLoopbackHttpExecutor = new NodeLoopbackHttpExecutor(),
    layout: { blocks: number; changed: Record<number, number> } = { blocks: 64, changed: { 0: 201, 22: 202, 51: 203 } }
  ): Promise<boolean> {
    const oldZip = buildSyntheticZip(layout.blocks, {}, blockSize)
    const newZip = buildSyntheticZip(layout.blocks, layout.changed, blockSize)
    const cacheDir = path.join(dir, 'cache-held-range')
    const pendingCacheDir = path.join(cacheDir, 'pending')
    fs.mkdirSync(pendingCacheDir, { recursive: true })
    fs.writeFileSync(path.join(cacheDir, 'update.zip'), oldZip.bytes)
    fs.writeFileSync(path.join(cacheDir, 'current.blockmap'), oldZip.blockMapGz)
    servedArtifacts.set(zipPath, newZip.bytes)
    servedArtifacts.set(`${zipPath}.blockmap`, newZip.blockMapGz)
    const url = new URL(`http://127.0.0.1:${port}${zipPath}`)

    return runMacDifferentialDownload({
      fileInfo: { url, info: { url: url.href, sha512: newZip.sha512, size: newZip.bytes.length } },
      downloadUpdateOptions: {
        requestHeaders: {},
        cancellationToken,
        updateInfoAndProvider: { info: { version: newVer } }
      } as unknown as DownloadUpdateOptions,
      installerPath: path.join(pendingCacheDir, 'update.zip'),
      oldFilePath: path.join(cacheDir, 'update.zip'),
      cacheDir,
      pendingCacheDir,
      appVersion: oldVer,
      previousBlockmapBaseUrlOverride: null,
      isUseMultipleRangeRequest: false,
      httpExecutor: httpExecutor as unknown as RangeHttpExecutor,
      logger
    })
  }

  it.each([
    {
      answer: 'a 200 with the whole archive',
      status: 200,
      contentRange: null,
      extraBytes: 0,
      reason: 'Expected HTTP 206'
    },
    {
      answer: 'a 206 for other bytes',
      status: 206,
      contentRange: 'bytes 4096-8191/262144',
      extraBytes: 0,
      reason: 'Content-Range mismatch'
    },
    { answer: 'a 206 one byte short', status: 206, contentRange: null, extraBytes: -1, reason: 'response truncated' },
    { answer: 'a 206 one byte long', status: 206, contentRange: null, extraBytes: 1, reason: 'response exceeded' }
  ])(
    'refuses $answer for one range before assembling the archive',
    async ({ status, contentRange, extraBytes, reason }) => {
      const start = 0
      const logger = { info: vi.fn(), warn: vi.fn(), error: vi.fn() }

      singleRangeHook = (rangeStart, _req, res) => {
        if (rangeStart !== start) {
          return false
        }

        const whole = servedArtifacts.get(zipPath) as Buffer
        const body = status === 200 ? whole : whole.subarray(start, start + blockSize + extraBytes)
        res.writeHead(status, {
          'Content-Length': String(body.length),
          ...(status === 206
            ? { 'Content-Range': contentRange ?? `bytes ${start}-${start + blockSize - 1}/${whole.length}` }
            : {})
        })
        res.end(body)

        return true
      }

      await expect(runSingleRangeDownload(new CancellationToken(), logger)).resolves.toBe(true)
      expect(logger.error).toHaveBeenCalledWith(expect.stringContaining(reason))
    }
  )

  it('stops a prefetched range that has no response yet when a sibling range fails', async () => {
    let heldArrived = (): void => undefined
    const held = new Promise<void>(resolve => {
      heldArrived = resolve
    })
    let heldClosed = false

    singleRangeHook = (start, req, res) => {
      if (start === 51 * blockSize && !req.url?.includes('?moved')) {
        // The held range arrives through a redirect, so the request that waits is one the client made itself.
        res.writeHead(302, { Location: `${zipPath}?moved=1` })
        res.end()

        return true
      }

      if (start === 51 * blockSize) {
        res.on('close', () => {
          heldClosed = true
        })
        heldArrived()

        return true
      }

      if (start === 0) {
        // Fail the first range only once the third is waiting on the server, so it is in flight at the failure.
        void held.then(() => {
          res.writeHead(500)
          res.end('range failed')
        })

        return true
      }

      return false
    }

    await expect(runSingleRangeDownload(new CancellationToken())).resolves.toBe(true)
    await vi.waitFor(() => expect(heldClosed).toBe(true), { timeout: 2000, interval: 20 })
  })

  it('falls back to the full download when a range redirect has an unparsable Location', async () => {
    const logger = { info: vi.fn(), warn: vi.fn(), error: vi.fn() }

    singleRangeHook = (start, _req, res) => {
      if (start !== 0) {
        return false
      }

      res.writeHead(302, { Location: 'http://[' })
      res.end()

      return true
    }

    const outcome = await Promise.race([
      runSingleRangeDownload(new CancellationToken(), logger).then(String, (error: unknown) => `rejected: ${error}`),
      new Promise<string>(resolve => setTimeout(() => resolve('still waiting'), 2000))
    ])

    expect(outcome).toBe('true')
    expect(logger.error).toHaveBeenCalledWith(expect.stringContaining('unparsable redirect Location'))
  })

  it('falls back to the full download when a range stalls with no response', async () => {
    let heldArrived = (): void => undefined
    const held = new Promise<void>(resolve => {
      heldArrived = resolve
    })
    let heldClosed = false
    const logger = { info: vi.fn(), warn: vi.fn(), error: vi.fn() }
    let outcome = 'still waiting'

    singleRangeHook = (start, _req, res) => {
      if (start !== 0) {
        return false
      }

      res.on('close', () => {
        heldClosed = true
      })
      heldArrived()

      return true
    }

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

    try {
      void runSingleRangeDownload(new CancellationToken(), logger).then(fallBack => {
        outcome = String(fallBack)
      })
      await held
      vi.advanceTimersByTime(2 * 60_000)
      await vi.waitFor(() => expect(outcome).toBe('true'), { timeout: 2000, interval: 20 })
    } finally {
      vi.useRealTimers()
    }

    expect(logger.error).toHaveBeenCalledWith(expect.stringContaining('No differential download progress'))
    await vi.waitFor(() => expect(heldClosed).toBe(true), { timeout: 2000, interval: 20 })
  })

  it.each([
    // A 4 KiB range is prefetched: its bytes are buffered, and nothing is written out until the whole range is in.
    { path: 'prefetched', blocks: 64, changed: { 0: 201, 22: 202, 51: 203 }, rangeBytes: blockSize },
    // A range over 2 MiB streams straight to the output, chunk by chunk.
    {
      path: 'streamed',
      blocks: 1024,
      changed: Object.fromEntries(Array.from({ length: 600 }, (_, i) => [i, 255])),
      rangeBytes: 600 * blockSize
    }
  ])(
    'keeps a slow $path range alive past the idle window while its bytes keep arriving',
    async ({ blocks, changed, rangeBytes }) => {
      const quarter = rangeBytes / 4
      const executor = new RecordingLoopbackHttpExecutor()
      const clientBytes = (): number => executor.requests.get(`bytes=0-${rangeBytes - 1}`)?.socket?.bytesRead ?? 0
      let rangeRes: http.ServerResponse | null = null
      let outcome = 'still waiting'

      singleRangeHook = (start, _req, res) => {
        if (start !== 0) {
          return false
        }

        const whole = servedArtifacts.get(zipPath) as Buffer
        res.writeHead(206, {
          'Content-Length': String(rangeBytes),
          'Content-Range': `bytes 0-${rangeBytes - 1}/${whole.length}`
        })
        res.write(whole.subarray(0, quarter))
        rangeRes = res

        return true
      }

      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

      try {
        void runSingleRangeDownload(new CancellationToken(), undefined, executor, { blocks, changed }).then(
          fallBack => {
            outcome = String(fallBack)
          }
        )
        await vi.waitFor(() => expect(clientBytes()).toBeGreaterThan(quarter), { timeout: 2000, interval: 10 })
        vi.advanceTimersByTime(100_000)

        // A second piece arrives 100 s in; the idle window is 120 s, so only that arrival keeps the attempt alive at 200 s.
        const before = clientBytes()
        const whole = servedArtifacts.get(zipPath) as Buffer
        ;(rangeRes as http.ServerResponse | null)?.write(whole.subarray(quarter, 2 * quarter))
        await vi.waitFor(() => expect(clientBytes()).toBeGreaterThan(before), { timeout: 2000, interval: 10 })
        vi.advanceTimersByTime(100_000)

        ;(rangeRes as http.ServerResponse | null)?.end(whole.subarray(2 * quarter, rangeBytes))
        await vi.waitFor(() => expect(outcome).toBe('false'), { timeout: 5000, interval: 20 })
      } finally {
        vi.useRealTimers()
      }
    }
  )

  it('stops waiting for a blockmap to cache once its deadline passes, so a verified download is not held up', async () => {
    let heldArrived = (): void => undefined
    const held = new Promise<void>(resolve => {
      heldArrived = resolve
    })
    const pendingCacheDir = path.join(dir, 'pending-blockmap-deadline')
    const logger = { info: vi.fn(), warn: vi.fn(), error: vi.fn() }
    let outcome = 'still waiting'

    requestHook = reqPath => {
      if (reqPath !== `${zipPath}.blockmap`) {
        return false
      }

      heldArrived()

      return true
    }

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

    try {
      void cachePendingBlockMap({
        zipUrl: new URL(`http://127.0.0.1:${port}${zipPath}`),
        expectedSize: 64 * blockSize,
        pendingCacheDir,
        headers: {},
        cancellationToken: new CancellationToken(),
        httpExecutor: new NodeLoopbackHttpExecutor() as unknown as RangeHttpExecutor,
        logger
      }).then(() => {
        outcome = 'returned'
      })
      await held
      vi.advanceTimersByTime(2 * 60_000)
      await vi.waitFor(() => expect(outcome).toBe('returned'), { timeout: 2000, interval: 20 })
    } finally {
      vi.useRealTimers()
    }

    expect(fs.existsSync(path.join(pendingCacheDir, 'current.blockmap'))).toBe(false)
    expect(logger.warn).toHaveBeenCalledWith(expect.stringContaining('Unable to cache macOS blockmap'))
  })

  it('ends a cancelled download whose next range has no response yet', async () => {
    const token = new CancellationToken()
    let heldClosed = false

    singleRangeHook = (start, _req, res) => {
      if (start !== 0) {
        return false
      }

      res.on('close', () => {
        heldClosed = true
      })
      token.cancel()

      return true
    }

    const outcome = await Promise.race([
      runSingleRangeDownload(token).then(
        () => 'resolved',
        (error: unknown) => (error instanceof Error ? error.message : String(error))
      ),
      new Promise<string>(resolve => setTimeout(() => resolve('still waiting'), 2000))
    ])

    expect(outcome).toBe('Update download cancelled')
    await vi.waitFor(() => expect(heldClosed).toBe(true), { timeout: 2000, interval: 20 })
  })
})

describe('macOS differential URL resolution and batching helpers', () => {
  it('resolves arm64 canary, rc.N stable, Light, percent-encoded, override, and flat blockmap URLs safely', () => {
    const canaryNew = new URL(
      'https://hermes-assets.nousresearch.com/releases/tag/canary.20261204T064749Z-v0.23.6/HermesBundled-0.23.6+canary.20261204T064749Z-mac-arm64.zip'
    )
    expect(
      resolveOldMacBlockMapUrl(canaryNew, '0.23.6+canary.20261203T070141Z', '0.23.6+canary.20261204T064749Z').href
    ).toBe(
      'https://hermes-assets.nousresearch.com/releases/tag/canary.20261203T070141Z-v0.23.6/HermesBundled-0.23.6+canary.20261203T070141Z-mac-arm64.zip.blockmap'
    )

    const encodedCanary = new URL(
      'https://hermes-assets.nousresearch.com/releases/tag/canary.20261204T064749Z-v0.23.6/HermesLight-0.23.6%2Bcanary.20261204T064749Z-mac-arm64.zip'
    )
    expect(
      resolveOldMacBlockMapUrl(encodedCanary, '0.23.6+canary.20261203T070141Z', '0.23.6+canary.20261204T064749Z').href
    ).toBe(
      'https://hermes-assets.nousresearch.com/releases/tag/canary.20261203T070141Z-v0.23.6/HermesLight-0.23.6%2Bcanary.20261203T070141Z-mac-arm64.zip.blockmap'
    )

    const stableNew = new URL(
      'https://hermes-assets.nousresearch.com/releases/tag/rc.5-v0.23.8/HermesBundled-0.23.8-mac-arm64.zip'
    )
    expect(resolveOldMacBlockMapUrl(stableNew, '0.23.7', '0.23.8', { '0.23.7': 'rc.2-v0.23.7' }).href).toBe(
      'https://hermes-assets.nousresearch.com/releases/tag/rc.2-v0.23.7/HermesBundled-0.23.7-mac-arm64.zip.blockmap'
    )
    expect(resolveOldMacBlockMapUrl(stableNew, '0.23.7', '0.23.8', { '0.23.7': '../evil' }).href).toBe(
      'https://hermes-assets.nousresearch.com/releases/tag/v0.23.7/HermesBundled-0.23.7-mac-arm64.zip.blockmap'
    )

    expect(
      resolveOldMacBlockMapUrl(stableNew, '0.23.7', '0.23.8', { '0.23.7': 'rc.2-v0.23.7' }, 'https://mirror.example/')
        .href
    ).toBe('https://mirror.example/releases/tag/rc.2-v0.23.7/HermesBundled-0.23.7-mac-arm64.zip.blockmap')

    const flatNew = new URL('https://updates.example/downloads/HermesBundled-0.23.8-mac-arm64.zip')
    expect(resolveOldMacBlockMapUrl(flatNew, '0.23.7', '0.23.8').href).toBe(
      'https://updates.example/downloads/HermesBundled-0.23.7-mac-arm64.zip.blockmap'
    )
  })

  it('filters invalid previousTags entries, parses multipart boundaries, and caps Range header bytes', () => {
    expect(
      extractPreviousTags({
        previousTags: {
          '0.23.7': 'rc.2-v0.23.7',
          '0.22.0': 'https://evil.example/tag',
          '0.21.0': '../escape'
        }
      })
    ).toEqual({ '0.23.7': 'rc.2-v0.23.7' })

    expect(parseMultipartBoundary('multipart/byteranges; boundary=92878ac939b94eca')).toBe('92878ac939b94eca')
    expect(parseMultipartBoundary('multipart/byteranges; boundary="quoted-boundary"; charset=utf-8')).toBe(
      'quoted-boundary'
    )
    expect(parseMultipartBoundary('application/zip')).toBeNull()

    const ops = Array.from({ length: 400 }, (_, i) => ({
      kind: (i % 2 === 0 ? 'download' : 'copy') as 'download' | 'copy',
      start: 100_000_000 + i * 4096,
      end: 100_000_000 + (i + 1) * 4096
    }))
    const batches = partitionMultipartBatches(ops, 128, 1200)
    expect(batches.length).toBeGreaterThanOrEqual(4)

    for (const batch of batches) {
      expect(batch.downloadIndices.length).toBeLessThanOrEqual(128)
      expect(batch.rangeHeader.length).toBeLessThanOrEqual(1200)
    }
  })
})
