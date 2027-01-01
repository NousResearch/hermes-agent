import crypto from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import zlib from 'node:zlib'

import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import { dump } from 'js-yaml'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createAppImageStrategy, RelaunchingAppImageUpdater } from './appimage-client'

const updaterRequire = createRequire(createRequire(import.meta.url).resolve('electron-updater/package.json'))

const { HttpExecutor } = updaterRequire('builder-util-runtime') as {
  HttpExecutor: new () => {
    createRequest(options: http.RequestOptions, callback: (response: http.IncomingMessage) => void): http.ClientRequest
  }
}

/** Real Node HTTP executor implementing builder-util-runtime's HttpExecutor contract against loopback. */
class NodeLoopbackHttpExecutor extends HttpExecutor {
  createRequest(options: http.RequestOptions, callback: (response: http.IncomingMessage) => void): http.ClientRequest {
    return http.request({ ...options, hostname: options.hostname ?? '127.0.0.1' }, callback)
  }

  async download(url: URL, destination: string): Promise<string> {
    return new Promise<string>((resolve, reject): void => {
      const req = http.get({ hostname: url.hostname, port: url.port, path: `${url.pathname}${url.search}` }, res => {
        const out = fs.createWriteStream(destination)
        res.pipe(out)
        out.on('finish', () => resolve(destination))
        out.on('error', reject)
      })

      req.on('error', reject)
    })
  }
}

interface SyntheticImage {
  bytes: Buffer
  sha512: string
  blockMapSize: number
}

/**
 * Build a minimal AppImage-shaped file with an embedded electron-builder blockmap footer
 * (`deflateRaw(json) + uint32BE(blockMapSize)`). Blocks share a common body except for
 * explicitly mutated block indices so DifferentialDownloader plans multiple DOWNLOAD ranges.
 */
function buildSyntheticAppImage(blockCount: number, mutatedBlocks: Record<number, number>): SyntheticImage {
  const blockSize = 4096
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

  const payload = Buffer.concat(blocks)

  const blockMap = {
    version: '2',
    files: [{ name: 'file', offset: 0, checksums, sizes }]
  }

  const compressedMap = zlib.deflateRawSync(Buffer.from(JSON.stringify(blockMap)))
  const footer = Buffer.allocUnsafe(4)
  footer.writeUInt32BE(compressedMap.length, 0)

  const bytes = Buffer.concat([payload, compressedMap, footer])
  const sha512 = crypto.createHash('sha512').update(bytes).digest('base64')

  return { bytes, sha512, blockMapSize: compressedMap.length }
}

interface ServerStats {
  multiRangeRequests: number
  singleRangeRequests: number
  fullDownloads: number
  appImageBytesServed: number
  ignoredRanges: number
}

let dir: string
let savedAppImage: string | undefined
let savedResourcesPath: PropertyDescriptor | undefined
let server: http.Server
let port: number
let stats: ServerStats
let servedYaml: string
let servedImage: SyntheticImage
/** Answer this ranged request (counted from 1) with the whole file, as some gateways and CDNs do. */
let ignoresRange: (request: number) => boolean

function createAppAdapter(currentVersion: string, resourcesDir: string, cacheDir: string): AppAdapter {
  return {
    version: currentVersion,
    name: 'Hermes',
    isPackaged: true,
    appUpdateConfigPath: path.join(resourcesDir, 'app-update.yml'),
    userDataPath: cacheDir,
    baseCachePath: cacheDir,
    whenReady: async () => undefined,
    relaunch: vi.fn(),
    quit: vi.fn(),
    onQuit: vi.fn()
  }
}

beforeEach(async (): Promise<void> => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'appimage-r2-delta-'))
  savedAppImage = process.env.APPIMAGE
  savedResourcesPath = Object.getOwnPropertyDescriptor(process, 'resourcesPath')
  stats = { multiRangeRequests: 0, singleRangeRequests: 0, fullDownloads: 0, appImageBytesServed: 0, ignoredRanges: 0 }
  servedYaml = ''
  ignoresRange = () => false

  server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '').split('?')[0]

    if (reqPath.endsWith('.yml')) {
      res.writeHead(200, { 'Content-Type': 'application/yaml' })
      res.end(servedYaml)

      return
    }

    if (!reqPath.endsWith('.AppImage')) {
      res.writeHead(404)
      res.end('not found')

      return
    }

    const range = req.headers.range

    if (!range) {
      stats.fullDownloads += 1
      stats.appImageBytesServed += servedImage.bytes.length
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(servedImage.bytes.length),
        'Accept-Ranges': 'bytes'
      })
      res.end(servedImage.bytes)

      return
    }

    // Mirror Cloudflare R2: reject multipart Range headers with HTTP 400.
    if (range.includes(',')) {
      stats.multiRangeRequests += 1
      res.writeHead(400, { 'Content-Type': 'text/plain' })
      res.end('Multi-range requests are not supported')

      return
    }

    const match = /^bytes=(\d+)-(\d+)$/.exec(range)

    if (!match) {
      res.writeHead(416)
      res.end('invalid range')

      return
    }

    if (ignoresRange(stats.singleRangeRequests + stats.ignoredRanges + 1)) {
      stats.ignoredRanges += 1
      res.writeHead(200, { 'Accept-Ranges': 'bytes', 'Content-Length': String(servedImage.bytes.length) })
      // Never finished: a client that reads this answer to the end, instead of closing it, hangs.
      res.write(servedImage.bytes.subarray(1))

      return
    }

    const start = Number(match[1])
    const end = Number(match[2])
    const slice = servedImage.bytes.subarray(start, end + 1)
    stats.singleRangeRequests += 1
    stats.appImageBytesServed += slice.length
    res.writeHead(206, {
      'Content-Type': 'application/octet-stream',
      'Content-Range': `bytes ${start}-${end}/${servedImage.bytes.length}`,
      'Content-Length': String(slice.length),
      'Accept-Ranges': 'bytes'
    })
    res.end(slice)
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

  if (savedResourcesPath) {
    Object.defineProperty(process, 'resourcesPath', savedResourcesPath)
  } else {
    Reflect.deleteProperty(process, 'resourcesPath')
  }

  vi.unstubAllEnvs()
  vi.restoreAllMocks()

  await new Promise<void>(resolve => {
    server.closeAllConnections()
    server.close(() => resolve())
  })
  fs.rmSync(dir, { recursive: true, force: true })
})

describe('Linux AppImage single-range differential downloads against R2-strict endpoints', () => {
  it('downloads only changed ranges over feed override without hitting multi-range 400 or full fallback', async () => {
    const oldImage = buildSyntheticAppImage(32, {})
    const newImage = buildSyntheticAppImage(32, { 2: 201, 24: 202 })
    servedImage = newImage

    const oldPath = path.join(dir, 'HermesBundled-0.23.5+canary.20261129T064533Z-linux-x86_64.AppImage')
    const newName = 'HermesBundled-0.23.5_canary.20261129T161541Z-linux-x86_64.AppImage'
    fs.writeFileSync(oldPath, oldImage.bytes, { mode: 0o755 })
    process.env.APPIMAGE = oldPath

    const resourcesDir = path.join(dir, 'resources')
    const cacheDir = path.join(dir, 'cache')
    fs.mkdirSync(resourcesDir, { recursive: true })
    fs.mkdirSync(cacheDir, { recursive: true })
    fs.writeFileSync(
      path.join(resourcesDir, 'app-update.yml'),
      `provider: generic\nurl: http://127.0.0.1:${port}/releases/linux/canary/\nchannel: canary\n`
    )
    Object.defineProperty(process, 'resourcesPath', { value: resourcesDir, configurable: true })

    servedYaml = [
      'version: 0.23.5+canary.20261129T161541Z',
      'files:',
      `  - url: /releases/tag/canary/${newName}`,
      `    sha512: ${newImage.sha512}`,
      `    size: ${newImage.bytes.length}`,
      `    blockMapSize: ${newImage.blockMapSize}`,
      `path: /releases/tag/canary/${newName}`,
      `sha512: ${newImage.sha512}`,
      "releaseDate: '2026-11-29T16:15:41.000Z'",
      ''
    ].join('\n')

    const app = createAppAdapter('0.23.5+canary.20261129T064533Z', resourcesDir, cacheDir)
    const updater = new RelaunchingAppImageUpdater(vi.fn(), app)
    Object.assign(updater, { httpExecutor: new NodeLoopbackHttpExecutor() })

    const strategy = createAppImageStrategy(
      {
        channel: 'canary',
        feedBaseUrl: `http://127.0.0.1:${port}`,
        appVersion: '0.23.5+canary.20261129T064533Z',
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      oldPath,
      'x64',
      updater
    )

    const status = await strategy.check()
    expect(status.updateAvailable).toBe(true)

    const downloaded = await updater.downloadUpdate()
    expect(downloaded).toHaveLength(1)
    expect(fs.readFileSync(downloaded[0])).toEqual(newImage.bytes)
    expect(stats.multiRangeRequests).toBe(0)
    expect(stats.fullDownloads).toBe(0)
    expect(stats.singleRangeRequests).toBeGreaterThanOrEqual(3)
    expect(stats.appImageBytesServed).toBeLessThan(newImage.bytes.length / 2)
  })

  it('bakes single-range config into electron-builder linux.publish so default app-update.yml uses single ranges', async () => {
    const publicBase = 'https://hermes-assets.nousresearch.com'
    vi.stubEnv('CLOUDFLARE_R2_PUBLIC_URL', publicBase)
    vi.stubEnv('HERMES_DESKTOP_CHANNEL', 'canary')
    vi.stubEnv('HERMES_DESKTOP_VARIANT', 'bundled')

    const configPath = path.resolve(import.meta.dirname, '../../electron-builder.config.cjs')
    const identityPath = path.resolve(import.meta.dirname, '../../product-identity.cjs')
    delete require.cache[require.resolve(identityPath)]
    delete require.cache[require.resolve(configPath)]

    const builderConfig = require(configPath) as { linux?: { publish?: Array<Record<string, unknown>> } }

    const linuxPublish = builderConfig.linux?.publish?.[0]
    expect(linuxPublish).toBeDefined()
    expect(typeof linuxPublish?.url).toBe('string')

    const bakedConfig = {
      ...linuxPublish,
      url: String(linuxPublish?.url).replace(publicBase, `http://127.0.0.1:${port}`)
    }

    const oldImage = buildSyntheticAppImage(32, {})
    const newImage = buildSyntheticAppImage(32, { 3: 211, 27: 212 })
    servedImage = newImage

    const oldPath = path.join(dir, 'HermesBundled-0.23.5-linux-x86_64.AppImage')
    const newName = 'HermesBundled-0.23.6-linux-x86_64.AppImage'
    fs.writeFileSync(oldPath, oldImage.bytes, { mode: 0o755 })
    process.env.APPIMAGE = oldPath

    const resourcesDir = path.join(dir, 'resources-baked')
    const cacheDir = path.join(dir, 'cache-baked')
    fs.mkdirSync(resourcesDir, { recursive: true })
    fs.mkdirSync(cacheDir, { recursive: true })
    // Mirror electron-builder's writeAppUpdateYaml(resourcesDir, publishConfig).
    fs.writeFileSync(path.join(resourcesDir, 'app-update.yml'), dump(bakedConfig))
    Object.defineProperty(process, 'resourcesPath', { value: resourcesDir, configurable: true })

    servedYaml = [
      'version: 0.23.6',
      'files:',
      `  - url: /releases/tag/v0.23.6/${newName}`,
      `    sha512: ${newImage.sha512}`,
      `    size: ${newImage.bytes.length}`,
      `    blockMapSize: ${newImage.blockMapSize}`,
      `path: /releases/tag/v0.23.6/${newName}`,
      `sha512: ${newImage.sha512}`,
      "releaseDate: '2026-11-30T00:00:00.000Z'",
      ''
    ].join('\n')

    const app = createAppAdapter('0.23.5', resourcesDir, cacheDir)
    const updater = new RelaunchingAppImageUpdater(vi.fn(), app)
    Object.assign(updater, { httpExecutor: new NodeLoopbackHttpExecutor() })

    // No feedBaseUrl override — exercises the baked app-update.yml path directly.
    const strategy = createAppImageStrategy(
      {
        channel: 'canary',
        feedBaseUrl: '',
        appVersion: '0.23.5',
        log: vi.fn(),
        emitProgress: vi.fn(),
        beforeInstall: async () => undefined,
        onInstallFailure: async () => undefined
      },
      oldPath,
      'x64',
      updater
    )

    const status = await strategy.check()
    expect(status.updateAvailable).toBe(true)

    const downloaded = await updater.downloadUpdate()
    expect(downloaded).toHaveLength(1)
    expect(fs.readFileSync(downloaded[0])).toEqual(newImage.bytes)
    expect(stats.multiRangeRequests).toBe(0)
    expect(stats.fullDownloads).toBe(0)
    expect(stats.singleRangeRequests).toBeGreaterThanOrEqual(3)
    expect(stats.appImageBytesServed).toBeLessThan(newImage.bytes.length / 2)
  })
})

describe('Linux AppImage updates when the server ignores Range', () => {
  /** Update across eight changed blocks; the first ranged request reads the new image's block map. */
  async function update(): Promise<void> {
    const oldPath = path.join(dir, 'Hermes-1.0.0.AppImage')
    servedImage = buildSyntheticAppImage(64, Object.fromEntries([3, 10, 17, 24, 31, 38, 45, 52].map(i => [i, 200])))
    fs.writeFileSync(oldPath, buildSyntheticAppImage(64, {}).bytes)
    fs.writeFileSync(path.join(dir, 'app-update.yml'), 'updaterCacheDirName: updater\n')
    process.env.APPIMAGE = oldPath
    servedYaml = dump({
      version: '1.0.1',
      files: [
        {
          url: 'Hermes-1.0.1.AppImage',
          sha512: servedImage.sha512,
          size: servedImage.bytes.length,
          blockMapSize: servedImage.blockMapSize
        }
      ]
    })

    const updater = new RelaunchingAppImageUpdater(vi.fn(), createAppAdapter('1.0.0', dir, dir))
    Object.assign(updater, { httpExecutor: new NodeLoopbackHttpExecutor() })
    updater.autoDownload = false
    updater.logger = null
    updater.setFeedURL({
      provider: 'generic',
      url: `http://127.0.0.1:${port}/`,
      channel: 'stable',
      useMultipleRangeRequest: false
    })
    await updater.checkForUpdates()
    const [file] = await updater.downloadUpdate()
    expect(fs.readFileSync(file)).toEqual(servedImage.bytes)
    expect(fs.statSync(file).mode & 0o111).toBe(0o111)
  }

  it('gives up after three whole-file answers and downloads the image once', async () => {
    ignoresRange = request => request > 1
    await update()
    expect(stats).toMatchObject({ ignoredRanges: 3, fullDownloads: 1 })
  })

  it('keeps the small download when only one range is ignored', async () => {
    ignoresRange = request => request === 4
    await update()
    expect(stats).toMatchObject({ ignoredRanges: 1, fullDownloads: 0 })
  })

  it('lets the stopped attempt finish writing before the next one opens its file', async () => {
    ignoresRange = request => request === 4
    // A slow disk: the first write completes once a later attempt writes too, or after a moment. Bytes still queued
    // behind it must not reach the later attempt's file, which can get the same descriptor number.
    const write = fs.write
    let writes = 0
    let finishFirst = () => {}
    vi.spyOn(fs, 'write').mockImplementation(((...args: unknown[]) => {
      if (++writes > 1) {
        Reflect.apply(write, fs, args)
        finishFirst()

        return
      }

      const done = args.pop() as (...result: unknown[]) => void
      Reflect.apply(write, fs, [
        ...args,
        (...result: unknown[]) => {
          finishFirst = () => {
            finishFirst = () => {}
            done(...result)
          }

          setTimeout(() => finishFirst(), 250)
        }
      ])
    }) as typeof fs.write)
    await update()
    expect(stats).toMatchObject({ ignoredRanges: 1, fullDownloads: 0 })
  })
})
