import { readFile, rename, stat, writeFile } from 'node:fs/promises'
import type { RequestOptions } from 'node:http'
import path from 'node:path'
import { gunzipSync } from 'node:zlib'

import electronUpdater, { type ResolvedUpdateFileInfo, type UpdateInfo } from 'electron-updater'
import type { DownloadUpdateOptions } from 'electron-updater/out/AppUpdater'
import type { GenericDifferentialDownloader } from 'electron-updater/out/differentialDownloader/GenericDifferentialDownloader'
import { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'

import { canaryBuildStamp } from './canary-version'

type BlockMap = Parameters<GenericDifferentialDownloader['download']>[0]
interface MacFeed extends Pick<UpdateInfo, 'version'> {
  previousTags?: unknown
}

const MAP_NAME = 'current.blockmap'
const MAX_MAP_BYTES = 32 * 1024 * 1024

function archiveTag(installed: string, history: unknown): string {
  const tag = history && typeof history === 'object' ? (history as Record<string, unknown>)[installed] : null
  const stamp = canaryBuildStamp(installed)

  if (stamp) {
    // A few old feeds used the build version itself as the tag.
    return tag === `v${installed}` ? tag : `canary.${stamp}-v${installed.split('+')[0]}`
  }

  // The winning stable attempt is not derivable from the new release's attempt number.
  const attempt = typeof tag === 'string' && /^rc\.[1-9]\d*-v(\d+\.\d+\.\d+)$/.exec(tag)

  return attempt && attempt[1] === installed ? attempt[0] : `v${installed}`
}

/** Only rewrite the filename token and its archive directory, never the feed SemVer or query. */
export function previousMapUrls(zip: URL, installed: string, info: MacFeed, override: string | null): URL[] {
  const match = /^(.*\/)(Hermes(?:Bundled|Light)-)([^/]+)(-mac(?:-arm64)?\.zip)$/.exec(zip.pathname)

  if (!match || !/^\d+\.\d+\.\d+(?:\+canary\.20\d{6}T\d{6}Z)?$/.test(installed)) {
    return []
  }

  const [, directory, prefix, token, suffix] = match
  const safe = info.version.replace('+', '_')
  const legacy = token.replace(/%2b/i, '+')

  if (token !== safe && legacy !== info.version) {
    return []
  }

  const tag = archiveTag(installed, info.previousTags)
  const archive = directory.replace(/\/releases\/tag\/[^/]+\/$/, `/releases/tag/${tag}/`)
  const oldSafe = installed.replace('+', '_')
  // At the naming transition the old ZIP may still have a literal +. Encode it on the wire.
  const names =
    token === safe
      ? [oldSafe, encodeURIComponent(installed)]
      : [token.includes('+') ? installed : encodeURIComponent(installed)]

  return [...new Set(names)].map(name => {
    const url = new URL(override ?? zip.href)
    url.pathname = `${archive}${prefix}${name}${suffix}.blockmap`

    return url
  })
}

function parseMap(raw: Buffer, size: number): BlockMap {
  const map: BlockMap = JSON.parse(gunzipSync(raw, { maxOutputLength: MAX_MAP_BYTES }).toString('utf8'))
  const file = map?.files?.[0]

  if (
    !file ||
    !Array.isArray(map.files) ||
    !['1', '2'].includes(map.version) ||
    map.files.length !== 1 ||
    file.offset !== 0 ||
    typeof file.name !== 'string' ||
    !Array.isArray(file.sizes) ||
    !Array.isArray(file.checksums) ||
    file.sizes.length !== file.checksums.length ||
    !file.sizes.every(n => Number.isSafeInteger(n) && n > 0) ||
    !file.checksums.every(hash => typeof hash === 'string' && hash.length > 0) ||
    file.sizes.reduce((sum, n) => sum + n, 0) !== size
  ) {
    throw new Error('Invalid macOS ZIP blockmap or archive size mismatch')
  }

  return map
}

// downloadToBuffer never aborts its request, and Electron net does not emit the Node socket event
// that arms HttpExecutor's timeout, so a stalled map would stay open after a cancel or fallback.
class MapExecutor extends ElectronHttpExecutor {
  private active: Electron.ClientRequest | null = null

  constructor(private readonly transport: ElectronHttpExecutor) {
    super()
  }

  override createRequest(options: RequestOptions, callback: (response: Electron.IncomingMessage) => void) {
    this.active = this.transport.createRequest(options, callback)

    return this.active
  }

  abort(): void {
    this.active?.abort()
  }
}

async function fetchMap(url: URL, transport: ElectronHttpExecutor, options: DownloadUpdateOptions): Promise<Buffer> {
  const executor = new MapExecutor(transport)
  const token = new electronUpdater.CancellationToken(options.cancellationToken)
  token.once('cancel', () => executor.abort())
  const deadline = setTimeout(() => token.cancel(), 60_000)

  try {
    return await executor.downloadToBuffer(url, { headers: options.requestHeaders, cancellationToken: token })
  } finally {
    clearTimeout(deadline)
    token.dispose()
  }
}

export async function stageMacBlockMap(
  file: ResolvedUpdateFileInfo,
  pending: string,
  executor: ElectronHttpExecutor,
  options: DownloadUpdateOptions
): Promise<BlockMap> {
  if (!file.info.size || file.info.size < 0) {
    throw new Error('Missing macOS ZIP size')
  }

  const url = new URL(file.url)
  url.pathname += '.blockmap'
  const raw = await fetchMap(url, executor, options)
  const map = parseMap(raw, file.info.size)
  // AppUpdater promotes this alongside the verified ZIP. Never let it promote a partial write.
  const target = path.join(pending, MAP_NAME)
  await writeFile(`${target}.tmp`, raw)
  await rename(`${target}.tmp`, target)

  return map
}

export async function previousMacBlockMap(
  zip: URL,
  oldFile: string,
  installed: string,
  override: string | null,
  executor: ElectronHttpExecutor,
  options: DownloadUpdateOptions
): Promise<BlockMap> {
  const { size } = await stat(oldFile)

  try {
    return parseMap(await readFile(path.join(path.dirname(oldFile), MAP_NAME)), size)
  } catch {
    // A missing, truncated or stale map is a cache miss, not a reason to discard the ZIP.
  }

  const urls = previousMapUrls(zip, installed, options.updateInfoAndProvider.info, override)

  for (const url of urls) {
    try {
      return parseMap(await fetchMap(url, executor, options), size)
    } catch (error) {
      if (options.cancellationToken.cancelled || url === urls.at(-1)) {
        throw error
      }
    }
  }

  throw new Error('Cannot identify the previous macOS ZIP')
}
