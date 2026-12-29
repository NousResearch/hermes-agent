import { open } from 'node:fs/promises'
import { promisify } from 'node:util'
import { gunzip } from 'node:zlib'

const unpack = promisify(gunzip)

export interface DownloadOptions {
  limit: number
  timeoutMs: number
  /** Whole percent, when the server gave a length. */
  onPercent?: (percent: number) => void
}

export async function download(file: string, url: string, cancel: AbortSignal, options: DownloadOptions) {
  const signal = AbortSignal.any([cancel, AbortSignal.timeout(options.timeoutMs)])
  signal.throwIfAborted()
  const response = await fetch(url, { signal, credentials: 'omit' })
  if (!response.ok || !response.body) {
    throw new Error('Download unavailable')
  }
  const total = Number(response.headers.get('content-length'))
  const handle = await open(file, 'wx', 0o600)
  try {
    let size = 0
    for await (const chunk of response.body) {
      size += chunk.byteLength
      if (size > options.limit) {
        throw new Error('Download too large')
      }
      await handle.writeFile(chunk)
      if (total > 0) {
        options.onPercent?.(Math.min(100, Math.floor((size / total) * 100)))
      }
    }
  } finally {
    await handle.close()
  }
}

export interface TarFile {
  name: string
  mode: number
  bytes: Buffer
}

/** The regular files of a `.tar.gz`. Directories and links are not returned. */
export async function* tarFiles(archive: Buffer, maxExpanded: number): AsyncGenerator<TarFile> {
  const tar = await unpack(archive, { maxOutputLength: maxExpanded })
  for (let offset = 0; offset + 512 <= tar.length && tar[offset];) {
    const octal = (start: number, end: number) =>
      Number.parseInt(tar.toString('ascii', offset + start, offset + end), 8)
    const name = tar.toString('utf8', offset, offset + 100).split('\0')[0]
    const mode = octal(100, 108)
    const size = octal(124, 136)
    const type = tar[offset + 156]
    offset += 512
    if (!Number.isSafeInteger(size) || size < 0 || offset + size > tar.length) {
      return
    }
    if (type === 0 || type === 48) {
      yield { name, mode, bytes: tar.subarray(offset, offset + size) }
    }
    offset += Math.ceil(size / 512) * 512
  }
}
