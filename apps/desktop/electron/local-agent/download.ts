/** Resumable download and unpacking of one agent archive. */
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'
import fs from 'node:fs/promises'
import type { FileHandle } from 'node:fs/promises'
import path from 'node:path'
import { Writable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { setTimeout as sleep } from 'node:timers/promises'
import zlib from 'node:zlib'

import { DOWNLOAD_STALL_MS } from '../updater/download-stall'

import { type AgentRelease, LocalAgentFailure } from './release'

const RETRY_DELAYS_MS = [1_000, 3_000, 8_000]

export interface DownloadOptions {
  signal: AbortSignal
  onProgress: (received: number) => void
  retryDelaysMs?: readonly number[]
}

const sizeOf = (file: string) =>
  fs.stat(file).then(
    stat => stat.size,
    () => 0
  )

async function sha256Of(file: string): Promise<string> {
  const hash = createHash('sha256')

  for await (const chunk of createReadStream(file)) {
    hash.update(chunk)
  }

  return hash.digest('hex')
}

async function openRange(url: string, from: number, signal: AbortSignal): Promise<Response> {
  const response = await fetch(url, {
    redirect: 'error',
    signal,
    headers: from > 0 ? { Range: `bytes=${from}-` } : {}
  }).catch(error => {
    throw new LocalAgentFailure('network', `Download failed: ${String(error)}`)
  })

  const resumed =
    from > 0 && response.status === 206 && response.headers.get('content-range')?.startsWith(`bytes ${from}-`)

  if (!response.body || !(response.status === 200 || resumed)) {
    await response.body?.cancel()
    throw new LocalAgentFailure('network', `Download failed: ${url} answered ${response.status}`)
  }

  return response
}

async function receive(release: AgentRelease, file: string, { signal, onProgress }: DownloadOptions): Promise<void> {
  let received = await sizeOf(file)

  if (received >= release.size) {
    return
  }

  const stalled = new AbortController()
  const idle = setTimeout(() => stalled.abort(), DOWNLOAD_STALL_MS)
  let handle: FileHandle | undefined

  try {
    const response = await openRange(release.url, received, AbortSignal.any([signal, stalled.signal]))

    if (response.status === 200) {
      received = 0
    }

    handle = await fs.open(file, received > 0 ? 'a' : 'w', 0o600)
    const chunks = (response.body as unknown as AsyncIterable<Uint8Array>)[Symbol.asyncIterator]()

    for (;;) {
      const next = await chunks.next().catch(error => {
        throw new LocalAgentFailure('network', `Download stopped: ${String(error)}`)
      })

      if (next.done) {
        break
      }

      idle.refresh()
      received += next.value.byteLength

      if (received > release.size) {
        throw new LocalAgentFailure('verify', 'The download is larger than published')
      }

      await handle.writeFile(next.value)
      onProgress(received)
    }
  } finally {
    clearTimeout(idle)
    stalled.abort()
    await handle?.close()
  }

  if (received < release.size) {
    throw new LocalAgentFailure('network', 'The download ended early')
  }
}

const archiveName = (release: AgentRelease) => `${release.sha256}.tar.zst`

/** Drops what earlier downloads of other releases left. */
export async function keepOnlyDownload(directory: string, release: AgentRelease): Promise<void> {
  await fs.mkdir(directory, { recursive: true, mode: 0o700 })

  for (const other of await fs.readdir(directory)) {
    if (other !== archiveName(release)) {
      await fs.rm(path.join(directory, other), { force: true, recursive: true })
    }
  }
}

/** The verified archive in `directory`, which `keepOnlyDownload` prepared. What arrived before a failure or a cancel is kept for the next try. */
export async function downloadAgent(
  directory: string,
  release: AgentRelease,
  options: DownloadOptions
): Promise<string> {
  const file = path.join(directory, archiveName(release))

  const delays = [...(options.retryDelaysMs ?? RETRY_DELAYS_MS)]
  options.onProgress(await sizeOf(file))

  for (;;) {
    try {
      await receive(release, file, options)

      break
    } catch (error) {
      options.signal.throwIfAborted()

      if (error instanceof LocalAgentFailure && error.code === 'verify') {
        await fs.rm(file, { force: true })
      }

      const delay = error instanceof LocalAgentFailure && error.code === 'network' ? delays.shift() : undefined

      if (delay === undefined) {
        throw error
      }

      await sleep(delay, undefined, { signal: options.signal })
    }
  }

  if ((await sha256Of(file)) !== release.sha256) {
    await fs.rm(file, { force: true })
    throw new LocalAgentFailure('verify', 'The download does not match its published checksum')
  }

  options.signal.throwIfAborted()

  return file
}

export const downloadedBytes = (directory: string, release: AgentRelease) =>
  sizeOf(path.join(directory, archiveName(release)))

/** tar can exit before its input is closed, which a pipeline straight into it reports as a failure. */
function feedTar(stdin: Writable): Writable {
  stdin.on('error', () => undefined)

  return new Writable({
    write(chunk, _encoding, done) {
      if (stdin.destroyed) {
        done()
      } else {
        stdin.write(chunk, () => done())
      }
    },
    // Also runs after a failure, when tar would otherwise wait for more input.
    destroy(error, done) {
      stdin.end()
      done(error)
    }
  })
}

/** Decompressed here because many systems have tar but no zstd. */
export async function unpackAgent(archive: string, into: string): Promise<void> {
  const tar = spawn('tar', ['-xf', '-', '--no-same-owner', '-C', into], { stdio: ['pipe', 'ignore', 'pipe'] })
  let stderr = ''
  tar.stderr.on('data', chunk => void (stderr = `${stderr}${chunk}`.slice(-2000)))

  const exited = new Promise<null | number>((resolve, reject) => {
    tar.on('error', reject)
    tar.on('close', resolve)
  })

  const [fed, code] = await Promise.allSettled([
    pipeline(createReadStream(archive), zlib.createZstdDecompress(), feedTar(tar.stdin)),
    exited
  ])

  if (code.status === 'rejected') {
    throw new LocalAgentFailure('failed', `Could not run tar: ${String(code.reason)}`)
  }

  if (code.value !== 0) {
    throw new LocalAgentFailure(
      /No space left|quota/i.test(stderr) ? 'space' : 'failed',
      `Unpacking failed (${code.value}): ${stderr.trim()}`
    )
  }

  if (fed.status === 'rejected') {
    throw new LocalAgentFailure('verify', `The download could not be unpacked: ${String(fed.reason)}`)
  }
}
