import { lstatSync, renameSync } from 'node:fs'
import { lstat, mkdir, open, readFile, rm, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { promisify } from 'node:util'
import { gunzip } from 'node:zlib'

import { unzipSync } from 'fflate'

import { verifyChannelDownload } from './updater/channel-native'
import type { LightRipgrepAction, LightRipgrepState } from './user-device/bridge-types'

interface RipgrepPin {
  url: string
  sha256: string
  version: string
}

const MAX_DOWNLOAD = 8 * 1024 * 1024
const MAX_EXPANDED = 24 * 1024 * 1024
const unpack = promisify(gunzip)

export function ripgrepPin(target = `${process.platform}-${process.arch}`): RipgrepPin | undefined {
  // PM's win32-arm64 build also requires a DLL from its Python payload, absent in Light.
  if (target === 'win32-arm64') {
    return undefined
  }
  const { version, artifacts }: { version: string; artifacts: Record<string, Omit<RipgrepPin, 'version'>> } =
    require('../../../pm/lock.json').packages.ripgrep
  const artifact = artifacts[target]
  return artifact && { version, url: artifact.url, sha256: artifact.sha256 }
}

async function download(file: string, url: string, cancel: AbortSignal) {
  const signal = AbortSignal.any([cancel, AbortSignal.timeout(120_000)])
  signal.throwIfAborted()
  const response = await fetch(url, { signal, credentials: 'omit' })
  if (!response.ok || !response.body) {
    throw new Error('Download unavailable')
  }
  const handle = await open(file, 'wx', 0o600)
  try {
    let size = 0
    for await (const chunk of response.body) {
      size += chunk.byteLength
      if (size > MAX_DOWNLOAD) {
        throw new Error('Download too large')
      }
      await handle.writeFile(chunk)
    }
  } finally {
    await handle.close()
  }
}

// Read only the pinned regular member; no archive path becomes a filesystem destination.
async function executableBytes(file: string, pin: RipgrepPin): Promise<Buffer> {
  const info = await lstat(file)
  if (!info.isFile() || info.size > MAX_DOWNLOAD) {
    throw new Error('Invalid package')
  }
  await verifyChannelDownload([file], { key: pin.url, size: info.size, sha256: pin.sha256 })
  const bytes = await readFile(file)
  const base = path.basename(pin.url)
  if (base.endsWith('.zip')) {
    const member = `${base.slice(0, -4)}/rg.exe`
    const files = unzipSync(bytes, { filter: f => f.name === member && f.originalSize <= MAX_EXPANDED })
    if (files[member]?.length) {
      return Buffer.from(files[member])
    }
  } else {
    const member = `${base.slice(0, -7)}/rg`
    const tar = await unpack(bytes, { maxOutputLength: MAX_EXPANDED })
    for (let offset = 0; offset + 512 <= tar.length && tar[offset];) {
      const name = tar.toString('utf8', offset, offset + 100).split('\0')[0]
      const size = Number.parseInt(tar.toString('ascii', offset + 124, offset + 136), 8)
      const type = tar[offset + 156]
      offset += 512
      if (!Number.isSafeInteger(size) || size < 0 || offset + size > tar.length) {
        break
      }
      if (name === member && size && (type === 0 || type === 48)) {
        return tar.subarray(offset, offset + size)
      }
      offset += Math.ceil(size / 512) * 512
    }
  }
  throw new Error('Missing ripgrep binary')
}

function identity(file: string): string | null {
  const info = lstatSync(file, { bigint: true, throwIfNoEntry: false })
  return info?.isFile() && info.size <= MAX_EXPANDED && (process.platform === 'win32' || info.mode & 0o100n)
    ? `${info.dev}:${info.ino}:${info.size}:${info.ctimeNs}`
    : null
}

export class LightRipgrep {
  private readonly root: string
  private readonly stage: string
  private readonly binary: string
  private readonly ready: Promise<void>
  private status: LightRipgrepState['status'] = 'missing'
  private verified: string | null = null
  private pending?: { controller: AbortController; done: Promise<void> }

  constructor(
    userData: string,
    private readonly pin: RipgrepPin | undefined
  ) {
    this.root = path.join(userData, 'light-ripgrep')
    this.stage = `${this.root}.partial`
    this.binary = pin?.url.endsWith('.zip') ? 'rg.exe' : 'rg'
    this.ready = this.restore()
  }

  private async restore() {
    if (!this.pin) {
      this.status = 'unavailable'
      return
    }
    try {
      const folder = lstatSync(this.root, { throwIfNoEntry: false })
      if (!folder) {
        if (lstatSync(this.stage, { throwIfNoEntry: false })) {
          this.status = 'invalid'
        }
        return
      }
      if (!folder.isDirectory()) {
        throw new Error('Invalid installation')
      }
      const file = path.join(this.root, this.binary)
      const signature = identity(file)
      const expected = await executableBytes(path.join(this.root, 'archive'), this.pin)
      if (!signature || !(await readFile(file)).equals(expected)) {
        throw new Error('Invalid executable')
      }
      this.verified = signature
      this.status = 'installed'
    } catch {
      this.status = 'invalid'
    }
  }

  executable(): string | null {
    if (!this.verified) {
      return null
    }
    const file = path.join(this.root, this.binary)
    try {
      if (identity(file) === this.verified) {
        return file
      }
    } catch {
      // A missing or unreadable optional tool must not block unrelated terminal commands.
    }
    this.verified = null
    this.status = 'invalid'
    return null
  }

  private async install(pin: RipgrepPin, signal: AbortSignal) {
    this.status = 'installing'
    const archive = path.join(this.stage, 'archive')
    const file = path.join(this.stage, this.binary)
    try {
      await mkdir(this.stage, { mode: 0o700 })
      await download(archive, pin.url, signal)
      const bytes = await executableBytes(archive, pin)
      await writeFile(file, bytes, { flag: 'wx', mode: 0o500 })
      signal.throwIfAborted()
      renameSync(this.stage, this.root)
      this.verified = identity(path.join(this.root, this.binary))
      this.status = this.verified ? 'installed' : 'invalid'
    } catch {
      try {
        await rm(this.stage, { recursive: true, force: true })
        this.status = signal.aborted ? 'cancelled' : 'failed'
      } catch {
        this.status = 'removeFailed'
      }
    }
  }

  async act(action: LightRipgrepAction): Promise<LightRipgrepState> {
    await this.ready
    this.executable()
    if (action === 'cancel' && this.pending) {
      this.pending.controller.abort()
      await this.pending.done
    } else if (action === 'install' && this.pin && ['missing', 'failed', 'cancelled'].includes(this.status)) {
      const controller = new AbortController()
      this.pending = { controller, done: this.install(this.pin, controller.signal) }
      await this.pending.done
      this.pending = undefined
    } else if (action === 'remove' && ['installed', 'invalid', 'removeFailed'].includes(this.status)) {
      this.verified = null
      this.status = 'removing'
      try {
        await rm(this.stage, { recursive: true, force: true })
        await rm(this.root, { recursive: true, force: true })
        this.status = 'missing'
      } catch {
        this.status = 'removeFailed'
      }
    }
    return { version: this.pin?.version ?? '', status: this.status }
  }
}
