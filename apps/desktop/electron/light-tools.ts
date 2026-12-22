// Git Bash and cua-driver for Light, downloaded only when the user asks. Each lands in a
// `<name>-<version>` folder, the layout the device lookups already search.
import { spawn } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { app } from 'electron'
import { unzipSync } from 'fflate'

import { isLightVariant } from './install-stamp'
import { download, tarFiles } from './light-download'
import { verifyChannelDownload } from './updater/channel-native'
import type { LightToolName, LightToolsAction, LightToolsState } from './user-device/bridge-types'
import { CUA_DRIVER_FILES } from './user-device/descriptor'

export interface LightToolPin {
  url: string
  sha256: string
  version: string
  /** Rounded download size, shown before the user agrees to it. */
  megabytes: number
}

type Pins = Partial<Record<LightToolName, LightToolPin>>

const MAX_DOWNLOAD = 128 * 1024 * 1024
const MAX_EXPANDED = 384 * 1024 * 1024
const DOWNLOAD_TIMEOUT_MS = 30 * 60_000
const EXTRACT_TIMEOUT_MS = 10 * 60_000
const ENTRY: Record<LightToolName, string[]> = {
  git: [path.join('bin', 'bash.exe')],
  'cua-driver': CUA_DRIVER_FILES
}
const MEGABYTES: Record<LightToolName, Record<string, number>> = {
  git: { 'win32-arm64': 57, 'win32-x64': 57 },
  'cua-driver': {
    'darwin-arm64': 70,
    'darwin-x64': 70,
    'linux-arm64': 28,
    'linux-x64': 30,
    'win32-arm64': 30,
    'win32-x64': 32
  }
}

export function lightToolPins(target = `${process.platform}-${process.arch}`): Pins {
  const packages: Record<string, { version: string; artifacts: Record<string, { url: string; sha256: string }> }> =
    require('../../../pm/lock.json').packages
  const pins: Pins = {}
  for (const name of ['git', 'cua-driver'] as const) {
    const artifact = packages[name].artifacts[target]
    const megabytes = MEGABYTES[name][target]
    if (artifact && megabytes) {
      pins[name] = { megabytes, sha256: artifact.sha256, url: artifact.url, version: packages[name].version }
    }
  }
  return pins
}

/** Null outside Light. Windows keeps it out of the roaming profile: Git unpacks to hundreds of MB. */
export function lightToolsDir(): string | null {
  if (!isLightVariant()) {
    return null
  }
  const local = process.platform === 'win32' && process.env.LOCALAPPDATA
  return path.join(local ? path.join(local, app.getName()) : app.getPath('userData'), 'light-tools')
}

/** Portable Git is a 7-Zip program that unpacks itself, so this runs only the verified copy. */
function selfExtract(file: string, target: string, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    // No pipes: its post-install children would inherit them and outlive it.
    const child = spawn(file, [`-o${target}`, '-y'], {
      signal,
      stdio: 'ignore',
      timeout: EXTRACT_TIMEOUT_MS,
      windowsHide: true
    })
    child.on('error', reject)
    child.on('exit', code => (code === 0 ? resolve() : reject(new Error(`Git unpacking stopped (${code})`))))
  })
}

async function unpackInto(archive: string, target: string, signal: AbortSignal) {
  if (archive.endsWith('.exe')) {
    return selfExtract(archive, target, signal)
  }
  const bytes = await readFile(archive)
  const files: { name: string; mode: number; bytes: Uint8Array }[] = []
  if (archive.endsWith('.zip')) {
    let expanded = 0
    const entries = unzipSync(bytes, {
      filter: entry => {
        expanded += entry.originalSize
        if (expanded > MAX_EXPANDED) {
          throw new Error('Package too large')
        }
        return !entry.name.endsWith('/')
      }
    })
    files.push(...Object.entries(entries).map(([name, data]) => ({ bytes: data, mode: 0o755, name })))
  } else {
    for await (const entry of tarFiles(bytes, MAX_EXPANDED)) {
      files.push(entry)
    }
  }
  // The macOS archive wraps everything in one versioned folder; the others do not.
  const top = files[0]?.name.split('/')[0]
  const wrapped = files.every(file => file.name.startsWith(`${top}/`))
  for (const file of files) {
    signal.throwIfAborted()
    const out = path.join(target, wrapped ? file.name.slice(top.length + 1) : file.name)
    if (!out.startsWith(target + path.sep)) {
      throw new Error('Unsafe path in package')
    }
    await mkdir(path.dirname(out), { recursive: true })
    await writeFile(out, file.bytes, { flag: 'wx', mode: file.mode & 0o755 })
  }
}

/** A Windows antivirus scan can hold a new folder for a moment. */
async function moveInto(from: string, to: string) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await rename(from, to)
    } catch (error) {
      if (process.platform !== 'win32' || attempt >= 40) {
        throw error
      }
      await delay(250)
    }
  }
}

const removeTree = (dir: string) => rm(dir, { force: true, maxRetries: 10, recursive: true, retryDelay: 200 })

export interface LightToolsHost {
  root: string
  pins: Pins
  /** Which tools this computer lacks, whoever installed the others. */
  missing: () => LightToolName[]
  /** The installed set changed: look again and tell the gateways. */
  changed: () => void
  log: (line: string) => void
}

export class LightTools {
  private status: LightToolsState['status'] | null = null
  private percent: number | undefined
  private pending?: { controller: AbortController; done: Promise<void> }

  constructor(private readonly host: LightToolsHost) {}

  private folders(): string[] {
    try {
      return readdirSync(this.host.root)
    } catch {
      return []
    }
  }

  private owned(name: LightToolName) {
    return this.folders().filter(folder => folder.startsWith(`${name}-`))
  }

  /** Missing from this computer, or installed here at a version Light no longer pins. */
  private wanted(): LightToolName[] {
    const missing = this.host.missing()
    return (Object.keys(this.host.pins) as LightToolName[]).filter(name => {
      const owned = this.owned(name)
      return owned.length ? !owned.includes(`${name}-${this.host.pins[name]!.version}`) : missing.includes(name)
    })
  }

  private state(): LightToolsState {
    const wanted = this.wanted()
    const owned = (Object.keys(this.host.pins) as LightToolName[]).filter(name => this.owned(name).length)
    return {
      megabytes: wanted.reduce((sum, name) => sum + this.host.pins[name]!.megabytes, 0),
      percent: this.percent,
      status: this.status ?? (wanted.length ? 'missing' : owned.length ? 'installed' : 'none'),
      tools: wanted.length ? wanted : owned
    }
  }

  private async installOne(name: LightToolName, pin: LightToolPin, stage: string, signal: AbortSignal) {
    const archive = path.join(stage, path.basename(new URL(pin.url).pathname))
    const target = path.join(stage, name)
    await mkdir(target, { mode: 0o700, recursive: true })
    await download(archive, pin.url, signal, {
      limit: MAX_DOWNLOAD,
      onPercent: percent => (this.percent = percent),
      timeoutMs: DOWNLOAD_TIMEOUT_MS
    })
    this.percent = undefined
    const { size } = await stat(archive)
    await verifyChannelDownload([archive], { key: pin.url, sha256: pin.sha256, size })
    await unpackInto(archive, target, signal)
    if (!ENTRY[name].some(entry => existsSync(path.join(target, entry)))) {
      throw new Error(`The ${name} package has no program in it`)
    }
    signal.throwIfAborted()
    const outdated = this.owned(name)
    await moveInto(target, path.join(this.host.root, `${name}-${pin.version}`))
    // An older copy may still be running; the lookups already prefer the newer one.
    await Promise.allSettled(outdated.map(folder => removeTree(path.join(this.host.root, folder))))
  }

  private async install(signal: AbortSignal) {
    const stage = path.join(this.host.root, '.partial')
    this.status = 'installing'
    try {
      for (const name of this.wanted()) {
        await removeTree(stage)
        await this.installOne(name, this.host.pins[name]!, stage, signal)
      }
      this.status = null
    } catch (error) {
      this.status = signal.aborted ? 'cancelled' : 'failed'
      this.host.log(`[light-tools] install ${this.status}: ${error instanceof Error ? error.message : String(error)}`)
    } finally {
      this.percent = undefined
      await removeTree(stage).catch(() => undefined)
      this.host.changed()
    }
  }

  private async remove() {
    this.status = 'removing'
    // Aside first: Windows refuses to move a folder in use, where deleting it would stop halfway.
    const aside = `${this.host.root}.removed`
    try {
      if (existsSync(this.host.root)) {
        await removeTree(aside)
        await moveInto(this.host.root, aside)
      }
      await removeTree(aside)
      this.status = null
    } catch (error) {
      this.status = 'removeFailed'
      this.host.log(`[light-tools] remove failed: ${error instanceof Error ? error.message : String(error)}`)
    } finally {
      this.host.changed()
    }
  }

  async act(action: LightToolsAction): Promise<LightToolsState> {
    if (action === 'cancel') {
      this.pending?.controller.abort()
      await this.pending?.done
    } else if (action !== 'state' && !this.pending) {
      const controller = new AbortController()
      this.pending = { controller, done: action === 'install' ? this.install(controller.signal) : this.remove() }
      await this.pending.done
      this.pending = undefined
    }
    return this.state()
  }
}
