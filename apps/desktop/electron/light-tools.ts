// Git Bash and cua-driver for Light. A Windows build carries Git's package and unpacks it once something
// needs it; the rest is downloaded only when the user asks. Each lands in a `<name>-<version>` folder,
// the layout the device lookups already search.
import { spawn } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { copyFile, mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { app } from 'electron'
import { unzipSync } from 'fflate'

import { resolveDesktopUserData } from './data-paths'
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
  /** This build's own copy of the package: nothing to download. */
  bundled?: string
}

type Pins = Partial<Record<LightToolName, LightToolPin>>

/** Staged by scripts/bundles/desktop_prepare.py. Not named `.exe`: signing it would break its pinned hash. */
const BUNDLED_GIT = 'portable-git.sfx'
const MAX_DOWNLOAD = 128 * 1024 * 1024
const MAX_EXPANDED = 384 * 1024 * 1024
const DOWNLOAD_TIMEOUT_MS = 30 * 60_000
const EXTRACT_TIMEOUT_MS = 10 * 60_000
/** What the lookups run: bash for commands, git for plugins. */
const GIT_FILES = [path.join('bin', 'bash.exe'), path.join('cmd', 'git.exe')]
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

export function lightToolPins(
  target = `${process.platform}-${process.arch}`,
  resources = process.resourcesPath || ''
): Pins {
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
  const bundled = path.join(resources, BUNDLED_GIT)
  if (pins.git && existsSync(bundled)) {
    pins.git.bundled = bundled
  }
  return pins
}

/** Null outside Light. Windows keeps it out of the roaming profile: Git unpacks to hundreds of MB.
 *  An isolated run keeps its own, or removing its tools would remove the installed app's. */
export function lightToolsDir(): string | null {
  if (!isLightVariant()) {
    return null
  }
  const local = process.platform === 'win32' && process.env.LOCALAPPDATA
  const base = local ? resolveDesktopUserData(path.join(local, app.getName())) : app.getPath('userData')
  return path.join(base, 'light-tools')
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
async function moveInto(from: string, to: string, signal?: AbortSignal) {
  for (let attempt = 0; ; attempt++) {
    signal?.throwIfAborted()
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

function hasProgram(name: LightToolName, folder: string) {
  const has = (file: string) => existsSync(path.join(folder, file))
  return name === 'git' ? GIT_FILES.every(has) : CUA_DRIVER_FILES.some(has)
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
  /** The user removed the tools: they come back only when the user allows an agent or asks for them. */
  private removed = false
  private active?: LightToolName[]
  private pending?: { controller: AbortController; done: Promise<void> }
  /** Settles once a running job has this build's own tools in place, before any download it goes on to. */
  private unpacked?: PromiseWithResolvers<void>
  /** This build's own Git is being put in place: it counts as packed until `changed` has announced it. */
  private settling = false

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

  /** Missing from this computer, or installed here at a version Light no longer pins or without its program. */
  private wanted(): LightToolName[] {
    const missing = this.host.missing()
    return (Object.keys(this.host.pins) as LightToolName[]).filter(name => {
      const pinned = path.join(this.host.root, `${name}-${this.host.pins[name]!.version}`)
      return this.owned(name).length ? !hasProgram(name, pinned) : missing.includes(name)
    })
  }

  /** Aside first: Windows refuses to move a folder in use, where deleting it would stop halfway. */
  private async discard(folder: string) {
    const aside = `${this.host.root}.removed`
    await removeTree(aside)
    await moveInto(folder, aside)
    await removeTree(aside)
  }

  private state(): LightToolsState {
    const wanted = this.wanted()
    const downloads = wanted.filter(name => !this.host.pins[name]!.bundled)
    const installed = (Object.keys(this.host.pins) as LightToolName[]).filter(name => this.owned(name).length)
    const tools = this.active ?? (downloads.length ? downloads : wanted)
    return {
      installed,
      megabytes: tools
        .filter(name => downloads.includes(name))
        .reduce((sum, name) => sum + this.host.pins[name]!.megabytes, 0),
      percent: this.percent,
      status: this.status ?? (wanted.length ? 'missing' : installed.length ? 'installed' : 'none'),
      tools: tools.length ? tools : installed
    }
  }

  private async installOne(name: LightToolName, pin: LightToolPin, stage: string, signal: AbortSignal) {
    const archive = path.join(stage, path.basename(new URL(pin.url).pathname))
    const target = path.join(stage, name)
    await mkdir(target, { mode: 0o700, recursive: true })
    if (pin.bundled) {
      // Copied out first: other programs may not start one inside a packaged Windows app.
      await copyFile(pin.bundled, archive)
    } else {
      await download(archive, pin.url, signal, {
        limit: MAX_DOWNLOAD,
        onPercent: percent => (this.percent = percent),
        timeoutMs: DOWNLOAD_TIMEOUT_MS
      })
      this.percent = undefined
    }
    const { size } = await stat(archive)
    await verifyChannelDownload([archive], { key: pin.url, sha256: pin.sha256, size })
    await unpackInto(archive, target, signal)
    if (!hasProgram(name, target)) {
      throw new Error(`The ${name} package has no program in it`)
    }
    signal.throwIfAborted()
    const folder = `${name}-${pin.version}`
    const outdated = this.owned(name).filter(owned => owned !== folder)
    if (existsSync(path.join(this.host.root, folder))) {
      await this.discard(path.join(this.host.root, folder))
    }
    await moveInto(target, path.join(this.host.root, folder), signal)
    for (const old of outdated) {
      // Still running, it stays whole; the lookups already prefer the newer one.
      await this.discard(path.join(this.host.root, old)).catch(() => undefined)
    }
  }

  private async install(names: LightToolName[], signal: AbortSignal) {
    const stage = path.join(this.host.root, '.partial')
    let ended: LightToolsState['status'] | null
    this.status = 'installing'
    this.removed = false
    this.unpacked = Promise.withResolvers()
    this.active = names
    try {
      for (const name of names) {
        await removeTree(stage)
        this.settling ||= name === 'git' && Boolean(this.host.pins.git?.bundled)
        await this.installOne(name, this.host.pins[name]!, stage, signal)
        if (this.host.pins[name]!.bundled && name !== names.at(-1)) {
          this.settling = false
          this.host.changed()
          this.unpacked?.resolve()
        }
      }
      ended = null
    } catch (error) {
      ended = signal.aborted ? 'cancelled' : 'failed'
      this.host.log(`[light-tools] install ${ended}: ${error instanceof Error ? error.message : String(error)}`)
    }
    this.percent = undefined
    // Another action does nothing until this job is over, so say so only then.
    await removeTree(stage).catch(() => undefined)
    this.status = ended
    this.active = undefined
    this.unpacked = undefined
    this.settling = false
    this.host.changed()
  }

  private async remove() {
    this.status = 'removing'
    // Even if deleting fails halfway: the folder may already be out of use.
    this.removed = true
    try {
      // Nothing to move when an earlier try got that far: finish deleting it.
      await (existsSync(this.host.root) ? this.discard(this.host.root) : removeTree(`${this.host.root}.removed`))
      this.status = null
    } catch (error) {
      this.status = 'removeFailed'
      this.host.log(`[light-tools] remove failed: ${error instanceof Error ? error.message : String(error)}`)
    } finally {
      this.host.changed()
    }
  }

  private run(job: (signal: AbortSignal) => Promise<void>) {
    const controller = new AbortController()
    const done = job(controller.signal).finally(() => (this.pending = undefined))
    this.pending = { controller, done }
    return done
  }

  /**
   * This build's own Git while it is still packed: where its bash will be, whether the user removed it or the last
   * try ended without it, and whether it is going in now (an older one it replaces may already be gone).
   */
  packedGit(): { gaveUp: boolean; settling: boolean; shell: string } | null {
    const pin = this.host.pins.git

    return pin?.bundled && (this.settling || this.wanted().includes('git'))
      ? {
          gaveUp: this.removed || this.status === 'failed' || this.status === 'cancelled',
          settling: this.settling,
          shell: path.join(this.host.root, `git-${pin.version}`, GIT_FILES[0])
        }
      : null
  }

  /** Something needs a tool this build carries. True once every such tool is in place. */
  async unpackBundled(): Promise<boolean> {
    const missing = () => this.wanted().filter(name => this.host.pins[name]!.bundled)
    // A job already on a tool settles it for this caller too: never start over what failed or the user cancelled.
    const joined = this.active ?? []
    await (this.unpacked ? Promise.race([this.pending?.done, this.unpacked.promise]) : this.pending?.done)
    const names = missing().filter(name => !joined.includes(name))
    if (names.length) {
      await (this.pending?.done ?? this.run(signal => this.install(names, signal)))
    }
    return Object.values(this.host.pins).some(pin => pin.bundled) && !missing().length
  }

  async act(action: LightToolsAction): Promise<LightToolsState> {
    if (action === 'cancel') {
      this.pending?.controller.abort()
      await this.pending?.done
    } else if (action !== 'state' && !this.pending) {
      await this.run(action === 'install' ? signal => this.install(this.wanted(), signal) : () => this.remove())
    }
    return this.state()
  }
}
