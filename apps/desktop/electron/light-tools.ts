// What a remote agent needs on this computer and Light carries: Python, Node, uv, ripgrep and cua-driver (the
// toolkit), and Git Bash on Windows. Each is put into a `<name>-<version>` folder once something needs it.
import { spawn } from 'node:child_process'
import { constants, existsSync, readdirSync, readFileSync } from 'node:fs'
import { copyFile, cp, mkdir, rename, rm, stat } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { app } from 'electron'

import { resolveDesktopUserData } from './data-paths'
import { isLightVariant } from './install-stamp'
import { verifyChannelDownload } from './updater/channel-native'
import type { LightToolName, LightToolsAction, LightToolsState } from './user-device/bridge-types'

export interface LightToolPin {
  version: string
  /** This build's own copy. */
  bundled: string
  /** Puts the tool into the empty folder *target*. */
  place: (bundled: string, target: string, signal: AbortSignal) => Promise<void>
}

type Pins = Partial<Record<LightToolName, LightToolPin>>

/** Both staged by scripts/bundles/light_tools.py. Git is not named `.exe`: signing it would break its pinned hash. */
const BUNDLED_GIT = 'portable-git.sfx'
const BUNDLED_TOOLKIT = 'device-tools'
/** Names the exact tool versions, and is the last file the build writes. */
const TOOLKIT_ID = 'toolkit.json'
const EXTRACT_TIMEOUT_MS = 10 * 60_000
/** What the lookups run: bash for commands, git for plugins. */
const GIT_FILES = [path.join('bin', 'bash.exe'), path.join('cmd', 'git.exe')]

function toolkitVersion(folder: string): null | string {
  try {
    const { id } = JSON.parse(readFileSync(path.join(folder, TOOLKIT_ID), 'utf8')) as { id?: unknown }
    return typeof id === 'string' && /^[a-f0-9]{16}$/.test(id) ? id : null
  } catch {
    return null
  }
}

export function lightToolPins(
  target = `${process.platform}-${process.arch}`,
  resources = process.resourcesPath || ''
): Pins {
  const pins: Pins = {}
  const sfx = path.join(resources, BUNDLED_GIT)
  const { version, artifacts } = require('../../../pm/lock.json').packages.git
  const artifact: undefined | { url: string; sha256: string } = artifacts[target]
  if (artifact && existsSync(sfx)) {
    pins.git = { bundled: sfx, place: (from, to, signal) => placeGit(from, to, artifact, signal), version }
  }
  const toolkit = path.join(resources, BUNDLED_TOOLKIT)
  const id = toolkitVersion(toolkit)
  if (id) {
    pins.toolkit = { bundled: toolkit, place: placeToolkit, version: id }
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

async function placeGit(bundled: string, target: string, pin: { url: string; sha256: string }, signal: AbortSignal) {
  // Copied out first: other programs may not start one inside a packaged Windows app.
  const program = `${target}.exe`
  await copyFile(bundled, program)
  const { size } = await stat(program)
  await verifyChannelDownload([program], { key: pin.url, sha256: pin.sha256, size })
  await selfExtract(program, target, signal)
}

/** Out of the app: Windows lets no other program start one inside a package, an AppImage's mount ends with the app,
 *  and what an agent installs with pip or npm must not change a signed app. */
async function placeToolkit(bundled: string, target: string) {
  await cp(bundled, target, { mode: constants.COPYFILE_FICLONE, recursive: true, verbatimSymlinks: true })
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
  return name === 'git' ? GIT_FILES.every(has) : has(TOOLKIT_ID)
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
  /** The user removed the tools: they come back only when the user allows an agent or asks for them. */
  private removed = false
  private active?: LightToolName[]
  private pending?: { controller: AbortController; done: Promise<void> }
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
    const installed = (Object.keys(this.host.pins) as LightToolName[]).filter(name => this.owned(name).length)
    const tools = this.active ?? wanted
    return {
      installed,
      status: this.status ?? (wanted.length ? 'missing' : installed.length ? 'installed' : 'none'),
      tools: tools.length ? tools : installed
    }
  }

  /** Where agents find the toolkit, once it is in place. An older one serves until the new one is. */
  toolkitDir(): null | string {
    const folders = this.owned('toolkit').map(folder => path.join(this.host.root, folder))
    const pinned = path.join(this.host.root, `toolkit-${this.host.pins.toolkit?.version}`)
    return [pinned, ...folders].find(folder => hasProgram('toolkit', folder)) ?? null
  }

  private async installOne(name: LightToolName, pin: LightToolPin, stage: string, signal: AbortSignal) {
    const target = path.join(stage, name)
    await mkdir(target, { mode: 0o700, recursive: true })
    await pin.place(pin.bundled, target, signal)
    if (!hasProgram(name, target)) {
      throw new Error(`The ${name} package has no program in it`)
    }
    signal.throwIfAborted()
    const folder = `${name}-${pin.version}`
    const outdated = this.owned(name).filter(owned => owned !== folder)
    if (name === 'toolkit') {
      // Downloaded on request by earlier Light builds; the toolkit has it.
      outdated.push(...this.folders().filter(old => old.startsWith('cua-driver-')))
    }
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
    // Git alone, for a plugin, does not bring back a toolkit the user removed.
    this.removed &&= Boolean(this.host.pins.toolkit) && !names.includes('toolkit')
    this.active = names
    try {
      for (const name of names) {
        await removeTree(stage)
        this.settling ||= name === 'git'
        await this.installOne(name, this.host.pins[name]!, stage, signal)
      }
      ended = null
    } catch (error) {
      ended = signal.aborted ? 'cancelled' : 'failed'
      this.host.log(`[light-tools] install ${ended}: ${error instanceof Error ? error.message : String(error)}`)
    }
    // Another action does nothing until this job is over, so say so only then.
    await removeTree(stage).catch(() => undefined)
    this.status = ended
    this.active = undefined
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

  /** The toolkit is still inside the app and will be put in place for the next agent that is allowed. */
  packedToolkit(): boolean {
    return (
      !this.removed &&
      this.status !== 'failed' &&
      this.status !== 'cancelled' &&
      Boolean(this.host.pins.toolkit) &&
      this.wanted().includes('toolkit')
    )
  }

  /**
   * This build's own Git while it is still packed: where its bash will be, whether the user removed it or the last
   * try ended without it, and whether it is going in now (an older one it replaces may already be gone).
   */
  packedGit(): { gaveUp: boolean; settling: boolean; shell: string } | null {
    const pin = this.host.pins.git

    return pin && (this.settling || this.wanted().includes('git'))
      ? {
          gaveUp: this.removed || this.status === 'failed' || this.status === 'cancelled',
          settling: this.settling,
          shell: path.join(this.host.root, `git-${pin.version}`, GIT_FILES[0])
        }
      : null
  }

  /** Something needs the tools this build carries, or *only* one of them. True once they are in place. */
  async unpackBundled(only?: LightToolName): Promise<boolean> {
    const needed = (name: LightToolName) => !only || name === only
    // A job already on a tool settles it for this caller too: never start over what failed or the user cancelled.
    const joined = this.active ?? []
    await this.pending?.done
    const names = this.wanted().filter(name => needed(name) && !joined.includes(name))
    if (names.length) {
      await (this.pending?.done ?? this.run(signal => this.install(names, signal)))
    }
    return (Object.keys(this.host.pins) as LightToolName[]).some(needed) && !this.wanted().some(needed)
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
