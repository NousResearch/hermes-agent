/** `<app data>/hermes/light-agent/`: one `<build>/agent-payload` per build, apart from full Desktop's
 *  copies so that neither app's cleanup removes the other's. */
import { createHash, randomUUID } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'

import { payloadCopiesRoot } from '../appimage-payload'
import { platformDefaultHermesHome } from '../data-paths'
import { isCanaryTag, releaseTagVersion } from '../feature-flags'
import type { InstallStamp, LocalChoice, PayloadRuntime } from '../install-stamp'
import { bundledPayload, type PayloadInfo } from '../payload-backend'
import { writeSettingFile, writeSettingFileIfChanged } from '../setting-file'
import { readPayloadInstallStamp } from '../stable-bundle-guard'
import { aliasedPayload, isPackagedApp } from '../windows-package-alias'

import { isNewerRelease, LocalAgentFailure } from './release'

const PAYLOAD = 'agent-payload'
// The marker hermes_cli/bundled_app.py reads to find the app that owns a copy.
const MARKER = 'complete.json'
const RECORD = 'agent.json'
const PARTIAL = '.partial-'
const BUILD = /^[\w][\w.+-]*$/

export interface AgentBuild {
  key: string
  dir: string
  tag: string
  version: string
  /** Unpacked ahead of the app update it belongs to. */
  staged: boolean
  payload: PayloadInfo
}

/** What the user chose. Its presence is what makes Light offer This device. */
export interface AgentRecord {
  /** The build in use. Empty when another install's agent is borrowed. */
  build: string
  /** Set when another install's agent is borrowed: the folder holding its payload, or '' for a source install. */
  borrowed: null | string
  fallback: string
  chosen?: LocalChoice[]
}

/** Outside the app: a signed .app must not change, and Windows lets no other program start one inside a
 *  package. On Windows also outside the Hermes home, which is in the same folder. */
function appDataRoot(env: NodeJS.ProcessEnv, home: string, platform: NodeJS.Platform): string {
  if (platform === 'win32') {
    return path.join(env.LOCALAPPDATA || path.join(home, 'AppData', 'Local'), 'HermesLight')
  }

  return platform === 'darwin'
    ? path.join(home, 'Library', 'Application Support')
    : path.dirname(path.dirname(payloadCopiesRoot(env, home)))
}

/** One store per channel, Hermes home and overridden app data folder, each of which has its own app lock. */
export function agentStoreRoot(
  env: NodeJS.ProcessEnv,
  home: string,
  hermesHome: string,
  tag: string,
  platform: NodeJS.Platform = process.platform
): string {
  const channel = isCanaryTag(tag) ? '' : 'stable'
  const data = path.join(appDataRoot(env, home, platform), ...(channel ? ['hermes', channel] : []))
  const userData = env.HERMES_DESKTOP_USER_DATA_DIR
    ? path.resolve(env.HERMES_DESKTOP_USER_DATA_DIR)
    : env.HERMES_DATA_DIR_SUFFIX || ''

  if (!userData && path.resolve(hermesHome) === path.resolve(platformDefaultHermesHome(home, env, platform))) {
    return path.join(data, 'hermes', 'light-agent')
  }

  const owner = createHash('sha256').update(`${path.resolve(hermesHome)}\0${userData}`).digest('hex').slice(0, 12)

  // hermes_cli/bundled_app.py knows the store by these last two names.
  return path.join(data, 'hermes', 'isolated', owner, 'hermes', 'light-agent')
}

export const downloadsDir = (root: string) => path.join(root, '.downloads')

function readJson(file: string): null | Record<string, unknown> {
  try {
    const value: unknown = JSON.parse(fs.readFileSync(file, 'utf8'))

    return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
  } catch {
    return null
  }
}

/** Every build folder a CLI link in `binDir` points into, also one whose folder is gone. */
export function linkedPayloads(root: string, binDir: string): string[] {
  let names: string[] = []

  try {
    names = fs.readdirSync(binDir)
  } catch {
    return []
  }

  const found = new Set<string>()

  for (const name of names) {
    try {
      const [key, payload] = path
        .relative(root, path.resolve(binDir, fs.readlinkSync(path.join(binDir, name))))
        .split(path.sep)

      if (BUILD.test(key) && payload === PAYLOAD) {
        found.add(path.join(root, key, PAYLOAD))
      }
    } catch {
      // Not a link.
    }
  }

  return [...found]
}

export function readRecord(root: string): AgentRecord | null {
  const raw = readJson(path.join(root, RECORD))

  if (!raw) {
    return null
  }

  const text = (value: unknown) => (typeof value === 'string' ? value : '')

  return {
    build: BUILD.test(text(raw.build)) ? text(raw.build) : '',
    borrowed: typeof raw.borrowed === 'string' ? raw.borrowed : null,
    fallback: text(raw.fallback),
    ...(Array.isArray(raw.chosen) ? { chosen: raw.chosen.filter(c => c === 'default' || c === 'lastUsed') } : {})
  }
}

/** False only when there is no record, not when it cannot be read. */
export function recordExists(root: string): boolean {
  try {
    fs.lstatSync(path.join(root, RECORD))

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException).code !== 'ENOENT'
  }
}

export function writeRecord(root: string, record: AgentRecord | null): void {
  if (record) {
    writeSettingFile(path.join(root, RECORD), record)
  } else {
    fs.rmSync(path.join(root, RECORD), { force: true })
  }
}

const inside = (value: unknown): value is string =>
  typeof value === 'string' && value !== '' && !path.isAbsolute(value) && !value.split('/').includes('..')

function validRuntime(runtime: PayloadRuntime | undefined): boolean {
  return Boolean(
    runtime &&
    [runtime.repoDir, runtime.toolsDir, runtime.storePython, runtime.sitePackages].every(inside) &&
    runtime.commands &&
    inside(runtime.commands.hermes) &&
    Object.values(runtime.commands).every(inside)
  )
}

/** The payload in `<dir>/agent-payload` when its launcher and interpreter are there. */
export function readPayload(dir: string): null | { payload: PayloadInfo; stamp: Readonly<InstallStamp> } {
  const stamp = readPayloadInstallStamp(path.join(dir, PAYLOAD))
  const payload = stamp && validRuntime(stamp.runtime) ? bundledPayload(dir, stamp) : null

  try {
    if (!stamp || !payload) {
      return null
    }

    if (isPackagedApp(dir)) {
      const aliased = aliasedPayload(payload)

      return aliased && { payload: aliased, stamp }
    }

    fs.accessSync(payload.shim, fs.constants.X_OK)
    fs.accessSync(payload.storePython, fs.constants.X_OK)

    return { payload, stamp }
  } catch {
    return null
  }
}

const realOr = (dir: string): string => {
  try {
    return fs.realpathSync(dir)
  } catch {
    return dir
  }
}

/** The folder holding the payload that `binDir`'s CLI link runs in place, as an unpacked AppImage does.
 *  Copies in the shared cache and in Light's stores are judged by their owners' rules instead. */
export function linkedInPlace(binDir: string, cache: string): null | string {
  const payload = path.dirname(path.dirname(realOr(path.join(binDir, 'hermes'))))
  const dir = path.dirname(payload)
  const store = path.dirname(dir)

  if (
    path.basename(payload) !== PAYLOAD ||
    store === realOr(cache) ||
    store.endsWith(path.join(path.sep, 'hermes', 'light-agent'))
  ) {
    return null
  }

  return readPayload(dir) ? dir : null
}

export function readBuild(root: string, key: string): AgentBuild | null {
  if (!key) {
    return null
  }

  const dir = path.join(root, key)
  const marker = readJson(path.join(dir, MARKER))
  const found = marker?.key === key ? readPayload(dir) : null
  const tag = found?.stamp.tag ?? ''
  const version = releaseTagVersion(tag)

  return found && version ? { key, dir, tag, version, staged: marker?.staged === true, payload: found.payload } : null
}

function entries(root: string): string[] {
  try {
    return fs
      .readdirSync(root, { withFileTypes: true })
      .filter(entry => entry.isDirectory())
      .map(entry => entry.name)
  } catch {
    return []
  }
}

/** Every build folder, damaged ones included. */
export const buildKeys = (root: string) => entries(root).filter(name => BUILD.test(name))

/** Newest first. */
export function listBuilds(root: string): AgentBuild[] {
  return buildKeys(root)
    .map(key => readBuild(root, key))
    .filter(build => build !== null)
    .sort((a, b) => (isNewerRelease(a.version, b.version) ? -1 : isNewerRelease(b.version, a.version) ? 1 : 0))
}

export function markBuild(
  dir: string,
  key: string,
  { staged, appImage }: { staged: boolean; appImage?: string }
): void {
  writeSettingFileIfChanged(path.join(dir, MARKER), {
    key,
    channel: isCanaryTag(readPayloadInstallStamp(path.join(dir, PAYLOAD))?.tag) ? 'canary' : 'stable',
    ...(appImage ? { appImagePath: appImage } : {}),
    ...(staged ? { staged: true } : {})
  })
}

/** An antivirus scan on Windows can hold a new folder for a moment. A folder in use stays refused. */
async function moveFolder(from: string, to: string): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fs.promises.rename(from, to)
    } catch (error) {
      if (process.platform !== 'win32' || attempt >= 40 || (error as NodeJS.ErrnoException).code === 'ENOENT') {
        throw error
      }

      await sleep(250)
    }
  }
}

const deleteFolder = (dir: string) =>
  fs.promises.rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })

/** Under a partial name first, so an interrupted delete never leaves half a build that looks complete. */
export async function discardBuild(root: string, key: string): Promise<void> {
  const doomed = path.join(root, `${PARTIAL}${randomUUID()}`)

  try {
    await moveFolder(path.join(root, key), doomed)
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return
    }

    throw error
  }

  await deleteFolder(doomed)
}

export async function discardPartials(root: string): Promise<void> {
  for (const name of entries(root).filter(entry => entry.startsWith(PARTIAL))) {
    await deleteFolder(path.join(root, name))
  }
}

/** Python files bytecode under the source's absolute path, so a removed build's is never read again. */
export async function discardOrphanedBytecode(root: string, cache: string): Promise<void> {
  if (!path.isAbsolute(cache)) {
    return
  }

  const real = await fs.promises.realpath(root).catch(() => root)

  for (const mirror of new Set([path.join(cache, root), path.join(cache, real)])) {
    for (const name of entries(mirror)) {
      if (!fs.existsSync(path.join(root, name))) {
        await fs.promises.rm(path.join(mirror, name), { recursive: true, force: true })
      }
    }
  }
}

export interface NewBuild {
  tag: string
  commit: string
  staged: boolean
  appImage?: string
  unpack: (into: string) => Promise<void>
  /** Throws to refuse the unpacked build. */
  accept: (payload: PayloadInfo) => Promise<void>
}

/** Each install gets its own folder: a repair must not land on the path a running process still uses. */
export async function addBuild(root: string, build: NewBuild): Promise<AgentBuild> {
  const id = randomUUID().slice(0, 8)
  const partial = path.join(root, `${PARTIAL}${id}`)
  // Short on Windows: some programs in a payload cannot open paths longer than 260 characters.
  const key = process.platform === 'win32' ? id : `${build.tag}-${id}`
  await fs.promises.mkdir(partial, { recursive: true, mode: 0o700 })

  try {
    await build.unpack(partial)
    const found = readPayload(partial)

    if (!found || found.stamp.tag !== build.tag || found.stamp.commit !== build.commit) {
      throw new LocalAgentFailure('verify', `The download does not hold the agent of ${build.tag}`)
    }

    await build.accept(found.payload)
    markBuild(partial, key, build)
    await moveFolder(partial, path.join(root, key))
  } catch (error) {
    await deleteFolder(partial).catch(() => undefined)
    throw error
  }

  const added = readBuild(root, key)

  if (!added) {
    throw new LocalAgentFailure('failed', `${key} disappeared after it was installed`)
  }

  return added
}
