/**
 * An AppImage mounts itself at a new /tmp/.mount_* on every launch and unmounts on quit, so CLI
 * links, the gateway and service units must not run the agent payload from there. The first launch
 * of each build unpacks the payload to <XDG data>/hermes/bundles/<build>/agent-payload; every launch
 * of that build runs the copy. Other installs, and AppImages run extracted, keep their own payload.
 */
import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import { packagedReleaseChannel } from './app-version'
import { mountTypeFor, payloadCopyKey } from './appimage-payload-shared.mjs'
import { spawnTiedRuntime } from './appimage-runtime'
import { hasBundleCliLinks, removeBundleCliLinks } from './cli-provision'
import { INSTALL_STAMP, type InstallStamp } from './install-stamp'
import { ownAppImage } from './relaunch-target'
import { bundleStampVersion, readPayloadInstallStamp } from './stable-bundle-guard'

export { mountTypeFor, payloadCopyKey }

export type BootProgress = (phase: string, message: string, progress: number) => Promise<void> | void

export interface PayloadTally {
  entries: number
  files: number
  links: number
  bytes: number
}

export interface PayloadCopyPlan {
  /** The AppImage file, whose runtime unpacks the payload. */
  appimage: string
  /** The mounted artifact's agent-payload. */
  source: string
  /** <XDG data>/hermes/bundles, one directory per build. */
  root: string
  key: string
  /** Optional stamp metadata recorded in complete.json for upgrade/downgrade inspection. */
  version?: string | null
  channel?: string | null
}

export interface StagedUpgradeMeta {
  previousBuildKey: string | null
  previousPayloadDir: string | null
}

export interface CompletedAppImageBuild {
  key: string
  dir: string
  payloadDir: string
  version: string | null
  appImagePath: string | null
  channel: string | null
  /** True while a new upgrade payload is staged before the old installed AppImage has been replaced. */
  staged?: boolean
  stamp: Readonly<InstallStamp> | null
  lastUsedMs: number
}

export interface PayloadCopyHost {
  plan: PayloadCopyPlan
  binDir: string
  log: (line: string) => void
  progress?: BootProgress
  freeBytes?: (dir: string) => Promise<number>
  /** Paths live processes run from or hold open (/proc/<pid>/exe and /proc/<pid>/fd). */
  livePaths?: () => Promise<string[]>
  /** Where `hermes gateway install` writes systemd units (see gatewayUnitDirs). */
  serviceUnitDirs?: string[]
  isAlive?: (pid: number) => boolean
  pid?: number
  /** Write `staged: true` into complete.json until an in-place upgrade finishes replacing the prior build. */
  staged?: boolean
  /** Keep stale builds that still have a managed CLI symlink in `binDir` pointing into them. */
  preserveCliLinked?: boolean
  /** Unpacking an update ahead of its restart: yield to the user's work, and never evict a copy that has been used. */
  background?: boolean
}

export interface RunnableResourcesHost extends Omit<PayloadCopyHost, 'plan'> {
  platform: NodeJS.Platform
  execPath: string
  env: NodeJS.ProcessEnv
  home: string
  resourcesPath: string
  stamp: Readonly<InstallStamp> | null
  readMountinfo: () => Promise<string>
}

const PAYLOAD_DIR = 'agent-payload'
const MARKER = 'complete.json'
const PARTIAL_PREFIX = '.partial-'
const BLOCK_SLACK_BYTES = 4096
const RESERVE_BYTES = 1024 ** 3
const TALLY_DIRECTORIES = 64

/** hermes_cli/gateway.py user_systemd_unit_dir() and _SYSTEM_UNIT_DIR. */
export function gatewayUnitDirs(env: NodeJS.ProcessEnv, home: string): string[] {
  const xdg: string | undefined = env.XDG_CONFIG_HOME?.trim()

  return [path.join(xdg || path.join(home, '.config'), 'systemd', 'user'), '/etc/systemd/system']
}

export function payloadCopiesRoot(env: NodeJS.ProcessEnv, home: string): string {
  const xdg: string | undefined = env.XDG_DATA_HOME

  return path.join(xdg && path.isAbsolute(xdg) ? xdg : path.join(home, '.local', 'share'), 'hermes', 'bundles')
}

export function servedFromFuse(resourcesPath: string, mountinfo: string): boolean {
  return /^fuse(\.|blk$|$)/.test(mountTypeFor(resourcesPath, mountinfo) ?? '')
}

/** Only a payload served from the AppImage's FUSE mount is copied; an extracted AppImage runs in place. */
export function payloadCopyPlan(
  host: Pick<RunnableResourcesHost, 'env' | 'home' | 'resourcesPath' | 'stamp' | 'log'>,
  mountinfo: string
): PayloadCopyPlan | null {
  if (!servedFromFuse(host.resourcesPath, mountinfo)) {
    return null
  }

  const key: string | null = payloadCopyKey(host.stamp)

  if (!key) {
    host.log('[payload] the install stamp cannot tell builds apart; running from the AppImage mount')

    return null
  }

  const version = bundleStampVersion(host.stamp)
  const channel = packagedReleaseChannel(host.stamp)

  return {
    appimage: host.env.APPIMAGE!,
    source: path.join(host.resourcesPath, PAYLOAD_DIR),
    root: payloadCopiesRoot(host.env, host.home),
    key,
    ...(version ? { version } : {}),
    ...(channel ? { channel } : {})
  }
}

/** A few directories at a time: the main process walks ~130k entries here, and all at once stalls every window. */
export async function tallyTree(root: string): Promise<PayloadTally> {
  const tally: PayloadTally = { entries: 0, files: 0, links: 0, bytes: 0 }
  const pending: string[] = [root]

  while (pending.length > 0) {
    await Promise.all(
      pending.splice(0, TALLY_DIRECTORIES).map(async (dir): Promise<void> => {
        for (const entry of await fs.promises.readdir(dir, { withFileTypes: true })) {
          const full: string = path.join(dir, entry.name)
          tally.entries += 1

          if (entry.isDirectory()) {
            pending.push(full)
          } else if (entry.isSymbolicLink()) {
            tally.links += 1
          } else {
            const { size } = await fs.promises.lstat(full)
            tally.files += 1
            tally.bytes += size
          }
        }
      })
    )
  }

  return tally
}

const copyTree = (from: string, to: string): Promise<void> =>
  fs.promises.cp(from, to, {
    recursive: true,
    verbatimSymlinks: true,
    preserveTimestamps: true,
    errorOnExist: true,
    force: false
  })

function appImageExtract(appimage: string, cwd: string, background: boolean): Promise<void> {
  return new Promise((resolve, reject) => {
    const args: string[] = ['--appimage-extract', `resources/${PAYLOAD_DIR}/*`]
    const child = background
      ? spawnTiedRuntime(appimage, args, cwd)
      : spawn(appimage, args, { cwd, stdio: ['ignore', 'ignore', 'pipe'] })

    let stderr = ''
    child.stdout?.resume()
    child.stderr.on('data', (chunk: Buffer) => void (stderr = `${stderr}${chunk}`.slice(-2000)))
    child.on('error', reject)
    child.on('close', (code: number | null) =>
      code === 0 ? resolve() : reject(new Error(`--appimage-extract exited ${code}: ${stderr.trim()}`))
    )
  })
}

/** The AppImage runtime unpacks its own squashfs over ten times faster than a copy read back through the mount. */
async function unpackPayload(host: PayloadCopyHost, target: string): Promise<void> {
  const { appimage, source } = host.plan
  const unpacked: string = path.join(path.dirname(target), 'squashfs-root')

  try {
    await appImageExtract(appimage, path.dirname(target), Boolean(host.background))
    await fs.promises.rename(path.join(unpacked, 'resources', PAYLOAD_DIR), target)
  } catch (error) {
    // Reading it all back through the mount is slow and busy; the update's own launch can do that if it must.
    if (host.background) {
      throw error
    }

    host.log(`[payload] ${appimage} could not unpack its payload (${String(error)}); copying it from the mount`)
    // A failed unpack can hold most of the payload; the space check allowed for one tree, not two.
    await fs.promises.rm(target, { recursive: true, force: true })
    await fs.promises.rm(unpacked, { recursive: true, force: true })
    await copyTree(source, target)
  } finally {
    await fs.promises.rm(unpacked, { recursive: true, force: true })
  }
}

async function statfsFree(dir: string): Promise<number> {
  const stats: fs.StatsFs = await fs.promises.statfs(dir)

  return stats.bavail * stats.bsize
}

async function procHeldPaths(): Promise<string[]> {
  const pids: string[] = (await fs.promises.readdir('/proc')).filter(name => /^\d+$/.test(name))

  const held: string[][] = await Promise.all(
    pids.map(async (pid): Promise<string[]> => {
      const fds: string[] = await fs.promises.readdir(`/proc/${pid}/fd`).catch((): string[] => [])
      const links: string[] = [`/proc/${pid}/exe`, ...fds.map(fd => `/proc/${pid}/fd/${fd}`)]

      return Promise.all(links.map(link => fs.promises.readlink(link).catch(() => '')))
    })
  )

  return held.flat().filter(Boolean)
}

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM'
  }
}

/** Installed gateway units. A stopped one runs nothing, so /proc cannot show that its ExecStart names a copy. */
async function gatewayUnits(dirs: string[]): Promise<string[]> {
  const units: string[][] = await Promise.all(
    dirs.map(async (dir): Promise<string[]> => {
      const names: string[] = await fs.promises.readdir(dir).catch((): string[] => [])

      return Promise.all(
        names
          .filter(name => name.startsWith('hermes-gateway') && name.endsWith('.service'))
          .map(name => fs.promises.readFile(path.join(dir, name), 'utf8').catch(() => ''))
      )
    })
  )

  return units.flat()
}

/** A path as hermes_cli/gateway.py _systemd_command quotes it into a unit's argv. */
function systemdQuoted(value: string): string {
  return value
    .replace(/\\/g, '\\\\')
    .replace(/"/g, '\\"')
    .replace(/%/g, '%%')
    .replace(/\$/g, () => '$$')
}

async function markedComplete(build: string, key: string): Promise<boolean> {
  try {
    return JSON.parse(await fs.promises.readFile(path.join(build, MARKER), 'utf8'))?.key === key
  } catch {
    return false
  }
}

async function lastUsed(build: string): Promise<number> {
  return (await fs.promises.stat(path.join(build, MARKER)).catch(() => null))?.mtimeMs ?? 0
}

async function updateCompletedBuildMarker(
  buildDir: string,
  updates: { appImagePath?: string; staged?: boolean; stagedUpgrade?: StagedUpgradeMeta | null }
): Promise<boolean> {
  const markerPath = path.join(buildDir, MARKER)

  let parsed: Record<string, unknown>

  try {
    const raw = await fs.promises.readFile(markerPath, 'utf8')
    const data = JSON.parse(raw) as unknown

    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      return false
    }

    parsed = data as Record<string, unknown>
  } catch {
    return false
  }

  const next: Record<string, unknown> = { ...parsed }
  let changed = false

  if (updates.appImagePath !== undefined && parsed.appImagePath !== updates.appImagePath) {
    next.appImagePath = updates.appImagePath
    changed = true
  }

  if (updates.staged === true) {
    if (parsed.staged !== true) {
      next.staged = true
      changed = true
    }

    if (updates.stagedUpgrade !== undefined) {
      const prevMeta = JSON.stringify(parsed.stagedUpgrade ?? null)
      const nextMeta = JSON.stringify(updates.stagedUpgrade ?? null)

      if (prevMeta !== nextMeta) {
        if (updates.stagedUpgrade === null) {
          delete next.stagedUpgrade
        } else {
          next.stagedUpgrade = updates.stagedUpgrade
        }

        changed = true
      }
    }
  } else if (updates.staged === false) {
    for (const field of ['staged', 'prestaged', 'stagedUpgrade']) {
      if (field in parsed) {
        delete next[field]
        changed = true
      }
    }
  }

  if (!changed) {
    return true
  }

  const tmpPath = path.join(buildDir, `.${MARKER}.tmp-${process.pid}-${randomUUID()}`)

  try {
    await fs.promises.writeFile(tmpPath, `${JSON.stringify(next, null, 2)}\n`, 'utf8')
    await fs.promises.rename(tmpPath, markerPath)

    return true
  } catch {
    await fs.promises.rm(tmpPath, { force: true }).catch(() => undefined)

    return false
  }
}

function parseStagedUpgradeMeta(raw: unknown): StagedUpgradeMeta | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null
  }

  const record = raw as Record<string, unknown>

  if (!('previousBuildKey' in record) && !('previousPayloadDir' in record)) {
    return null
  }

  const previousBuildKey =
    typeof record.previousBuildKey === 'string' && record.previousBuildKey.trim()
      ? record.previousBuildKey.trim()
      : null
  const previousPayloadDir =
    typeof record.previousPayloadDir === 'string' && record.previousPayloadDir.trim()
      ? record.previousPayloadDir.trim()
      : null

  return { previousBuildKey, previousPayloadDir }
}

export async function readStagedBuildMeta(
  buildDir: string
): Promise<{ staged: boolean; prestaged: boolean; stagedUpgrade: StagedUpgradeMeta | null }> {
  try {
    const raw = await fs.promises.readFile(path.join(buildDir, MARKER), 'utf8')
    const data = JSON.parse(raw) as unknown

    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      return { staged: false, prestaged: false, stagedUpgrade: null }
    }

    const record = data as Record<string, unknown>

    return {
      staged: record.staged === true,
      prestaged: record.prestaged === true,
      stagedUpgrade: parseStagedUpgradeMeta(record.stagedUpgrade)
    }
  } catch {
    return { staged: false, prestaged: false, stagedUpgrade: null }
  }
}

/** The AppImage a staged copy was unpacked from, which leaves the updater's cache once a newer one replaces it. */
async function awaitsItsUpdate(buildDir: string): Promise<boolean> {
  try {
    const marker = JSON.parse(await fs.promises.readFile(path.join(buildDir, MARKER), 'utf8'))

    return fs.existsSync(marker.appImagePath)
  } catch {
    return false
  }
}

/**
 * Mark or unmark an existing build's `complete.json` as staged for an unfinished in-place upgrade.
 */
export async function setCompletedBuildStaged(
  buildDir: string,
  staged: boolean,
  stagedUpgrade?: StagedUpgradeMeta | null
): Promise<boolean> {
  return updateCompletedBuildMarker(buildDir, { staged, stagedUpgrade })
}

/**
 * Atomically update `appImagePath` inside an existing build directory's `complete.json` and mark
 * the build active (clearing any `staged` flag after an in-place upgrade finishes replacing the old copy).
 */
export async function updateCompletedAppImagePath(buildDir: string, appImagePath: string): Promise<boolean> {
  return updateCompletedBuildMarker(buildDir, { appImagePath, staged: false })
}

/** List every completed AppImage payload copy under `<XDG data>/hermes/bundles`. */
export async function listCompletedAppImageBuilds(root: string): Promise<CompletedAppImageBuild[]> {
  let entries: fs.Dirent[]

  try {
    entries = await fs.promises.readdir(root, { withFileTypes: true })
  } catch {
    return []
  }

  const builds: CompletedAppImageBuild[] = []

  for (const entry of entries) {
    if (!entry.isDirectory() || entry.name.startsWith(PARTIAL_PREFIX)) {
      continue
    }

    const dir = path.join(root, entry.name)
    const markerPath = path.join(dir, MARKER)

    let marker: Record<string, unknown> | null = null

    try {
      marker = JSON.parse(await fs.promises.readFile(markerPath, 'utf8')) as Record<string, unknown>
    } catch {
      continue
    }

    if (marker?.key !== entry.name) {
      continue
    }

    const payloadDir = path.join(dir, PAYLOAD_DIR)
    const stamp = readPayloadInstallStamp(payloadDir)
    const version = (typeof marker.version === 'string' && marker.version.trim()) || bundleStampVersion(stamp) || null
    const appImagePath =
      typeof marker.appImagePath === 'string' && marker.appImagePath.trim() ? marker.appImagePath.trim() : null
    const channel =
      (typeof marker.channel === 'string' && marker.channel.trim()) || (stamp ? packagedReleaseChannel(stamp) : null)

    builds.push({
      key: entry.name,
      dir,
      payloadDir,
      version,
      appImagePath,
      channel,
      staged: marker.staged === true,
      stamp,
      lastUsedMs: await lastUsed(dir)
    })
  }

  builds.sort((a, b) => b.lastUsedMs - a.lastUsedMs)

  return builds
}

const openFd = promisify(fs.open)
const heldCopies = new Map<string, number>()

type CleanupHost = Omit<PayloadCopyHost, 'progress' | 'freeBytes' | 'pid'>

async function abandonedPartials({ plan, isAlive = pidAlive }: CleanupHost): Promise<string[]> {
  return (await fs.promises.readdir(plan.root, { withFileTypes: true }))
    .filter(entry => entry.isDirectory() && entry.name.startsWith(PARTIAL_PREFIX))
    .filter(entry => !isAlive(Number.parseInt(entry.name.slice(PARTIAL_PREFIX.length), 10)))
    .map(entry => path.join(plan.root, entry.name))
}

/** Other builds' copies that may go unless something still uses them (see collectStalePayloadCopies). */
async function expendableBuilds(host: CleanupHost, keepPrevious: boolean): Promise<string[]> {
  const { root, key } = host.plan
  const builds: { dir: string; used: number; unused: boolean }[] = []

  for (const entry of await fs.promises.readdir(root, { withFileTypes: true })) {
    const dir: string = path.join(root, entry.name)

    if (!entry.isDirectory() || entry.name === key || entry.name.startsWith(PARTIAL_PREFIX)) {
      continue
    }

    // The launch guard records an upgrade on the copies it takes over, and they can be in use from then on.
    const { prestaged, stagedUpgrade } = await readStagedBuildMeta(dir)
    const unused: boolean = prestaged && !stagedUpgrade
    const waiting: boolean = unused && (keepPrevious || Boolean(host.background)) && (await awaitsItsUpdate(dir))

    if (waiting || (host.background && !unused)) {
      continue
    }

    builds.push({ dir, used: await lastUsed(dir), unused })
  }

  builds.sort((a, b) => b.used - a.used)

  const previous = keepPrevious ? builds.find(build => !build.unused) : undefined

  return builds.filter(build => build !== previous).map(build => build.dir)
}

/** Stop holding a copy this process does not run (see holdPayloadCopy). */
export function releasePayloadCopy(build: string): void {
  const fd: number | undefined = heldCopies.get(build)

  if (fd !== undefined) {
    heldCopies.delete(build)
    fs.close(fd, () => undefined)
  }
}

/**
 * Hold this build's marker open for the life of the process, then check it is still complete. An
 * open Desktop runs Electron from its mount, so until its gateway starts nothing under the copy shows
 * in /proc/<pid>/exe; the open marker is what tells another launch's cleanup the copy is in use.
 */
async function holdPayloadCopy(build: string, key: string): Promise<boolean> {
  const fd: number | null = await openFd(path.join(build, MARKER), 'r').catch(() => null)

  if (fd === null || !(await markedComplete(build, key))) {
    if (fd !== null) {
      fs.close(fd, () => undefined)
    }

    return false
  }

  const previous: number | undefined = heldCopies.get(build)
  heldCopies.set(build, fd)

  if (previous !== undefined) {
    fs.close(previous, () => undefined)
  }

  return true
}

const gib = (bytes: number): string => (bytes / 1024 ** 3).toFixed(1)

/**
 * Delete a copy under a partial name. Quitting partway through would otherwise leave a copy that still
 * says it is complete; a partial one is finished off by the next launch's cleanup.
 */
async function discardPayloadCopy(dir: string): Promise<void> {
  const doomed: string = path.join(path.dirname(dir), `${PARTIAL_PREFIX}${process.pid}-${randomUUID()}`)
  await fs.promises.rename(dir, doomed).catch(error => {
    // Another launch's cleanup got here first.
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
      throw error
    }
  })
  await fs.promises.rm(doomed, { recursive: true, force: true })
}

/**
 * Remove copies of other builds that no live process runs from or holds open (an open Desktop holds
 * its own; see holdPayloadCopy) and no installed gateway unit runs, and partial copies whose writer
 * died. `keepPrevious` keeps the most recently used other build so switching between two
 * installed AppImages does not copy the payload again on every switch. It also keeps an update that
 * was unpacked ahead of its restart, but not one a newer download replaced before it was ever used.
 */
export async function collectStalePayloadCopies(host: CleanupHost, keepPrevious: boolean): Promise<string[]> {
  const held: string[] = await (host.livePaths ?? procHeldPaths)()
  const units: string[] = await gatewayUnits(host.serviceUnitDirs ?? [])
  const doomed: string[] = await abandonedPartials(host)

  for (const dir of await expendableBuilds(host, keepPrevious)) {
    const real: string = await fs.promises.realpath(dir)

    if (held.some(used => used.startsWith(`${real}${path.sep}`))) {
      host.log(`[payload] keeping ${dir}: a running process uses it`)

      continue
    }

    const spellings: string[] = [dir, real].flatMap(at => [`${at}${path.sep}`, systemdQuoted(`${at}${path.sep}`)])

    if (units.some(unit => spellings.some(spelling => unit.includes(spelling)))) {
      host.log(`[payload] keeping ${dir}: a gateway service unit runs from it`)

      continue
    }

    if (host.preserveCliLinked) {
      let linked = true

      try {
        linked =
          hasBundleCliLinks(path.join(dir, PAYLOAD_DIR), host.binDir) ||
          (real !== dir && hasBundleCliLinks(path.join(real, PAYLOAD_DIR), host.binDir))
      } catch {
        linked = true
      }

      if (linked) {
        host.log(`[payload] keeping ${dir}: a CLI link points into it`)

        continue
      }
    }

    removeBundleCliLinks(path.join(dir, PAYLOAD_DIR), host.binDir)
    doomed.push(dir)
  }

  for (const dir of doomed) {
    await discardPayloadCopy(dir)
    host.log(`[payload] removed stale payload copy ${dir}`)
  }

  return doomed
}

/**
 * Remove ONE specific superseded payload build directory (never touching unrelated channel builds)
 * only after confirming no live process and no user/system systemd gateway unit uses it.
 */
export async function removeSupersededPayloadCopy(host: CleanupHost, supersededKey: string): Promise<boolean> {
  if (
    !supersededKey ||
    supersededKey === host.plan.key ||
    supersededKey.includes('/') ||
    supersededKey.includes('..')
  ) {
    return false
  }

  const dir: string = path.join(host.plan.root, supersededKey)

  let real: string

  try {
    real = await fs.promises.realpath(dir)
  } catch {
    return false
  }

  const held: string[] = await (host.livePaths ?? procHeldPaths)()

  if (held.some(used => used.startsWith(`${real}${path.sep}`))) {
    host.log(`[payload] keeping ${dir}: a running process uses it`)

    return false
  }

  const units: string[] = await gatewayUnits(host.serviceUnitDirs ?? [])
  const spellings: string[] = [dir, real].flatMap(at => [`${at}${path.sep}`, systemdQuoted(`${at}${path.sep}`)])

  if (units.some(unit => spellings.some(spelling => unit.includes(spelling)))) {
    host.log(`[payload] keeping ${dir}: a gateway service unit runs from it`)

    return false
  }

  removeBundleCliLinks(path.join(dir, PAYLOAD_DIR), host.binDir)
  await discardPayloadCopy(dir)
  host.log(`[payload] removed superseded payload copy ${dir}`)

  return true
}

/** Whether a live process or an installed gateway unit uses anything under `dir`. */
export async function payloadDirInUse(dir: string, serviceUnitDirs: string[]): Promise<boolean> {
  const real: string = await fs.promises.realpath(dir).catch(() => dir)
  const spellings: string[] = [dir, real].flatMap(at => [`${at}${path.sep}`, systemdQuoted(`${at}${path.sep}`)])

  return (
    (await procHeldPaths()).some(used => used.startsWith(`${real}${path.sep}`)) ||
    (await gatewayUnits(serviceUnitDirs)).some(unit => spellings.some(spelling => unit.includes(spelling)))
  )
}

/** Keep another app's cleanup off a copy this process borrows. */
export const holdBorrowedPayloadCopy = (build: string): Promise<boolean> => holdPayloadCopy(build, path.basename(build))

async function copyBuild(host: PayloadCopyHost, build: string, partial: string): Promise<void> {
  const { root, key, source } = host.plan
  const freeBytes = host.freeBytes ?? statfsFree
  await host.progress?.('backend.payload', 'Preparing this Hermes version (first launch only)…', 28)
  const expected: PayloadTally = await tallyTree(source)
  const needed: number = expected.bytes + expected.entries * BLOCK_SLACK_BYTES + RESERVE_BYTES
  let free: number = await freeBytes(root)

  if (free < needed) {
    await collectStalePayloadCopies({ ...host, preserveCliLinked: host.preserveCliLinked ?? true }, false)
    free = await freeBytes(root)
  }

  if (free < needed) {
    throw new Error(`the copy needs ${gib(needed)} GiB free in ${root}, which has ${gib(free)} GiB`)
  }

  host.log(`[payload] unpacking the AppImage payload (${gib(expected.bytes)} GiB) to ${build}`)
  const started: number = Date.now()
  const target: string = path.join(partial, PAYLOAD_DIR)
  await unpackPayload(host, target)
  const copied: PayloadTally = await tallyTree(target)

  if (JSON.stringify(copied) !== JSON.stringify(expected)) {
    throw new Error(`the copy differs from the payload: ${JSON.stringify({ expected, copied })}`)
  }

  const markerPayload = {
    key,
    ...expected,
    ...(host.plan.version ? { version: host.plan.version } : {}),
    ...(host.plan.appimage ? { appImagePath: host.plan.appimage } : {}),
    ...(host.plan.channel ? { channel: host.plan.channel } : {}),
    ...(host.staged ? { staged: true } : {}),
    ...(host.background ? { prestaged: true } : {})
  }

  await fs.promises.writeFile(path.join(partial, MARKER), `${JSON.stringify(markerPayload, null, 2)}\n`)

  try {
    await fs.promises.rename(partial, build)
  } catch (error) {
    if (!(await markedComplete(build, key))) {
      throw error
    }

    // Another launch committed the same build first; its copy is as good as ours.
    await fs.promises.rm(partial, { recursive: true, force: true })
  }

  host.log(
    `[payload] copied and verified ${expected.entries} entries in ${((Date.now() - started) / 1000).toFixed(1)}s`
  )
}

/**
 * The directory holding this build's verified agent-payload copy, or null when the launch must keep
 * running from the mount (logged). A copy is committed by renaming a finished, verified partial
 * directory, so a crashed or concurrent copy is never used.
 */
export async function preparePayloadCopy(host: PayloadCopyHost): Promise<string | null> {
  const { root, key } = host.plan
  const build: string = path.join(root, key)

  if (await holdPayloadCopy(build, key)) {
    const { staged, prestaged, stagedUpgrade } = await readStagedBuildMeta(build)

    if (staged) {
      // Preserve staged=true during ordinary reuse so an interrupted upgrade (e.g. primary
      // upgrade-stop-failed continuing boot) still retries on the next launch until explicitly
      // activated. An update unpacked ahead of time has no upgrade to retry: Canary has no launch
      // guard, and Stable gets here after Keep running here. Its AppImage has left the updater's cache.
      const activate: boolean = !host.staged && prestaged && !stagedUpgrade
      await updateCompletedBuildMarker(build, {
        appImagePath: host.plan.appimage,
        ...(activate ? { staged: false } : {})
      })
    } else if (!host.staged) {
      const now = new Date()
      await fs.promises.utimes(path.join(build, MARKER), now, now).catch(() => undefined)
    }

    return build
  }

  const partial: string = path.join(root, `${PARTIAL_PREFIX}${host.pid ?? process.pid}-${randomUUID()}`)

  try {
    if (fs.existsSync(build)) {
      throw new Error(`${build} exists without a completion marker; remove it to let Hermes copy the payload again`)
    }

    await fs.promises.mkdir(partial, { recursive: true })
    await copyBuild(host, build, partial)

    if (!(await holdPayloadCopy(build, key))) {
      throw new Error(`${build} was removed as soon as it was copied`)
    }

    return build
  } catch (error) {
    host.log(
      host.background
        ? `[payload] could not unpack the update ahead of its restart: ${String(error)}`
        : `[payload] running from the AppImage mount: ${String(error)}. CLI links and the gateway stop working when the app quits.`
    )
    await fs.promises.rm(partial, { recursive: true, force: true }).catch(() => undefined)

    return null
  }
}

/** The resources directory this launch runs the agent payload from. */
export async function runnablePayloadResources(host: RunnableResourcesHost): Promise<string> {
  // An APPIMAGE inherited from a terminal or IDE AppImage is not ours to unpack.
  if (host.platform !== 'linux' || !ownAppImage(host.execPath, host.env) || host.stamp?.payload !== 'bundled') {
    return host.resourcesPath
  }

  const plan: PayloadCopyPlan | null = payloadCopyPlan(host, await host.readMountinfo().catch(() => ''))

  if (!plan) {
    return host.resourcesPath
  }

  const build: string | null = await preparePayloadCopy({ ...host, plan })

  if (!build) {
    return host.resourcesPath
  }

  void collectStalePayloadCopies({ ...host, plan, preserveCliLinked: host.preserveCliLinked ?? true }, true).catch(
    error => host.log(`[payload] stale payload copy cleanup failed: ${String(error)}`)
  )

  return build
}

export type StablePayloadResources = (log: (line: string) => void, progress?: BootProgress) => Promise<string>

/**
 * Single-flight for the process: the first caller's progress reporter sees the one-time copy. A copy
 * that is gone by a later call (removed by hand, or by a cleanup that ran before this launch held it)
 * is prepared again instead of handed out.
 */
export function createStablePayloadResources(
  hostFor: (log: (line: string) => void, progress?: BootProgress) => RunnableResourcesHost
): StablePayloadResources {
  let runnable: Promise<string> | null = null

  return async (log, progress) => {
    const host: RunnableResourcesHost = hostFor(log, progress)
    const pending: Promise<string> = (runnable ??= runnablePayloadResources(host))
    const resources: string = await pending

    if (resources === host.resourcesPath || (await markedComplete(resources, path.basename(resources)))) {
      return resources
    }

    log(`[payload] ${resources} is gone; preparing this build's copy again`)

    if (runnable === pending) {
      runnable = null
    }

    return (runnable ??= runnablePayloadResources(host))
  }
}

export const stablePayloadResources: StablePayloadResources = createStablePayloadResources((log, progress) => ({
  platform: process.platform,
  execPath: process.execPath,
  env: process.env,
  home: os.homedir(),
  resourcesPath: process.resourcesPath,
  stamp: INSTALL_STAMP,
  readMountinfo: () => fs.promises.readFile('/proc/self/mountinfo', 'utf8'),
  binDir: path.join(os.homedir(), '.local', 'bin'),
  serviceUnitDirs: gatewayUnitDirs(process.env, os.homedir()),
  log,
  progress
}))
