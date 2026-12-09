/**
 * Startup orchestration and OS adapters for Stable bundled Desktop
 * upgrade-in-place and source-to-bundle migration (HACORE-860).
 *
 * Keeps main.ts concise by encapsulating:
 * - Pre-lock secondary-instance detection & handoff (macOS DMG & Linux AppImage
 *   launched while an older or newer Stable copy already holds SingletonLock)
 * - In-whenReady guard chain: macOS relocation/upgrade -> Linux AppImage
 *   upgrade/downgrade -> cross-platform source-to-bundle migration
 * - OS process/service helpers (macOS osascript graceful quit, Linux SIGTERM +
 *   gateway stop + systemd unit refresh, bundled Python source_migration runner)
 */
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import type { App, Dialog } from 'electron'

import { collectStalePayloadCopies, payloadCopyKey, payloadCopyPlan } from './appimage-payload'
import { provisionCliLinks, shouldProvisionBundledCliLinks } from './cli-provision'
import type { InstallStamp } from './install-stamp'
import {
  detectInstalledLinuxStableBundle,
  type ExistingLinuxBundleInfo,
  guardLinuxAppImageLaunch,
  type LinuxAppImageGuardResult,
  type LinuxInstalledStopResult,
  readChromiumSingletonLockPid,
  readLinuxProcessAppImage
} from './linux-appimage-guard'
import {
  classifyMacBundleLocation,
  detectMacInstalledBundleDelta,
  guardMacApplicationsLaunch,
  type MacApplicationsGuardResult,
  type MacInstalledStopResult,
  readBundleShortVersion
} from './mac-applications-guard'
import { resolveMacAppBundle } from './mac-bundle-location'
import {
  bundledPayload,
  type PayloadInfo,
  payloadPycacheEnv,
  payloadPythonPath,
  runnableBundledPayload
} from './payload-backend'
import { ownAppImage } from './relaunch-target'
import { removeStaleSingletonLock } from './singleton-lock'
import {
  guardSourceToBundleMigration,
  type SourceInspectionReport,
  type SourceMigrationExecutionResult,
  type SourceMigrationGuardResult
} from './source-migration-guard'
import { bundleStampVersion, isStableBundledDesktop } from './stable-bundle-guard'
import { relaunchUpdatedAppImage } from './updater/appimage-client'

const execFileAsync = promisify(execFile)

const PROCESS_STOP_POLL_MS = 150
const PROCESS_STOP_TIMEOUT_MS = 10_000
const SOURCE_MIGRATION_INSPECT_TIMEOUT_MS = 15_000
const SOURCE_MIGRATION_RUN_TIMEOUT_MS = 45_000

function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) {
    return false
  }

  try {
    process.kill(pid, 0)

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM'
  }
}

async function waitForPidExit(pid: number, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) {
      return true
    }

    await sleep(PROCESS_STOP_POLL_MS)
  }

  return !isPidAlive(pid)
}

function extractLastJsonObject(stdout: string): unknown {
  const trimmed = stdout.trim()

  if (!trimmed) {
    return null
  }

  try {
    return JSON.parse(trimmed)
  } catch {
    // Fallback if a dependency wrote non-JSON lines before the JSON payload.
  }

  const start = trimmed.lastIndexOf('\n{')

  if (start >= 0) {
    return JSON.parse(trimmed.slice(start + 1))
  }

  return null
}

/**
 * Execute `python -m hermes_cli.source_migration <args>` inside the bundled payload's
 * own Python runtime (read-only cache safe on macOS code-signed bundles).
 */
export async function runBundledSourceMigrationCli(
  payload: PayloadInfo,
  args: string[],
  opts: {
    hermesHome: string
    timeoutMs: number
    env?: NodeJS.ProcessEnv
    platform?: NodeJS.Platform
    log: (message: string) => void
  }
): Promise<unknown> {
  const env = opts.env ?? process.env
  const platform = opts.platform ?? process.platform
  const childEnv: NodeJS.ProcessEnv = {
    ...env,
    HERMES_HOME: opts.hermesHome,
    HERMES_RUNTIME_DIR: payload.toolsDir,
    PYTHONPATH: payloadPythonPath(payload),
    ...payloadPycacheEnv(env, platform)
  }

  try {
    const { stdout } = await execFileAsync(payload.storePython, ['-m', 'hermes_cli.source_migration', ...args], {
      env: childEnv,
      timeout: opts.timeoutMs,
      maxBuffer: 4 * 1024 * 1024,
      windowsHide: true
    })

    return extractLastJsonObject(stdout)
  } catch (error) {
    const err = error as { stdout?: string; stderr?: string; message?: string }

    if (typeof err.stdout === 'string' && err.stdout.trim()) {
      try {
        const parsed = extractLastJsonObject(err.stdout)

        if (parsed && typeof parsed === 'object') {
          return parsed
        }
      } catch {
        // Fall through to log + throw.
      }
    }

    opts.log(`[migration] source_migration ${args[0] ?? ''} failed: ${err.stderr?.trim() || err.message || String(error)}`)
    throw error
  }
}

/**
 * Gracefully stop a running older macOS bundle at `/Applications/<bundle>` using Apple Events
 * (`osascript` quit), waiting for its processes to exit so Electron's mover can replace it cleanly.
 */
async function stopInstalledMacApp(
  destinationBundlePath: string,
  appName: string,
  log: (message: string) => void
): Promise<MacInstalledStopResult> {
  const bundleExePrefix = path.posix.join(path.posix.resolve(destinationBundlePath), 'Contents', 'MacOS', '')

  const findRunningPids = async (): Promise<number[]> => {
    try {
      const { stdout } = await execFileAsync('/bin/ps', ['-axo', 'pid=,command='], { timeout: 5_000 })
      const pids: number[] = []

      for (const line of stdout.split('\n')) {
        const match = /^\s*(\d+)\s+(.*)$/.exec(line)

        if (!match) {
          continue
        }

        const pid = Number(match[1])
        const cmd = match[2] ?? ''

        if (pid !== process.pid && cmd.includes(bundleExePrefix)) {
          pids.push(pid)
        }
      }

      return pids
    } catch {
      return []
    }
  }

  const initialPids = await findRunningPids()

  if (initialPids.length === 0) {
    return { stopped: true }
  }

  log(`[install] requesting graceful quit of running ${destinationBundlePath} (pids: ${initialPids.join(', ')})`)

  try {
    await execFileAsync(
      '/usr/bin/osascript',
      ['-e', `tell application ${JSON.stringify(destinationBundlePath)} to quit`],
      { timeout: 5_000 }
    )
  } catch {
    // Fallback to SIGTERM on main bundle processes if AppleScript quit was unavailable.
    for (const pid of initialPids) {
      try {
        process.kill(pid, 'SIGTERM')
      } catch {
        // Already exited.
      }
    }
  }

  const deadline = Date.now() + PROCESS_STOP_TIMEOUT_MS

  while (Date.now() < deadline) {
    const remaining = await findRunningPids()

    if (remaining.length === 0) {
      log(`[install] stopped running ${appName} in /Applications`)

      return { stopped: true }
    }

    await sleep(PROCESS_STOP_POLL_MS)
  }

  return { stopped: false, error: 'timed out waiting for existing app to quit' }
}

/**
 * Gracefully stop a running older Linux AppImage holding SingletonLock so the upgraded
 * AppImage can take over cleanly.
 */
async function stopInstalledLinuxApp(
  userDataDir: string,
  _existing: ExistingLinuxBundleInfo,
  log: (message: string) => void
): Promise<LinuxInstalledStopResult> {
  const lockPid = readChromiumSingletonLockPid(userDataDir)

  if (!lockPid || lockPid === process.pid || !isPidAlive(lockPid)) {
    return { stopped: true }
  }

  log(`[install] sending SIGTERM to running older AppImage (pid ${lockPid})`)

  try {
    process.kill(lockPid, 'SIGTERM')
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ESRCH') {
      return { stopped: true }
    }

    return { stopped: false, error: error instanceof Error ? error.message : String(error) }
  }

  const exited = await waitForPidExit(lockPid, PROCESS_STOP_TIMEOUT_MS)

  if (!exited) {
    return { stopped: false, error: `pid ${lockPid} did not exit in time` }
  }

  return { stopped: true }
}

/**
 * Refresh a user systemd gateway service if one is installed and points at an older
 * unpacked AppImage bundle directory (`<XDG data>/hermes/bundles/<old-key>/...`).
 */
export async function refreshLinuxBundledGatewayService(
  newPayloadRoot: string,
  opts: { homeDir?: string; env?: NodeJS.ProcessEnv; log: (message: string) => void }
): Promise<void> {
  const env = opts.env ?? process.env
  const homeDir = opts.homeDir ?? os.homedir()
  const configHome = env.XDG_CONFIG_HOME || path.join(homeDir, '.config')
  const unitDir = path.join(configHome, 'systemd', 'user')

  let entries: fs.Dirent[]

  try {
    entries = await fs.promises.readdir(unitDir, { withFileTypes: true })
  } catch {
    return
  }

  const oldRootRe = /([^\s"'=]+[/\\]hermes[/\\]bundles[/\\][^/\s"'\\]+[/\\]agent-payload)/g
  let updatedAny = false

  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.startsWith('hermes-gateway') || !entry.name.endsWith('.service')) {
      continue
    }

    const unitPath = path.join(unitDir, entry.name)

    try {
      const text = await fs.promises.readFile(unitPath, 'utf8')
      const rewritten = text.replace(oldRootRe, newPayloadRoot)

      if (rewritten !== text) {
        await fs.promises.writeFile(unitPath, rewritten, 'utf8')
        updatedAny = true
        opts.log(`[install] updated systemd unit ${entry.name} to ${newPayloadRoot}`)
      }
    } catch (error) {
      opts.log(`[install] could not refresh systemd unit ${entry.name}: ${String(error)}`)
    }
  }

  if (updatedAny) {
    try {
      await execFileAsync('systemctl', ['--user', 'daemon-reload'], { timeout: 5_000 })
    } catch {
      // systemctl may be unavailable in headless containers.
    }
  }
}

export interface SecondaryBundleHandoffCheck {
  isPackaged: boolean
  installStamp: Readonly<InstallStamp> | null
  platform: NodeJS.Platform
  execPath: string
  userDataDir: string
  appVersion: string
  homeDir?: string
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
  access?: (file: string, mode: number) => void
  exists?: (file: string) => boolean
  readBundleVersion?: (bundlePath: string) => string | null
  readLockPid?: (userDataDir: string) => number | null
  readProcessAppImage?: (pid: number) => string | null
}

export function maybeProvisionBundledCliLinks(
  payload: Pick<PayloadInfo, 'root' | 'commands'>,
  suppressed: boolean,
  log: (message: string) => void
): void {
  if (!suppressed && shouldProvisionBundledCliLinks(payload.root, log)) {
    provisionCliLinks(payload.commands, path.join(os.homedir(), '.local', 'bin'), log)
  }
}

function shouldHandoffMacSecondary(check: SecondaryBundleHandoffCheck): boolean {
  const bundlePath = resolveMacAppBundle(check.execPath, 'darwin')

  if (!bundlePath) {
    return false
  }

  const location = classifyMacBundleLocation(bundlePath, {
    homeDir: check.homeDir ?? os.homedir(),
    access: check.access
  })

  if (!location) {
    return false
  }

  const readVersion = check.readBundleVersion ?? (target => readBundleShortVersion(target))
  const runningVersion = readVersion(bundlePath) ?? bundleStampVersion(check.installStamp, check.appVersion)

  if (!runningVersion) {
    return false
  }

  const delta = detectMacInstalledBundleDelta(bundlePath, runningVersion, {
    exists: check.exists,
    readBundleVersion: readVersion
  })

  return delta.exists && (delta.comparison === 1 || delta.comparison === -1)
}

function shouldHandoffLinuxSecondary(check: SecondaryBundleHandoffCheck, env: NodeJS.ProcessEnv): boolean {
  const runningAppImage = ownAppImage(check.execPath, env)

  if (!runningAppImage) {
    return false
  }

  const lockPid = (check.readLockPid ?? readChromiumSingletonLockPid)(check.userDataDir)

  if (!lockPid || lockPid === process.pid) {
    return false
  }

  const ownerAppImage = (check.readProcessAppImage ?? readLinuxProcessAppImage)(lockPid)

  return Boolean(ownerAppImage && path.resolve(ownerAppImage) !== path.resolve(runningAppImage))
}

/**
 * Synchronous pre-exit check called ONLY when `acquireSingleInstanceLock()` returned false.
 *
 * Returns true ONLY when a Stable bundled macOS app (outside /Applications) or Linux AppImage
 * was launched with a DIFFERENT version from the installed/running copy (so we can handle a
 * direct-download upgrade or show a downgrade warning instead of silently exiting!).
 */
export function shouldAttemptSecondaryBundleHandoff(check: SecondaryBundleHandoffCheck): boolean {
  const env = check.env ?? process.env
  const argv = check.argv ?? process.argv

  if (!isStableBundledDesktop({ isPackaged: check.isPackaged, stamp: check.installStamp, env, argv })) {
    return false
  }

  if (check.platform === 'darwin') {
    return shouldHandoffMacSecondary(check)
  }

  if (check.platform === 'linux') {
    return shouldHandoffLinuxSecondary(check, env)
  }

  return false
}

function resolveLinuxPayloadCopyPlan(
  resourcesPath: string,
  installStamp: Readonly<InstallStamp> | null,
  homeDir: string,
  log: (message: string) => void
) {
  try {
    const mountinfo = fs.readFileSync('/proc/self/mountinfo', 'utf8')

    return payloadCopyPlan(
      {
        env: process.env,
        home: homeDir,
        resourcesPath,
        stamp: installStamp,
        log
      },
      mountinfo
    )
  } catch {
    return null
  }
}

/**
 * Acquire Electron's single-instance lock (clearing stale Linux/X11 locks from #78101)
 * and, when another instance holds the lock, decide whether this Stable bundle should
 * stay alive briefly for a secondary upgrade/downgrade handoff instead of exiting silently.
 */
export function acquirePrimaryOrSecondaryLock(opts: {
  app: Pick<App, 'requestSingleInstanceLock' | 'getPath' | 'getVersion' | 'isPackaged' | 'exit'>
  installStamp: Readonly<InstallStamp> | null
  platform?: NodeJS.Platform
  execPath?: string
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
}): { isPrimaryInstance: boolean; secondaryBundleHandoff: boolean } {
  const acquire = (): boolean => {
    if (opts.app.requestSingleInstanceLock()) {
      return true
    }

    const stalePid = removeStaleSingletonLock(opts.app.getPath('userData'))

    if (stalePid !== null) {
      console.error(`[hermes] removed stale SingletonLock (owner ${stalePid} dead); retrying launch`)

      return opts.app.requestSingleInstanceLock()
    }

    return false
  }

  const isPrimaryInstance = acquire()

  if (isPrimaryInstance) {
    return { isPrimaryInstance: true, secondaryBundleHandoff: false }
  }

  const env = opts.env ?? process.env
  const argv = opts.argv ?? process.argv
  const isPackaged = Boolean(opts.app.isPackaged) || Boolean(env.HERMES_DESKTOP_IS_PACKAGED)

  // Fast-path non-Stable / dev / test stubs without touching optional Electron app getters.
  if (!isStableBundledDesktop({ isPackaged, stamp: opts.installStamp, env, argv })) {
    console.error('[hermes] another Hermes Desktop instance holds the single-instance lock; exiting')
    opts.app.exit(0)

    return { isPrimaryInstance: false, secondaryBundleHandoff: false }
  }

  const secondaryBundleHandoff = shouldAttemptSecondaryBundleHandoff({
    isPackaged,
    installStamp: opts.installStamp,
    platform: opts.platform ?? process.platform,
    execPath: opts.execPath ?? process.execPath,
    userDataDir: opts.app.getPath('userData'),
    appVersion: typeof opts.app.getVersion === 'function' ? opts.app.getVersion() : '',
    env,
    argv
  })

  if (!secondaryBundleHandoff) {
    console.error('[hermes] another Hermes Desktop instance holds the single-instance lock; exiting')
    opts.app.exit(0)
  }

  return { isPrimaryInstance: false, secondaryBundleHandoff }
}

export interface SecondaryBundleHandoffDeps {
  app: Pick<App, 'getPath' | 'getVersion' | 'isInApplicationsFolder' | 'moveToApplicationsFolder' | 'exit'>
  dialog: Pick<Dialog, 'showMessageBox'>
  appName: string
  isPackaged: boolean
  installStamp: Readonly<InstallStamp> | null
  resourcesPath: string
  log: (message: string) => void
}

/**
 * Runs inside `app.whenReady()` when a secondary Stable bundled macOS or Linux AppImage
 * launched while another copy held SingletonLock. Always exits when done (or relaunches).
 */
export async function runSecondaryBundleHandoff(deps: SecondaryBundleHandoffDeps): Promise<void> {
  try {
    if (process.platform === 'darwin') {
      const result = await guardMacApplicationsLaunch({
        app: deps.app,
        dialog: deps.dialog,
        appName: deps.appName,
        isPackaged: deps.isPackaged,
        installStamp: deps.installStamp,
        stopInstalledApp: dest => stopInstalledMacApp(dest, deps.appName, deps.log),
        afterReplace: dest => {
          const payload = bundledPayload(path.join(dest, 'Contents', 'Resources'), deps.installStamp)

          if (payload) {
            provisionCliLinks(payload.commands, path.join(os.homedir(), '.local', 'bin'), deps.log)
          }
        },
        log: deps.log
      })

      if (result.action === 'relaunching') {
        return
      }

      deps.app.exit(0)

      return
    }

    if (process.platform === 'linux') {
      const userDataDir = deps.app.getPath('userData')
      const homeDir = os.homedir()
      const plan = resolveLinuxPayloadCopyPlan(deps.resourcesPath, deps.installStamp, homeDir, deps.log)
      const runningBuildKey = plan?.key ?? (deps.installStamp ? payloadCopyKey(deps.installStamp) : null)

      const result = await guardLinuxAppImageLaunch({
        dialog: deps.dialog,
        appName: deps.appName,
        isPackaged: deps.isPackaged,
        installStamp: deps.installStamp,
        execPath: process.execPath,
        homeDir,
        runningBuildKey,
        isSecondaryHandoff: true,
        stopInstalledApp: existing => stopInstalledLinuxApp(userDataDir, existing, deps.log),
        prepareNewPayload: async () => {
          const payload = await runnableBundledPayload(deps.log)

          return payload ? { payloadRoot: payload.root, buildDir: path.dirname(payload.root) } : null
        },
        refreshCliLinks: payloadRoot => {
          const payload = bundledPayload(path.dirname(payloadRoot), deps.installStamp)

          if (payload) {
            provisionCliLinks(payload.commands, path.join(homeDir, '.local', 'bin'), deps.log)
          }
        },
        refreshGatewayService: payloadRoot => refreshLinuxBundledGatewayService(payloadRoot, { homeDir, log: deps.log }),
        pruneStalePayloads: async () => {
          if (plan) {
            await collectStalePayloadCopies(
              { plan, binDir: path.join(homeDir, '.local', 'bin'), log: deps.log },
              false
            )
          }
        },
        relaunchTarget: target => relaunchUpdatedAppImage(target, process.env),
        log: deps.log
      })

      if (result.action === 'relaunching') {
        deps.app.exit(0)

        return
      }

      deps.app.exit(0)
    }
  } catch (error) {
    deps.log(`[install] secondary bundle handoff failed: ${String(error)}`)
    deps.app.exit(0)
  }
}

export interface BundleLaunchGuardsResult {
  macGuardResult: MacApplicationsGuardResult
  linuxGuardResult: LinuxAppImageGuardResult | null
  sourceMigrationResult: SourceMigrationGuardResult | null
  /** True when the app is relaunching or exiting and startup should abort immediately. */
  shouldStopStartup: boolean
  /** True when a downgrade warning / declined upgrade asks startup NOT to overwrite ~/.local/bin links. */
  suppressCliProvision: boolean
}

export interface BundleLaunchGuardsDeps {
  app: Pick<App, 'getPath' | 'getVersion' | 'isInApplicationsFolder' | 'moveToApplicationsFolder' | 'exit'>
  dialog: Pick<Dialog, 'showMessageBox'>
  appName: string
  isPackaged: boolean
  installStamp: Readonly<InstallStamp> | null
  hermesHome: string
  resourcesPath: string
  onMacGuardResult?: (result: MacApplicationsGuardResult) => void
  log: (message: string) => void
}

/**
 * Full primary-instance startup guard sequence (ordered strictly AFTER macOS relocation
 * and BEFORE ensureLocalGateway / window creation):
 *   1. macOS /Applications relocation & Stable upgrade-in-place
 *   2. Linux Stable AppImage upgrade-in-place / downgrade refusal
 *   3. Cross-platform Stable source-install -> bundled migration
 */
export async function runBundleLaunchGuards(deps: BundleLaunchGuardsDeps): Promise<BundleLaunchGuardsResult> {
  const homeDir = os.homedir()
  const userDataDir = deps.app.getPath('userData')

  // 1. macOS relocation + Stable in-place upgrade
  const macGuardResult = await guardMacApplicationsLaunch({
    app: deps.app,
    dialog: deps.dialog,
    appName: deps.appName,
    isPackaged: deps.isPackaged,
    installStamp: deps.installStamp,
    stopInstalledApp: dest => stopInstalledMacApp(dest, deps.appName, deps.log),
    afterReplace: dest => {
      const payload = bundledPayload(path.join(dest, 'Contents', 'Resources'), deps.installStamp)

      if (payload) {
        provisionCliLinks(payload.commands, path.join(homeDir, '.local', 'bin'), deps.log)
      }
    },
    log: deps.log
  })

  deps.onMacGuardResult?.(macGuardResult)

  if (macGuardResult.action === 'relaunching') {
    return {
      macGuardResult,
      linuxGuardResult: null,
      sourceMigrationResult: null,
      shouldStopStartup: true,
      suppressCliProvision: false
    }
  }

  // 2. Linux AppImage direct-download upgrade-in-place / downgrade refusal
  let linuxGuardResult: LinuxAppImageGuardResult | null = null
  let suppressCliProvision = false

  if (process.platform === 'linux') {
    const plan = resolveLinuxPayloadCopyPlan(deps.resourcesPath, deps.installStamp, homeDir, deps.log)
    const runningBuildKey = plan?.key ?? (deps.installStamp ? payloadCopyKey(deps.installStamp) : null)

    linuxGuardResult = await guardLinuxAppImageLaunch({
      dialog: deps.dialog,
      appName: deps.appName,
      isPackaged: deps.isPackaged,
      installStamp: deps.installStamp,
      execPath: process.execPath,
      homeDir,
      runningBuildKey,
      detectInstalledBundle: () =>
        detectInstalledLinuxStableBundle({
          homeDir,
          env: process.env,
          runningBuildKey,
          runningAppImage: ownAppImage(process.execPath, process.env)
        }),
      stopInstalledApp: existing => stopInstalledLinuxApp(userDataDir, existing, deps.log),
      prepareNewPayload: async () => {
        const payload = await runnableBundledPayload(deps.log)

        return payload ? { payloadRoot: payload.root, buildDir: path.dirname(payload.root) } : null
      },
      refreshCliLinks: payloadRoot => {
        const payload = bundledPayload(path.dirname(payloadRoot), deps.installStamp)

        if (payload) {
          provisionCliLinks(payload.commands, path.join(homeDir, '.local', 'bin'), deps.log)
        }
      },
      refreshGatewayService: payloadRoot => refreshLinuxBundledGatewayService(payloadRoot, { homeDir, log: deps.log }),
      pruneStalePayloads: async () => {
        if (plan) {
          await collectStalePayloadCopies(
            { plan, binDir: path.join(homeDir, '.local', 'bin'), log: deps.log },
            false
          )
        }
      },
      relaunchTarget: target => relaunchUpdatedAppImage(target, process.env),
      log: deps.log
    })

    if (linuxGuardResult.action === 'relaunching' || linuxGuardResult.action === 'exit') {
      deps.app.exit(0)

      return {
        macGuardResult,
        linuxGuardResult,
        sourceMigrationResult: null,
        shouldStopStartup: true,
        suppressCliProvision: true
      }
    }

    if (linuxGuardResult.suppressCliProvision) {
      suppressCliProvision = true
    }
  }

  // 3. Cross-platform Stable bundled source-install -> bundled migration
  let sourceMigrationResult: SourceMigrationGuardResult | null = null
  const inspectPayload = bundledPayload(deps.resourcesPath, deps.installStamp)
  const runningAppPath =
    process.platform === 'darwin'
      ? resolveMacAppBundle(process.execPath, 'darwin')
      : process.platform === 'linux'
        ? ownAppImage(process.execPath, process.env) ?? process.execPath
        : process.execPath

  if (inspectPayload) {
    sourceMigrationResult = await guardSourceToBundleMigration({
      dialog: deps.dialog,
      appName: deps.appName,
      isPackaged: deps.isPackaged,
      installStamp: deps.installStamp,
      userDataDir,
      hermesHome: deps.hermesHome,
      payloadRoot: inspectPayload.root,
      runningAppPath,
      bundleVersion: bundleStampVersion(deps.installStamp, deps.app.getVersion()),
      bundleCommit: deps.installStamp?.commit ?? null,
      bundleCommitDate: deps.installStamp?.commitDate ?? null,
      canProvisionCliLinks: () =>
        process.platform === 'win32' ? true : shouldProvisionBundledCliLinks(inspectPayload.root, deps.log),
      inspectSource: async ({ hermesHome, runningAppPath: appPath, bundleVersion, bundleCommit, bundleCommitDate }) => {
        const args = ['inspect', '--json']

        if (appPath) {
          args.push('--running-app-path', appPath)
        }

        if (bundleVersion) {
          args.push('--bundle-version', bundleVersion)
        }

        if (bundleCommit) {
          args.push('--bundle-commit', bundleCommit)
        }

        if (bundleCommitDate !== null) {
          args.push('--bundle-commit-date', String(bundleCommitDate))
        }

        const parsed = await runBundledSourceMigrationCli(inspectPayload, args, {
          hermesHome,
          timeoutMs: SOURCE_MIGRATION_INSPECT_TIMEOUT_MS,
          log: deps.log
        })

        return parsed && typeof parsed === 'object' ? (parsed as SourceInspectionReport) : null
      },
      migrateSource: async ({
        sourceRoot,
        hermesHome,
        runningAppPath: appPath,
        bundleVersion,
        bundleCommit,
        bundleCommitDate,
        keepCheckout,
        forceStop
      }) => {
        const args = ['migrate', '--yes', '--json']

        if (sourceRoot) {
          args.push('--source-root', sourceRoot)
        }

        if (appPath) {
          args.push('--running-app-path', appPath)
        }

        if (bundleVersion) {
          args.push('--bundle-version', bundleVersion)
        }

        if (bundleCommit) {
          args.push('--bundle-commit', bundleCommit)
        }

        if (bundleCommitDate !== null) {
          args.push('--bundle-commit-date', String(bundleCommitDate))
        }

        if (keepCheckout) {
          args.push('--keep-checkout')
        }

        if (forceStop) {
          args.push('--force-stop')
        }

        const parsed = await runBundledSourceMigrationCli(inspectPayload, args, {
          hermesHome,
          timeoutMs: SOURCE_MIGRATION_RUN_TIMEOUT_MS,
          log: deps.log
        })

        if (!parsed || typeof parsed !== 'object') {
          throw new Error('source_migration returned an empty response')
        }

        return parsed as SourceMigrationExecutionResult
      },
      afterMigrate: async () => {
        if (process.platform === 'win32' || suppressCliProvision) {
          return
        }

        const runnable = await runnableBundledPayload(deps.log)

        if (runnable && shouldProvisionBundledCliLinks(runnable.root, deps.log)) {
          provisionCliLinks(runnable.commands, path.join(homeDir, '.local', 'bin'), deps.log)
        }
      },
      log: deps.log
    })
  }

  return {
    macGuardResult,
    linuxGuardResult,
    sourceMigrationResult,
    shouldStopStartup: false,
    suppressCliProvision
  }
}
