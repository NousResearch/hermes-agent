/**
 * Startup orchestration and OS adapters for Stable bundled Desktop
 * upgrade-in-place and source-to-bundle migration (HACORE-860).
 *
 * Keeps main.ts concise by encapsulating:
 * - Pre-lock secondary-instance detection & handoff (macOS DMG & Linux AppImage
 *   launched while an older or newer Stable copy already holds SingletonLock)
 * - In-whenReady guard chain: macOS relocation/upgrade -> Linux AppImage
 *   upgrade/downgrade -> cross-platform source-to-bundle migration
 * - OS process/service helpers (macOS osascript graceful quit, Linux SIGINT +
 *   gateway stop + systemd unit refresh, bundled Python bundle_migration runner)
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { type App, type Dialog, ipcMain, type Shell } from 'electron'

import {
  type BootProgress,
  gatewayUnitDirs,
  payloadCopyKey,
  type PayloadCopyPlan,
  payloadCopyPlan,
  preparePayloadCopy,
  removeSupersededPayloadCopy
} from './appimage-payload'
import {
  refreshLinuxBundledGatewayService,
  repairLinuxBundledGatewayService,
  runBundledSourceMigrationCli,
  stopInstalledLinuxApp,
  stopInstalledMacApp
} from './bundle-process-handoff'
import { provisionCliLinks, shouldProvisionBundledCliLinks, wouldReplaceBundledCliLink } from './cli-provision'
import { extractDeepLink } from './deep-link-protocol'
import type { InstallStamp } from './install-stamp'
import {
  defaultReplaceAppImageFile,
  detectInstalledLinuxStableBundle,
  guardLinuxAppImageLaunch,
  isVersionedAppImageFilename,
  type LinuxAppImageGuardDeps,
  type LinuxAppImageGuardResult,
  readChromiumSingletonLockPid,
  readLinuxProcessInstallStamp,
  swapPreviousAppImage
} from './linux-appimage-guard'
import {
  classifyMacBundleLocation,
  detectMacInstalledBundleDelta,
  guardMacApplicationsLaunch,
  type MacApplicationsGuardDeps,
  type MacApplicationsGuardResult,
  readBundleShortVersion
} from './mac-applications-guard'
import { resolveMacAppBundle } from './mac-bundle-location'
import { readMacLiveLockOwnerBundle } from './mac-lock-owner'
import { bundledPayload, type PayloadInfo, runnableBundledPayload } from './payload-backend'
import { hasClosePreviewFlag } from './preview-guest-escape'
import { type AppImageSwap, fileId, replaceAppImage, type RunningAppImage, startAppImage } from './previous-appimage'
import {
  APPIMAGE_IN_APP_UPDATE_ENV,
  APPIMAGE_ROLLBACK_BACKUP_ENV,
  markPendingAppImageRollbackRequested,
  ownAppImage,
  pausePendingAppImageRollbackTimeout,
  releasePendingAppImageRollback,
  retireAppImageBackup
} from './relaunch-target'
import { removeStaleSingletonLock } from './singleton-lock'
import {
  guardSourceToBundleMigration,
  type SourceInspectionReport,
  type SourceMigrationExecutionResult,
  type SourceMigrationGuardResult
} from './source-migration-guard'
import { bundleStampVersion, isStableBundledDesktop, isStableBundledStamp } from './stable-bundle-guard'
import {
  checkBundledPayloadStateCompat,
  checkPayloadStateCompat,
  formatStateCompatBlockDetail,
  formatStateCompatBlockSummary,
  STATE_COMPAT_BLOCKED_EXIT,
  type StateCompatCheckResult,
  unverifiedStateCompat
} from './state-compat-guard'
import { relaunchUpdatedAppImage } from './updater/appimage-client'
import { PENDING_RELAUNCH_FILENAME } from './updater/relaunch'
import {
  type PackageActivation,
  repairSourceDesktopShortcuts,
  RESOLVE_PACKAGE_ACTIVATION_PS
} from './windows-source-shortcuts'

const SOURCE_MIGRATION_INSPECT_TIMEOUT_MS = 15_000
const SOURCE_MIGRATION_RUN_TIMEOUT_MS = 45_000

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
  readProcessInstallStamp?: (pid: number) => Readonly<InstallStamp> | null
}

export interface ProvisionBundledCliLinksOptions {
  hermesHome?: string
  binDir?: string
  checkStateCompat?: () => Promise<StateCompatCheckResult>
}

export async function maybeProvisionBundledCliLinks(
  payload: PayloadInfo,
  suppressed: boolean,
  log: (message: string) => void,
  opts?: ProvisionBundledCliLinksOptions
): Promise<StateCompatCheckResult | null> {
  if (suppressed || !shouldProvisionBundledCliLinks(payload.root, log)) {
    return null
  }

  const binDir = opts?.binDir ?? path.join(os.homedir(), '.local', 'bin')

  if (wouldReplaceBundledCliLink(payload.commands, binDir)) {
    let compat: StateCompatCheckResult

    try {
      if (opts?.checkStateCompat) {
        compat = await opts.checkStateCompat()
      } else if (opts?.hermesHome) {
        compat = await checkPayloadStateCompat(payload, { hermesHome: opts.hermesHome })
      } else {
        compat = unverifiedStateCompat('HERMES_HOME is unavailable before replacing bundled CLI links')
      }
    } catch (error) {
      compat = unverifiedStateCompat(
        `saved-state compatibility check failed: ${error instanceof Error ? error.message : String(error)}`
      )
    }

    if (!compat.ok) {
      log(`[payload] skipping CLI link switch (${compat.stopClass}): ${compat.reason}`)

      return compat
    }
  }

  provisionCliLinks(payload.commands, binDir, log)

  return null
}

/** `maybeProvisionBundledCliLinks` plus throwing a clear D7b refusal when a live link switch is blocked. */
export async function ensureBundledCliLinks(
  payload: PayloadInfo,
  suppressed: boolean,
  log: (message: string) => void,
  hermesHome: string
): Promise<void> {
  const blocked = await maybeProvisionBundledCliLinks(payload, suppressed, log, { hermesHome })

  if (blocked && !blocked.ok) {
    throw new Error(formatStateCompatBlockSummary(blocked))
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
  if (!ownAppImage(check.execPath, env)) {
    return false
  }

  const lockPid = (check.readLockPid ?? readChromiumSingletonLockPid)(check.userDataDir)

  if (!lockPid || lockPid === process.pid) {
    return false
  }

  // A Desktop built from source holds the same lock; it has no AppImage to update.
  const owner = (check.readProcessInstallStamp ?? readLinuxProcessInstallStamp)(lockPid)

  const ownerBuild = isStableBundledStamp(owner) ? payloadCopyKey(owner) : null

  return ownerBuild !== null && ownerBuild !== payloadCopyKey(check.installStamp)
}

/**
 * Check Stable bundle eligibility before requesting the lock on macOS (different installed
 * version) or after losing it on Linux (different build from the lock owner's).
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

type LockApp = Pick<App, 'requestSingleInstanceLock' | 'getPath'>

function requestLockClearingStale(app: LockApp): boolean {
  if (app.requestSingleInstanceLock()) {
    return true
  }

  const stalePid = removeStaleSingletonLock(app.getPath('userData'))

  if (stalePid !== null) {
    console.error(`[hermes] removed stale SingletonLock (owner ${stalePid} dead); retrying launch`)

    return app.requestSingleInstanceLock()
  }

  return false
}

export interface PrimaryOrSecondaryLock {
  isPrimaryInstance: boolean
  secondaryBundleHandoff: boolean
}

// Both URL schemes main.ts accepts (dev adds `hermes-dev`); a launch carrying either is a delivery.
const LAUNCH_DEEP_LINK_SCHEMES = ['hermes', 'hermes-dev'] as const

/** A launch whose argv carries something the running app must receive (deep link or summon flag). */
function carriesLaunchDelivery(argv: readonly string[]): boolean {
  return extractDeepLink(argv, LAUNCH_DEEP_LINK_SCHEMES) !== null || hasClosePreviewFlag(argv)
}

type HandoffCheckOverrides = Pick<SecondaryBundleHandoffCheck, 'homeDir' | 'access' | 'exists' | 'readBundleVersion'>

/**
 * Acquire Electron's single-instance lock (clearing stale Linux/X11 locks from #78101)
 * and, when another instance holds the lock, decide whether this Stable bundle should
 * stay alive briefly for a secondary upgrade/downgrade handoff instead of exiting silently.
 *
 * macOS: a lock request that LOSES before `ready` suppresses `ready` for good, and one that
 * loses after `ready` sends the holder `second-instance`, whose handler activates its window
 * over this process's prompt. So a different-version Stable bundle facing a live GUI from
 * another `.app` never requests the lock: it is a handoff-only process that always exits or
 * relaunches from /Applications, so it never boots as primary and never needs the lock.
 * A launch that carries a deep link or summon flag keeps the ordinary request, which
 * delivers it to the running app, and then exits instead of prompting.
 */
export function acquirePrimaryOrSecondaryLock(opts: {
  app: Pick<App, 'requestSingleInstanceLock' | 'getPath' | 'getVersion' | 'isPackaged' | 'exit'>
  installStamp: Readonly<InstallStamp> | null
  platform?: NodeJS.Platform
  execPath?: string
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
  handoffCheck?: HandoffCheckOverrides
  readMacLockOwnerBundle?: (userDataDir: string) => string | null
}): PrimaryOrSecondaryLock {
  const env = opts.env ?? process.env
  const argv = opts.argv ?? process.argv
  const platform = opts.platform ?? process.platform
  const execPath = opts.execPath ?? process.execPath
  const isPackaged = Boolean(opts.app.isPackaged) || Boolean(env.HERMES_DESKTOP_IS_PACKAGED)
  const isStable = (): boolean => isStableBundledDesktop({ isPackaged, stamp: opts.installStamp, env, argv })

  const handoffEligible = (): boolean =>
    shouldAttemptSecondaryBundleHandoff({
      ...opts.handoffCheck,
      isPackaged,
      installStamp: opts.installStamp,
      platform,
      execPath,
      userDataDir: opts.app.getPath('userData'),
      appVersion: typeof opts.app.getVersion === 'function' ? opts.app.getVersion() : '',
      env,
      argv
    })

  const macDelivery = platform === 'darwin' && carriesLaunchDelivery(argv)

  if (platform === 'darwin' && !macDelivery && isStable() && handoffEligible()) {
    const ownBundle = resolveMacAppBundle(execPath, 'darwin')
    const userDataDir = opts.app.getPath('userData')
    const ownerBundle = (opts.readMacLockOwnerBundle ?? (dir => readMacLiveLockOwnerBundle({ userDataDir: dir })))(
      userDataDir
    )

    if (ownBundle && ownerBundle && path.posix.resolve(ownerBundle) !== path.posix.resolve(ownBundle)) {
      console.error(`[hermes] ${ownerBundle} is running; handing off without the single-instance lock`)

      return { isPrimaryInstance: false, secondaryBundleHandoff: true }
    }
  }

  if (requestLockClearingStale(opts.app)) {
    return { isPrimaryInstance: true, secondaryBundleHandoff: false }
  }

  // On macOS a pre-ready loss suppresses `ready`, even if the owner probe missed.
  // Only the lockless path above can hand off there.
  const secondaryBundleHandoff = platform !== 'darwin' && isStable() && handoffEligible()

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
  hermesHome: string
  resourcesPath: string
  checkStateCompat?: (payloadRoot?: string | null) => Promise<StateCompatCheckResult>
  log: (message: string) => void
}

/**
 * True when a Linux payload sits inside an ephemeral AppImage FUSE mount (`/tmp/.mount_*`)
 * or `--appimage-extract-and-run` directory (`appimage_extracted_*`) that vanishes on exit.
 */
export function isEphemeralLinuxPayloadPath(payloadRoot: string, tmpDir: string = os.tmpdir()): boolean {
  const normalized = path.posix.resolve(payloadRoot.replace(/\\/g, '/'))

  if (/\/(?:appimage_extracted_|\.(?:mount)_)/.test(normalized)) {
    return true
  }

  const resolvedTmp = path.posix.resolve(tmpDir.replace(/\\/g, '/'))

  return normalized.startsWith(`${resolvedTmp}/`) && /appimage|\.mount_/i.test(normalized.slice(resolvedTmp.length))
}

/**
 * Verify that a resolved payload is durable for permanent CLI links, gateway units, and upgrades:
 * - When a Linux AppImage FUSE copy plan applies, reject any payload that fell back outside `plan.root`.
 * - On Linux without a FUSE plan (e.g. `--appimage-extract-and-run`), reject ephemeral extract dirs.
 */
export function isDurablePayloadForPlan(
  payloadRoot: string,
  plan: PayloadCopyPlan | null,
  platform: NodeJS.Platform = process.platform,
  tmpDir: string = os.tmpdir()
): boolean {
  if (plan) {
    const resolvedPayload = path.resolve(payloadRoot)
    const resolvedStore = path.resolve(plan.root)

    return resolvedPayload.startsWith(`${resolvedStore}${path.sep}`)
  }

  if (platform === 'linux') {
    return !isEphemeralLinuxPayloadPath(payloadRoot, tmpDir)
  }

  return true
}

type PayloadCopyNoticeDeps = Pick<SecondaryBundleHandoffDeps, 'app' | 'appName' | 'dialog' | 'installStamp' | 'log'>

const STATE_COMPAT_NOTICE_DELAY_MS = 3_000

/**
 * Unpacking or checking can take a minute, and here no window exists yet to say so. The rollback supervisor stops
 * watching at about that age too, so its clock waits; it still restores the old image if this launch dies.
 */
async function withStartupNotice<T>(
  deps: PayloadCopyNoticeDeps,
  text: { message: string; detail: string },
  work: (show: () => void) => Promise<T>
): Promise<T> {
  const notice = new AbortController()
  const resumeRollbackTimeout = pausePendingAppImageRollbackTimeout(process.execPath, process.env, process.platform)

  const show = async (): Promise<void> => {
    try {
      await deps.dialog.showMessageBox({
        type: 'info',
        title: deps.appName,
        ...text,
        buttons: ['Hide'],
        noLink: true,
        signal: notice.signal
      })
    } catch (error) {
      deps.log(`[payload] could not show the startup notice: ${String(error)}`)
    }
  }

  try {
    // Not awaited: the box stays open until the work is done or the user hides it.
    return await work(() => void show())
  } finally {
    notice.abort()
    resumeRollbackTimeout()
  }
}

function withPayloadCopyNotice<T>(
  deps: PayloadCopyNoticeDeps,
  copy: (progress: BootProgress) => Promise<T>
): Promise<T> {
  return withStartupNotice(
    deps,
    {
      message: `Preparing ${deps.appName} ${bundleStampVersion(deps.installStamp, deps.app.getVersion())}…`,
      detail: 'This can take a minute. The app opens when it is ready.'
    },
    copy
  )
}

function withStateCompatNotice<T>(deps: PayloadCopyNoticeDeps, check: () => Promise<T>): Promise<T> {
  return withStartupNotice(
    deps,
    {
      message: 'Checking your saved chats…',
      detail: `This can take a few minutes on a slow computer. ${deps.appName} opens when it is done.`
    },
    async show => {
      const timer = setTimeout(show, STATE_COMPAT_NOTICE_DELAY_MS)

      try {
        return await check()
      } finally {
        clearTimeout(timer)
      }
    }
  )
}

async function prepareDurableBundledPayload(
  opts: PayloadCopyNoticeDeps & { resourcesPath: string; plan: PayloadCopyPlan | null }
): Promise<PayloadInfo | null> {
  if (process.platform === 'linux' && opts.plan) {
    const payload = await withPayloadCopyNotice(opts, progress => runnableBundledPayload(opts.log, progress))

    if (!payload || !isDurablePayloadForPlan(payload.root, opts.plan, 'linux')) {
      opts.log('[install] durable payload copy unavailable (fell back to temporary AppImage mount)')

      return null
    }

    return payload
  }

  const payload = bundledPayload(opts.resourcesPath, opts.installStamp)

  if (!payload) {
    return null
  }

  if (!isDurablePayloadForPlan(payload.root, null, process.platform)) {
    opts.log(`[install] refusing to register services/upgrade from ephemeral payload path: ${payload.root}`)

    return null
  }

  return payload
}

function buildPayloadStateCompatChecker(
  deps: PayloadCopyNoticeDeps & Pick<SecondaryBundleHandoffDeps, 'resourcesPath' | 'hermesHome' | 'checkStateCompat'>
): (payloadRoot?: string | null) => Promise<StateCompatCheckResult> {
  const check =
    deps.checkStateCompat ??
    ((payloadRoot?: string | null) =>
      checkBundledPayloadStateCompat({
        resourcesPath: payloadRoot ? undefined : deps.resourcesPath,
        payloadRoot: payloadRoot ?? undefined,
        installStamp: deps.installStamp,
        hermesHome: deps.hermesHome
      }))

  // On macOS a box without a parent window blocks the app and ignores its close signal.
  return process.platform === 'darwin' ? check : payloadRoot => withStateCompatNotice(deps, () => check(payloadRoot))
}

function createMacGuardOptions(
  deps: Pick<
    SecondaryBundleHandoffDeps,
    'app' | 'dialog' | 'appName' | 'isPackaged' | 'installStamp' | 'hermesHome' | 'resourcesPath' | 'checkStateCompat' | 'log'
  >,
  homeDir: string
): MacApplicationsGuardDeps {
  const checkStateCompat = buildPayloadStateCompatChecker(deps)

  return {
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
    checkStateCompat: () => checkStateCompat(null),
    log: deps.log
  }
}

function wrapDialogWithRollbackPause(dialog: Pick<Dialog, 'showMessageBox'>): Pick<Dialog, 'showMessageBox'> {
  return {
    showMessageBox: (async (...args: Parameters<Dialog['showMessageBox']>) => {
      const release = pausePendingAppImageRollbackTimeout(process.execPath, process.env, process.platform)

      try {
        return await Reflect.apply(dialog.showMessageBox, dialog, args)
      } finally {
        release()
      }
    }) as Dialog['showMessageBox']
  }
}

function createLinuxGuardOptions(
  deps: SecondaryBundleHandoffDeps,
  opts: {
    homeDir: string
    userDataDir: string
    plan: PayloadCopyPlan | null
    isSecondaryHandoff: boolean
    /** Collects versioned AppImages to set aside once every start-up check has passed. */
    superseded?: SupersededAppImage[]
  }
): LinuxAppImageGuardDeps {
  const { homeDir, userDataDir, plan, isSecondaryHandoff } = opts
  const runningBuildKey = plan?.key ?? (deps.installStamp ? payloadCopyKey(deps.installStamp) : null)
  let installedId: string | null = null

  return {
    dialog: wrapDialogWithRollbackPause(deps.dialog),
    appName: deps.appName,
    isPackaged: deps.isPackaged,
    installStamp: deps.installStamp,
    execPath: process.execPath,
    homeDir,
    runningBuildKey,
    ...(isSecondaryHandoff
      ? { isSecondaryHandoff: true }
      : {
          detectInstalledBundle: async () => {
            const installed = await detectInstalledLinuxStableBundle({
              homeDir,
              env: process.env,
              runningBuildKey,
              runningAppImage: ownAppImage(process.execPath, process.env)
            })

            installedId = installed?.appImagePath ? fileId(installed.appImagePath) : null

            return installed
          }
        }),
    stopInstalledApp: existing => stopInstalledLinuxApp(userDataDir, existing, deps.log),
    prepareNewPayload: async prepareOpts => {
      if (prepareOpts?.staged && process.platform === 'linux' && plan) {
        const buildDir = await withPayloadCopyNotice(deps, progress =>
          preparePayloadCopy({
            plan,
            binDir: path.join(homeDir, '.local', 'bin'),
            serviceUnitDirs: gatewayUnitDirs(process.env, homeDir),
            log: deps.log,
            progress,
            staged: true
          })
        )

        if (!buildDir) {
          return null
        }

        const payload = bundledPayload(buildDir, deps.installStamp)

        if (!payload || !isDurablePayloadForPlan(payload.root, plan, 'linux')) {
          return null
        }

        return { payloadRoot: payload.root, buildDir }
      }

      const payload = await prepareDurableBundledPayload({ ...deps, plan })

      return payload ? { payloadRoot: payload.root, buildDir: path.dirname(payload.root) } : null
    },
    refreshCliLinks: payloadRoot => {
      const payload = bundledPayload(path.dirname(payloadRoot), deps.installStamp)

      if (payload) {
        provisionCliLinks(payload.commands, path.join(homeDir, '.local', 'bin'), deps.log)
      }
    },
    refreshGatewayService: (payloadRoot, previousPayloadDir) =>
      refreshLinuxBundledGatewayService(payloadRoot, { homeDir, previousPayloadDir, log: deps.log }),
    repairGatewayService: payloadRoot => repairLinuxBundledGatewayService(payloadRoot, { homeDir, log: deps.log }),
    pruneStalePayloads: async (_bundlesRoot, _currentBuildDir, supersededBuildKey) => {
      if (plan && supersededBuildKey) {
        await removeSupersededPayloadCopy(
          {
            plan,
            binDir: path.join(homeDir, '.local', 'bin'),
            serviceUnitDirs: gatewayUnitDirs(process.env, homeDir),
            log: deps.log
          },
          supersededBuildKey
        )
      }
    },
    replaceAppImageFile: (running, old) => {
      // A versioned file is not replaced in place, so this launch goes on, with checks that can still fail.
      if (opts.superseded && isVersionedAppImageFilename(old)) {
        opts.superseded.push({ file: old, id: installedId })

        return { activeAppImage: running, replaced: false }
      }

      // This ends the updater's automatic rollback. The version it replaced comes first: it is the one that ran last.
      adoptUpdaterBackup(userDataDir, runningBuildKey)

      return replaceInstalledAppImage({ userDataDir, build: runningBuildKey, running }, old)
    },
    relaunchTarget: target => relaunchUpdatedAppImage(target, process.env),
    checkStateCompat: buildPayloadStateCompatChecker(deps),
    updatePending: fs.existsSync(path.join(userDataDir, PENDING_RELAUNCH_FILENAME)),
    log: deps.log
  }
}

export function buildBundleMigrationCliArgs(
  mode: 'inspect' | 'migrate',
  opts: {
    sourceRoot?: string | null
    runningAppPath?: string | null
    bundleVersion?: string | null
    bundleCommit?: string | null
    bundleCommitDate?: number | null
    forceStop?: boolean
    allowDowngrade?: boolean
    repairDanglingShims?: boolean
  }
): string[] {
  const args = mode === 'inspect' ? ['inspect', '--json'] : ['migrate', '--yes', '--json']
  // Limited launcher repair never names a source root or force-stops anything, and always keeps the checkout.
  const repair = mode === 'migrate' && Boolean(opts.repairDanglingShims)

  if (mode === 'migrate' && opts.sourceRoot && !repair) {
    args.push('--source-root', opts.sourceRoot)
  }

  if (opts.runningAppPath) {
    args.push('--running-app-path', opts.runningAppPath)
  }

  if (opts.bundleVersion) {
    args.push('--bundle-version', opts.bundleVersion)
  }

  if (opts.bundleCommit) {
    args.push('--bundle-commit', opts.bundleCommit)
  }

  if (opts.bundleCommitDate !== null && opts.bundleCommitDate !== undefined) {
    args.push('--bundle-commit-date', String(opts.bundleCommitDate))
  }

  // The CLI defaults to deleting eligible checkouts. Desktop only switches installations.
  if (mode === 'migrate') {
    args.push('--keep-checkout')

    if (!repair) {
      args.push(opts.allowDowngrade ? '--confirmed-downgrade' : '--require-compatible')
    }
  }

  if (mode === 'migrate' && opts.forceStop && !repair) {
    args.push('--force-stop')
  }

  if (repair) {
    args.push('--repair-dangling-shims')
  }

  return args
}

async function refuseSupervisedCliReplacement(
  deps: Pick<BundleLaunchGuardsDeps, 'appName' | 'dialog' | 'log'>,
  blocked: Extract<StateCompatCheckResult, { ok: false }>
): Promise<false> {
  deps.log(
    `[payload] supervised Linux activation blocked before CLI link switch (${blocked.stopClass}): ${blocked.reason}`
  )
  markPendingAppImageRollbackRequested(process.execPath, process.env, process.platform)

  try {
    await deps.dialog.showMessageBox({
      type: 'warning',
      title: deps.appName,
      message: blocked.explanation.message,
      detail: formatStateCompatBlockDetail(
        blocked,
        `Automatic activation paused. Your existing ${deps.appName} AppImage and CLI links were left active.`
      ),
      buttons: ['Quit'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })
  } catch (dialogError) {
    deps.log(
      `[payload] could not display state-compat refusal dialog: ${dialogError instanceof Error ? dialogError.message : String(dialogError)}`
    )
  }

  return false
}

// Supervised non-Stable launches (e.g. Canary) skip the Stable guards above and only hit D7b when
// backend resolution replaces CLI links. Run the actual runnable-payload CLI replacement gate
// before deleting the rollback backup so a failure on the durable copy (e.g. EACCES on a noexec
// XDG_DATA_HOME) still pauses the supervisor timeout and exits 4, and a verified replacement
// commits the links once via the cached single-flight payload.
async function verifySupervisedCliReplacementCompat(
  deps: BundleLaunchGuardsDeps,
  homeDir: string,
  linuxPlan: PayloadCopyPlan | null,
  inspectPayload: PayloadInfo | null,
  suppressed: boolean,
  guard: LinuxAppImageGuardResult | null
): Promise<boolean> {
  if (suppressed || !inspectPayload || !process.env[APPIMAGE_ROLLBACK_BACKUP_ENV]) {
    return true
  }

  const binDir = path.join(homeDir, '.local', 'bin')

  if (!deps.resolveRunnablePayload) {
    const planned = linuxPlan
      ? bundledPayload(path.join(linuxPlan.root, linuxPlan.key), deps.installStamp)
      : inspectPayload
    const mayReplace =
      (planned &&
        shouldProvisionBundledCliLinks(planned.root, deps.log) &&
        wouldReplaceBundledCliLink(planned.commands, binDir)) ||
      (planned !== inspectPayload &&
        shouldProvisionBundledCliLinks(inspectPayload.root, deps.log) &&
        wouldReplaceBundledCliLink(inspectPayload.commands, binDir))

    // A guard that still has to take over checked saved state for the links it will switch.
    if (!mayReplace || pendingTakeover(guard)) {
      return true
    }
  }

  let runnable: PayloadInfo | null

  try {
    runnable = deps.resolveRunnablePayload
      ? await deps.resolveRunnablePayload(deps.log)
      : linuxPlan
        ? await withPayloadCopyNotice(deps, progress => runnableBundledPayload(deps.log, progress))
        : inspectPayload
  } catch (error) {
    return await refuseSupervisedCliReplacement(
      deps,
      unverifiedStateCompat(
        `could not prepare runnable payload before CLI link switch: ${error instanceof Error ? error.message : String(error)}`
      )
    )
  }

  if (!runnable) {
    return true
  }

  const blocked = await maybeProvisionBundledCliLinks(runnable, false, deps.log, {
    hermesHome: deps.hermesHome,
    binDir,
    checkStateCompat: () => buildPayloadStateCompatChecker(deps)(runnable.root)
  })

  if (blocked && !blocked.ok) {
    return await refuseSupervisedCliReplacement(deps, blocked)
  }

  return true
}

// A supervised update needs a failure signal to restore the old image. Ordinary quits and
// intentional relaunches still exit successfully.
function activationExitCode(result: LinuxAppImageGuardResult | SourceMigrationGuardResult): number {
  return process.platform === 'linux' &&
    process.env[APPIMAGE_ROLLBACK_BACKUP_ENV] &&
    result.action === 'exit' &&
    result.reason === 'state-compat-blocked'
    ? STATE_COMPAT_BLOCKED_EXIT
    : 0
}

/**
 * Runs inside `app.whenReady()` when a secondary Stable bundled macOS or Linux AppImage
 * launched while another copy held SingletonLock. Always exits when done (or relaunches).
 */
export async function runSecondaryBundleHandoff(deps: SecondaryBundleHandoffDeps): Promise<void> {
  try {
    const homeDir = os.homedir()

    if (process.platform === 'darwin') {
      const result = await guardMacApplicationsLaunch(createMacGuardOptions(deps, homeDir))

      if (result.action === 'relaunching') {
        return
      }

      deps.app.exit(0)

      return
    }

    if (process.platform === 'linux') {
      const userDataDir = deps.app.getPath('userData')
      const plan = resolveLinuxPayloadCopyPlan(deps.resourcesPath, deps.installStamp, homeDir, deps.log)

      const result = await guardLinuxAppImageLaunch(
        createLinuxGuardOptions(deps, { homeDir, userDataDir, plan, isSecondaryHandoff: true })
      )
      deps.app.exit(activationExitCode(result))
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
  checkStateCompat?: (payloadRoot?: string | null) => Promise<StateCompatCheckResult>
  resolveRunnablePayload?: (log: (message: string) => void) => Promise<PayloadInfo | null>
  /** Windows: per-user shortcut access for handing off installer-created source shortcuts. */
  shortcuts?: Pick<Shell, 'readShortcutLink' | 'writeShortcutLink'>
  onMacGuardResult?: (result: MacApplicationsGuardResult) => void
  log: (message: string) => void
}

/** Only a successful migration of a source checkout on this launch authorizes shortcut changes. */
const SHORTCUT_REPAIR_REASONS = new Set<SourceMigrationGuardResult['reason']>([
  'migrated-switched-over',
  'migrated-deleted',
  'migrated-partial'
])

/**
 * Windows only: right after this launch's source switch, hand off the installer-created
 * `Hermes.lnk` for that checkout: remove the Start Menu one (the package has its own entry) and
 * point the Desktop one at the registered package. Never blocks startup.
 */
export function scheduleSourceShortcutRepair(
  deps: BundleLaunchGuardsDeps,
  sourceMigrationResult: SourceMigrationGuardResult | null,
  userDataDir: string
): Promise<unknown> | null {
  if (
    process.platform !== 'win32' ||
    !sourceMigrationResult ||
    sourceMigrationResult.action !== 'continue' ||
    !sourceMigrationResult.sourceRoot ||
    !SHORTCUT_REPAIR_REASONS.has(sourceMigrationResult.reason)
  ) {
    return null
  }

  return runSourceShortcutRepair(deps, sourceMigrationResult.sourceRoot, userDataDir).catch(error => {
    deps.log(`[migration] source shortcut repair failed: ${error instanceof Error ? error.message : String(error)}`)
  })
}

async function runSourceShortcutRepair(
  deps: BundleLaunchGuardsDeps,
  sourceRoot: string,
  userDataDir: string
): Promise<unknown> {
  const shortcuts = deps.shortcuts ?? (await import('electron')).shell

  return repairSourceDesktopShortcuts({
    platform: process.platform,
    env: process.env,
    sourceRoot,
    desktopFolders: [deps.app.getPath('desktop')],
    startMenuFolders: [path.win32.join(deps.app.getPath('appData'), 'Microsoft', 'Windows', 'Start Menu', 'Programs')],
    prepareIcon: () => {
      const source = path.join(deps.resourcesPath, 'icon.ico')

      if (!fs.existsSync(source)) {
        return null
      }

      const target = path.join(userDataDir, 'Hermes.ico')
      fs.copyFileSync(source, target)

      return target
    },
    readShortcutLink: shortcutPath => shortcuts.readShortcutLink(shortcutPath),
    writeShortcutLink: (shortcutPath, operation, options) => shortcuts.writeShortcutLink(shortcutPath, operation, options),
    resolveActivation: async (): Promise<PackageActivation> => {
      const { runChannelPowerShell } = await import('./updater/channel-native')
      const result = await runChannelPowerShell(
        RESOLVE_PACKAGE_ACTIVATION_PS,
        JSON.stringify({ executable: process.execPath })
      )

      return JSON.parse(result.stdout) as PackageActivation
    },
    log: deps.log
  })
}

/** Take over the old version an in-app update left hidden. */
export function adoptUpdaterBackup(
  userDataDir: string,
  build: string | null,
  execPath: string = process.execPath,
  env: NodeJS.ProcessEnv = process.env
): void {
  const running = ownAppImage(execPath, env) ?? execPath

  releasePendingAppImageRollback(
    backup =>
      void replaceAppImage({ userDataDir, build, running }, backup, keep => ({
        activeAppImage: running,
        replaced: true,
        previous: retireAppImageBackup(backup, keep)
      })),
    execPath,
    env
  )
}

/** An installed AppImage to set aside after the start-up checks, and which file that was when it was found. */
interface SupersededAppImage {
  file: string
  id: string | null
}

function replaceInstalledAppImage(app: RunningAppImage, installed: string): AppImageSwap {
  return replaceAppImage(app, installed, keep => defaultReplaceAppImageFile(app.running, installed, keep))
}

/** The guards let this AppImage start: keep the versions it replaced until a window of this one connects. */
async function followAppImageStart(
  deps: BundleLaunchGuardsDeps,
  userDataDir: string,
  guard: LinuxAppImageGuardResult | null,
  superseded: SupersededAppImage[]
): Promise<void> {
  const build = payloadCopyKey(deps.installStamp)
  const moved = guard?.action === 'continue' ? guard.activeAppImage : undefined
  const running = moved ?? ownAppImage(process.execPath, process.env)
  adoptUpdaterBackup(userDataDir, build)

  if (running) {
    const replaceAppImageFile = (file: string, old: string) => replaceInstalledAppImage({ userDataDir, build, running: file }, old)

    for (const { file, id } of superseded) {
      // The checks can wait for an answer: by now another file can be at that path.
      if (id && id === fileId(file)) {
        await swapPreviousAppImage({ ...deps, replaceAppImageFile }, running, file, deps.app.getVersion())
      } else {
        deps.log(`[install] left ${file} alone: it cannot be told whether it is still the older version`)
      }
    }

    ipcMain.once('hermes:gateway:connected', startAppImage({ userDataDir, build, running }, deps.log))
  }
}

function pendingTakeover(guard: LinuxAppImageGuardResult | null) {
  return guard?.action === 'continue' ? guard.activate : undefined
}

/** Only once nothing brings the old version back any more. A launch that dies in here is finished by the next one. */
async function takeOverInstall(
  guard: LinuxAppImageGuardResult | null
): Promise<{ guard: LinuxAppImageGuardResult | null; failed: boolean }> {
  const activate = pendingTakeover(guard)

  if (!activate) {
    return { guard, failed: false }
  }

  const failure = await activate()

  return { guard: failure ?? ({ ...guard, activate: undefined } as LinuxAppImageGuardResult), failed: Boolean(failure) }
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
  const macGuardResult = await guardMacApplicationsLaunch(createMacGuardOptions(deps, homeDir))

  deps.onMacGuardResult?.(macGuardResult)

  if (macGuardResult.action === 'relaunching' || macGuardResult.action === 'exit') {
    if (macGuardResult.action === 'exit') {
      deps.app.exit(0)
    }

    return {
      macGuardResult,
      linuxGuardResult: null,
      sourceMigrationResult: null,
      shouldStopStartup: true,
      suppressCliProvision: macGuardResult.action === 'exit'
    }
  }

  // 2. Linux AppImage direct-download upgrade-in-place / downgrade refusal
  let linuxGuardResult: LinuxAppImageGuardResult | null = null
  const superseded: SupersededAppImage[] = []
  let suppressCliProvision = false
  const linuxPlan =
    process.platform === 'linux'
      ? resolveLinuxPayloadCopyPlan(deps.resourcesPath, deps.installStamp, homeDir, deps.log)
      : null

  if (process.platform === 'linux') {
    linuxGuardResult = await guardLinuxAppImageLaunch(
      createLinuxGuardOptions(deps, { homeDir, userDataDir, plan: linuxPlan, isSecondaryHandoff: false, superseded })
    )

    if (linuxGuardResult.action === 'relaunching' || linuxGuardResult.action === 'exit') {
      deps.app.exit(activationExitCode(linuxGuardResult))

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
      dialog: wrapDialogWithRollbackPause(deps.dialog),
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
      canProvisionCliLinks: () => {
        if (process.platform === 'win32') {
          return true
        }

        if (process.platform === 'linux' && !linuxPlan && isEphemeralLinuxPayloadPath(inspectPayload.root)) {
          return false
        }

        return shouldProvisionBundledCliLinks(inspectPayload.root, deps.log)
      },
      // Migration and repair both remove old commands. Don't do either without a replacement.
      canRepairLaunchers: () => process.platform === 'win32' || !suppressCliProvision,
      launcherWorks: launcher => {
        if (process.platform === 'win32') {
          return true
        }

        try {
          fs.accessSync(launcher, fs.constants.X_OK)

          return fs.statSync(launcher).isFile()
        } catch {
          return false
        }
      },
      inspectSource: async ({ hermesHome, runningAppPath: appPath, bundleVersion, bundleCommit, bundleCommitDate }) => {
        const args = buildBundleMigrationCliArgs('inspect', {
          runningAppPath: appPath,
          bundleVersion,
          bundleCommit,
          bundleCommitDate
        })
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
        forceStop,
        allowDowngrade,
        repairDanglingShims
      }) => {
        // Always execute destructive migration & service re-registration from a durable payload copy
        // (never an ephemeral Linux AppImage FUSE mount under /tmp/.mount_*).
        const durablePayload = await prepareDurableBundledPayload({ ...deps, plan: linuxPlan })

        if (!durablePayload) {
          throw new Error(
            'Could not unpack the bundled runtime to permanent storage; refusing to register services from a temporary AppImage mount.'
          )
        }

        const args = buildBundleMigrationCliArgs('migrate', {
          sourceRoot,
          runningAppPath: appPath,
          bundleVersion,
          bundleCommit,
          bundleCommitDate,
          forceStop,
          allowDowngrade,
          repairDanglingShims
        })
        const parsed = await runBundledSourceMigrationCli(durablePayload, args, {
          hermesHome,
          timeoutMs: SOURCE_MIGRATION_RUN_TIMEOUT_MS,
          log: deps.log
        })

        if (!parsed || typeof parsed !== 'object') {
          throw new Error('bundle_migration returned an empty response')
        }

        return parsed as SourceMigrationExecutionResult
      },
      afterMigrate: async () => {
        if (process.platform === 'win32' || suppressCliProvision) {
          return
        }

        const runnable = await prepareDurableBundledPayload({ ...deps, plan: linuxPlan })

        if (runnable && shouldProvisionBundledCliLinks(runnable.root, deps.log)) {
          provisionCliLinks(runnable.commands, path.join(homeDir, '.local', 'bin'), deps.log)
        }
      },
      checkStateCompat: () => buildPayloadStateCompatChecker(deps)(inspectPayload.root),
      log: deps.log
    })

    if (sourceMigrationResult.action === 'exit') {
      deps.app.exit(activationExitCode(sourceMigrationResult))

      return {
        macGuardResult,
        linuxGuardResult,
        sourceMigrationResult,
        shouldStopStartup: true,
        suppressCliProvision: true
      }
    }
  }

  let finalSuppressCliProvision = suppressCliProvision || sourceMigrationResult?.reason === 'migration-deferred'

  if (process.platform === 'linux') {
    const cliCompatOk = await verifySupervisedCliReplacementCompat(
      deps,
      homeDir,
      linuxPlan,
      inspectPayload,
      finalSuppressCliProvision,
      linuxGuardResult
    )

    if (!cliCompatOk) {
      deps.app.exit(STATE_COMPAT_BLOCKED_EXIT)

      return {
        macGuardResult,
        linuxGuardResult,
        sourceMigrationResult,
        shouldStopStartup: true,
        suppressCliProvision: true
      }
    }

    await followAppImageStart(deps, userDataDir, linuxGuardResult, superseded)
    const takeover = await takeOverInstall(linuxGuardResult)
    linuxGuardResult = takeover.guard
    finalSuppressCliProvision ||= takeover.failed
    delete process.env[APPIMAGE_IN_APP_UPDATE_ENV]
  }

  void scheduleSourceShortcutRepair(deps, sourceMigrationResult, userDataDir)

  return {
    macGuardResult,
    linuxGuardResult,
    sourceMigrationResult,
    shouldStopStartup: false,
    suppressCliProvision: finalSuppressCliProvision
  }
}
