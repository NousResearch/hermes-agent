/**
 * Linux AppImage direct-download in-place upgrade and downgrade guard (HACORE-860).
 *
 * When a user with an existing Stable bundled Linux AppImage downloads and launches
 * another Stable AppImage:
 * - Strictly newer version → confirm in-place upgrade: stop older AppImage & gateway,
 *   stage & verify the new unpacked payload first, replace unversioned AppImage or
 *   remove superseded versioned AppImage, update ~/.local/bin links and systemd gateway
 *   service, prune stale idle payload copies, and relaunch if needed.
 * - Strictly older version → warn/refuse downgrade; never overwrite ~/.local/bin links,
 *   never replace the AppImage, never touch the systemd gateway service.
 * - Identical version from another AppImage file → inform the user without clobbering.
 *
 * Strictly scoped to Stable bundled Linux AppImages (`isStableBundledDesktop`).
 * Never touches user data (`~/.hermes/`, Electron `userData`).
 */
import fs from 'node:fs'
import path from 'node:path'

import type { Dialog } from 'electron'

import {
  type CompletedAppImageBuild,
  listCompletedAppImageBuilds,
  payloadCopiesRoot,
  readStagedBuildMeta,
  setCompletedBuildStaged,
  type StagedUpgradeMeta,
  updateCompletedAppImagePath
} from './appimage-payload'
import type { InstallStamp } from './install-stamp'
import { compareBundleVersions } from './mac-applications-guard'
import { type AppImageSwap, fileId, setAsideAppImage } from './previous-appimage'
import {
  APPIMAGE_IN_APP_UPDATE_ENV,
  ownAppImage,
  pausePendingAppImageRollbackTimeout,
  pendingAppImageRollback
} from './relaunch-target'
import { bundleStampVersion, isStableBundledDesktop, isStableBundledStamp, readPayloadInstallStamp } from './stable-bundle-guard'
import {
  formatStateCompatBlockDetail,
  type StateCompatBlocked,
  type StateCompatCheckResult,
  type StateCompatStopClass,
  unverifiedStateCompat
} from './state-compat-guard'
import { ROLLBACK_GUIDE } from './update-stop-remedy'

export interface ExistingLinuxBundleInfo {
  version: string
  buildKey: string | null
  payloadDir: string | null
  appImagePath: string | null
  source: 'cli-link' | 'bundle-store' | 'running-instance'
}

export interface LinuxInstalledStopResult {
  stopped: boolean
  busy?: boolean
  error?: string
}

export type LinuxAppImageGuardResult =
  | { action: 'relaunching'; target: string; upgraded: true }
  | {
      action: 'exit'
      reason: 'downgrade-refused' | 'same-version-installed' | 'state-compat-blocked' | 'user-declined-secondary'
      stopClass?: StateCompatStopClass
      error?: string
    }
  | {
      action: 'continue'
      reason:
        | 'already-active'
        | 'downgrade-warned'
        | 'error'
        | 'no-existing-bundle'
        | 'not-appimage'
        | 'not-linux'
        | 'not-stable-bundle'
        | 'same-version-installed'
        | 'uncomparable-version'
        | 'upgrade-failed'
        | 'upgrade-stop-failed'
        | 'upgraded'
        | 'user-declined'
      suppressCliProvision?: boolean
      error?: string
      /** Where the running AppImage is now, when a step after moving it failed. */
      activeAppImage?: string
      /**
       * Makes this version the installed one (CLI links, gateway unit, active record) and removes the old payload.
       * Left to the caller while the launch supervisor can still bring the old AppImage back: until then the old
       * version has to find its own install untouched, or it refuses to open as a downgrade.
       */
      activate?: () => Promise<LinuxAppImageContinue | null>
    }

type LinuxAppImageContinue = Extract<LinuxAppImageGuardResult, { action: 'continue' }>

export interface LinuxAppImageGuardDeps {
  dialog: Pick<Dialog, 'showMessageBox'>
  appName: string
  isPackaged: boolean
  installStamp: Readonly<InstallStamp> | null
  execPath: string
  homeDir: string
  platform?: NodeJS.Platform
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
  /** Running bundle's payload copy key (from payloadCopyPlan), if known. */
  runningBuildKey?: string | null
  /** True when invoked before exiting a secondary instance while an older AppImage holds SingletonLock. */
  isSecondaryHandoff?: boolean
  /** Optional explicit running AppImage version override (defaults to bundleStampVersion(installStamp)). */
  runningVersion?: string | null
  /** Detect an already-installed active Stable bundle (defaults to CLI symlink + bundle store scan). */
  detectInstalledBundle?: () => Promise<ExistingLinuxBundleInfo | null>
  /** Gracefully stop a running older AppImage and/or older bundled gateway before replacing. */
  stopInstalledApp?: (existing: ExistingLinuxBundleInfo) => Promise<LinuxInstalledStopResult>
  /** Unpack and verify this AppImage's payload copy BEFORE mutating any existing AppImage file. */
  prepareNewPayload?: (opts?: { staged?: boolean }) => Promise<{ payloadRoot: string; buildDir: string } | null>
  /** Refresh ~/.local/bin CLI symlinks to point at the new verified payload. */
  refreshCliLinks?: (payloadRoot: string) => Promise<void> | void
  /** Refresh a user systemd gateway service if it pointed at the previous bundle payload. Return false on failure. */
  refreshGatewayService?: (
    payloadRoot: string,
    previousPayloadDir?: string | null
  ) => Promise<boolean | void> | boolean | void
  /** Repair the active build's gateway unit if an earlier upgrade pointed it at a missing private launcher. */
  repairGatewayService?: (payloadRoot: string) => Promise<boolean | void> | boolean | void
  /** Update complete.json's appImagePath and clear staged after adopting the target AppImage (overrideable in tests). */
  updateCompletedAppImagePath?: (buildDir: string, appImagePath: string) => Promise<boolean>
  /** Mark or unmark a build's complete.json as staged before stopping the prior AppImage (overrideable in tests). */
  setCompletedBuildStaged?: (
    buildDir: string,
    staged: boolean,
    stagedUpgrade?: StagedUpgradeMeta | null
  ) => Promise<boolean>
  /** Relaunch the upgraded AppImage target after this process exits. */
  relaunchTarget?: (targetAppImage: string) => void
  /** Replace/clean up the old AppImage file on disk (overrideable in tests). */
  replaceAppImageFile?: (runningAppImage: string, previousAppImage: string) => AppImageSwap
  /** Clean up the idle superseded Stable payload copy (overrideable in tests). */
  pruneStalePayloads?: (bundlesRoot: string, currentBuildDir: string, supersededBuildKey: string | null) => Promise<void>
  /** Fail-closed D7b saved-state compatibility check; receives the staged payload root when available. */
  checkStateCompat?: (payloadRoot?: string | null) => Promise<StateCompatCheckResult>
  /** An in-app update was started and this launch is the first to open since. */
  updatePending?: boolean
  log: (message: string) => void
}

function sameResolvedFile(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) {
    return false
  }

  if (path.resolve(a) === path.resolve(b)) {
    return true
  }

  try {
    return fs.realpathSync(a) === fs.realpathSync(b)
  } catch {
    return false
  }
}

/**
 * Upstream AppImage naming rule (matching updater/appimage-client.ts):
 * - A filename WITHOUT a SemVer triple (`Hermes.AppImage`) is the user's chosen stable
 *   path, so direct-download upgrade atomically replaces it with the new AppImage.
 * - A filename WITH a SemVer triple (`HermesBundled-0.24.0-linux-x86_64.AppImage`) is
 *   set aside until the new version has connected, leaving the new versioned file.
 */
export function isVersionedAppImageFilename(filePath: string): boolean {
  return /\d+\.\d+\.\d+/.test(path.basename(filePath))
}

function moveOrCopyFileAtomically(source: string, destination: string, onCommitted: () => void): void {
  try {
    fs.renameSync(source, destination)
    onCommitted()

    return
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EXDEV') {
      throw error
    }
  }

  const staging = fs.mkdtempSync(path.join(path.dirname(destination), '.hermes-upgrade-'))

  try {
    const staged = path.join(staging, path.basename(destination))
    fs.copyFileSync(source, staged, fs.constants.COPYFILE_FICLONE)
    fs.chmodSync(staged, 0o755)
    fs.renameSync(staged, destination)
    onCommitted()
  } finally {
    fs.rmSync(staging, { recursive: true, force: true })
  }

  fs.rmSync(source, { force: true })
}

/**
 * Default filesystem handoff for the previous AppImage file, called ONLY after the new
 * AppImage's payload copy has already been staged and verified.
 */
export function defaultReplaceAppImageFile(
  runningAppImage: string,
  previousAppImage: string,
  keep = true
): AppImageSwap {
  if (sameResolvedFile(runningAppImage, previousAppImage)) {
    return { activeAppImage: runningAppImage, replaced: false }
  }

  if (!fs.existsSync(previousAppImage)) {
    return { activeAppImage: runningAppImage, replaced: false }
  }

  if (isVersionedAppImageFilename(previousAppImage)) {
    const previous = keep ? setAsideAppImage(previousAppImage) : null

    if (!keep) {
      fs.rmSync(previousAppImage, { force: true })
    }

    return { activeAppImage: runningAppImage, replaced: false, previous }
  }

  const previous = keep ? setAsideAppImage(previousAppImage, { leave: true }) : null
  const previousId = previous && fileId(previous)
  let committed = false

  try {
    moveOrCopyFileAtomically(runningAppImage, previousAppImage, () => {
      committed = true
    })
  } catch (error) {
    // Once the new version is in place, all that can fail is removing the download.
    if (!committed) {
      if (previous && previousId && previousId === fileId(previous)) {
        fs.rmSync(previous, { force: true })
      }

      throw error
    }
  }

  return { activeAppImage: previousAppImage, replaced: true, previous, previousId }
}

function readSymlinkTargetOrNull(linkPath: string): string | null {
  try {
    const stat = fs.lstatSync(linkPath)

    if (!stat.isSymbolicLink()) {
      return null
    }

    const raw = fs.readlinkSync(linkPath)

    return path.isAbsolute(raw) ? raw : path.resolve(path.dirname(linkPath), raw)
  } catch {
    return null
  }
}

function buildMatchesStableChannel(build: CompletedAppImageBuild): boolean {
  if (build.stamp) {
    return isStableBundledStamp(build.stamp)
  }

  return build.channel === null || build.channel === 'stable'
}

/**
 * Discover the currently installed active Stable Linux AppImage bundle from:
 * 1. `~/.local/bin/hermes` symlink into `<XDG data>/hermes/bundles/<key>/agent-payload/bin/hermes`, or
 * 2. The most recently used Stable build in `<XDG data>/hermes/bundles/`.
 */
export async function detectInstalledLinuxStableBundle(opts: {
  homeDir: string
  env?: NodeJS.ProcessEnv
  runningBuildKey?: string | null
  runningAppImage?: string | null
}): Promise<ExistingLinuxBundleInfo | null> {
  const env = opts.env ?? process.env
  const root = payloadCopiesRoot(env, opts.homeDir)
  // Exclude payloads staged for an unfinished upgrade so a failed stop/swap can retry cleanly.
  const builds = (await listCompletedAppImageBuilds(root)).filter(build => buildMatchesStableChannel(build) && !build.staged)
  const byKey = new Map(builds.map(build => [build.key, build]))

  // 1. Prefer the build currently linked from ~/.local/bin/hermes.
  const cliLink = path.join(opts.homeDir, '.local', 'bin', 'hermes')
  const linked = readSymlinkTargetOrNull(cliLink)

  if (linked) {
    const resolvedRoot = path.resolve(root)
    const rel = path.relative(resolvedRoot, path.resolve(linked))

    if (rel && !rel.startsWith('..') && !path.isAbsolute(rel)) {
      const key = rel.split(path.sep)[0]
      const matched = byKey.get(key)

      if (matched && matched.version) {
        return {
          version: matched.version,
          buildKey: matched.key,
          payloadDir: matched.payloadDir,
          appImagePath: matched.appImagePath,
          source: 'cli-link'
        }
      }
    }
  }

  // 2. Otherwise inspect the most recently used completed Stable build whose AppImage still exists
  //    (when a path was recorded). If the running build is already the most recently used build for
  //    this AppImage path, return it so the caller classifies it as `already-active` instead of
  //    falling through to an older retained build (e.g. one kept for a stopped system gateway
  //    service), unless a strictly newer completed build with an existing AppImage is still present.
  for (const build of builds) {
    if (!build.version) {
      continue
    }

    if (build.appImagePath && !fs.existsSync(build.appImagePath)) {
      continue
    }

    if (opts.runningBuildKey && build.key === opts.runningBuildKey) {
      if (sameResolvedFile(build.appImagePath, opts.runningAppImage)) {
        const newerInstalled = builds.find(
          other =>
            other.key !== build.key &&
            other.version !== null &&
            other.appImagePath !== null &&
            fs.existsSync(other.appImagePath) &&
            compareBundleVersions(other.version, build.version!) === 1
        )
        const chosen = newerInstalled ?? build

        return {
          version: chosen.version!,
          buildKey: chosen.key,
          payloadDir: chosen.payloadDir,
          appImagePath: chosen.appImagePath,
          source: 'bundle-store'
        }
      }

      continue
    }

    return {
      version: build.version,
      buildKey: build.key,
      payloadDir: build.payloadDir,
      appImagePath: build.appImagePath,
      source: 'bundle-store'
    }
  }

  return null
}

/**
 * The build a live process runs, from the stamp beside its executable. With a D-Bus session, as on
 * any Linux desktop, Electron 44 leaves `/proc/<pid>/environ` blank, so APPIMAGE is not readable there.
 */
export function readLinuxProcessInstallStamp(pid: number): Readonly<InstallStamp> | null {
  if (!Number.isInteger(pid) || pid <= 0) {
    return null
  }

  try {
    const appDir = path.dirname(fs.readlinkSync(`/proc/${pid}/exe`))

    return readPayloadInstallStamp(path.join(appDir, 'resources', 'agent-payload'))
  } catch {
    return null
  }
}

/**
 * Read the owning PID from Electron's Chromium `SingletonLock` symlink (`<hostname>-<pid>`).
 */
export function readChromiumSingletonLockPid(userDataDir: string): number | null {
  try {
    const target = fs.readlinkSync(path.join(userDataDir, 'SingletonLock'))
    const dash = target.lastIndexOf('-')

    if (dash < 0) {
      return null
    }

    const pid = Number(target.slice(dash + 1))

    return Number.isInteger(pid) && pid > 0 ? pid : null
  } catch {
    return null
  }
}

async function handleLinuxDowngrade(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo,
  runningVersion: string
): Promise<LinuxAppImageGuardResult> {
  deps.log(
    `[install] Linux AppImage downgrade refused (${runningVersion} < installed ${existing.version}); preserving existing install`
  )

  const buttons = deps.isSecondaryHandoff ? ['Quit'] : ['Quit', 'Continue without changing links']
  const { response } = await deps.dialog.showMessageBox({
    type: 'warning',
    title: `Newer ${deps.appName} already installed`,
    message: `A newer version of ${deps.appName} (${existing.version}) is already installed`,
    detail:
      `This AppImage is version ${runningVersion}, which is older than your installed version ${existing.version}. ` +
      'Downgrading is blocked to protect your data and CLI links. ' +
      (existing.appImagePath ? `Launch ${existing.appImagePath} instead.` : `Launch version ${existing.version} instead.`),
    buttons,
    defaultId: 0,
    cancelId: 0,
    noLink: true
  })

  if (response === 0 || deps.isSecondaryHandoff) {
    return { action: 'exit', reason: 'downgrade-refused' }
  }

  return { action: 'continue', reason: 'downgrade-warned', suppressCliProvision: true }
}

async function handleLinuxSameVersion(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo,
  runningVersion: string
): Promise<LinuxAppImageGuardResult> {
  deps.log(
    `[install] Linux AppImage version ${runningVersion} is already installed at ${existing.appImagePath ?? 'bundle store'}`
  )

  if (deps.isSecondaryHandoff) {
    return { action: 'exit', reason: 'same-version-installed' }
  }

  await deps.dialog.showMessageBox({
    type: 'info',
    title: `${deps.appName} ${runningVersion} already installed`,
    message: `${deps.appName} ${runningVersion} is already installed`,
    detail:
      (existing.appImagePath
        ? `Version ${runningVersion} is already installed at ${existing.appImagePath}. `
        : `Version ${runningVersion} is already installed. `) +
      'Continuing without replacing your existing install or CLI links.',
    buttons: ['Continue'],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  })

  return { action: 'continue', reason: 'same-version-installed', suppressCliProvision: true }
}

function buildLinuxUpgradeDetail(
  appName: string,
  existing: ExistingLinuxBundleInfo,
  runningVersion: string
): string {
  const pathSuffix = existing.appImagePath ? ` (${existing.appImagePath})` : ''
  const replaceClause = !existing.appImagePath
    ? ','
    : isVersionedAppImageFilename(existing.appImagePath)
      ? ', removes the older AppImage,'
      : `, replaces ${existing.appImagePath} in place,`

  return (
    `${appName} ${existing.version} is currently installed${pathSuffix}. ` +
    `Updating upgrades your bundled CLI links and gateway to ${runningVersion}${replaceClause}` +
    ' and keeps all your settings, sessions, skills, and memories intact.'
  )
}

async function stopLinuxInstalledForUpgrade(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo
): Promise<LinuxAppImageGuardResult | null> {
  if (!deps.stopInstalledApp) {
    return null
  }

  const stopResult = await deps.stopInstalledApp(existing)

  if (stopResult.stopped) {
    return null
  }

  const detail = stopResult.busy
    ? `The running ${deps.appName} has an active task. Finish or stop it, then launch the new AppImage again.`
    : `Could not stop the running ${deps.appName}${stopResult.error ? ` (${stopResult.error})` : ''}. Quit it manually, then try again.`

  deps.log(`[install] Linux AppImage upgrade paused because installed app could not stop: ${stopResult.error ?? 'busy'}`)
  await deps.dialog.showMessageBox({
    type: 'info',
    title: `Could not update ${deps.appName}`,
    message: `${deps.appName} ${existing.version} is still running`,
    detail,
    buttons: ['Continue'],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  })

  return deps.isSecondaryHandoff
    ? { action: 'exit', reason: 'user-declined-secondary' }
    : {
        action: 'continue',
        reason: 'upgrade-stop-failed',
        suppressCliProvision: true,
        ...(stopResult.error ? { error: stopResult.error } : {})
      }
}

export async function swapPreviousAppImage(
  deps: Pick<LinuxAppImageGuardDeps, 'appName' | 'dialog' | 'log' | 'replaceAppImageFile'>,
  runningAppImage: string,
  existingAppImagePath: string | null,
  runningVersion: string
): Promise<{ activeAppImage: string; replacedInPlace: boolean }> {
  if (!existingAppImagePath || sameResolvedFile(existingAppImagePath, runningAppImage)) {
    return { activeAppImage: runningAppImage, replacedInPlace: false }
  }

  const replaceFn = deps.replaceAppImageFile ?? defaultReplaceAppImageFile

  try {
    const result = replaceFn(runningAppImage, existingAppImagePath)

    return { activeAppImage: result.activeAppImage, replacedInPlace: result.replaced }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    deps.log(`[install] could not replace/remove previous AppImage (${existingAppImagePath}): ${message}`)
    await deps.dialog.showMessageBox({
      type: 'warning',
      title: `Partial ${deps.appName} update`,
      message: `Updated ${deps.appName}, but could not remove the old AppImage file`,
      detail:
        `${deps.appName} ${runningVersion} is ready to use, but ${existingAppImagePath} could not be updated ` +
        `(${message}). You can delete the old file manually.`,
      buttons: ['Continue'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    })

    return { activeAppImage: runningAppImage, replacedInPlace: false }
  }
}

async function runPendingUpgradeRefresh(
  deps: LinuxAppImageGuardDeps,
  payloadRoot: string,
  previousPayloadDir: string | null,
  contextLabel: string
): Promise<LinuxAppImageContinue | null> {
  try {
    await deps.refreshCliLinks?.(payloadRoot)
    const svcResult = await deps.refreshGatewayService?.(payloadRoot, previousPayloadDir)

    if (svcResult === false) {
      deps.log(`[install] ${contextLabel}: gateway systemd service refresh failed; keeping staged upgrade state`)

      return {
        action: 'continue',
        reason: 'upgrade-failed',
        suppressCliProvision: true,
        error: 'could not refresh gateway systemd unit'
      }
    }

    return null
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    deps.log(`[install] ${contextLabel}: ${message}`)

    return {
      action: 'continue',
      reason: 'upgrade-failed',
      suppressCliProvision: true,
      error: message
    }
  }
}

async function finalizeLinuxUpgradeAfterSwap(
  deps: LinuxAppImageGuardDeps,
  opts: {
    existing: ExistingLinuxBundleInfo
    runningVersion: string
    activeAppImage: string
    prepared: { payloadRoot: string; buildDir: string }
  }
): Promise<LinuxAppImageContinue | null> {
  const { existing, runningVersion, activeAppImage, prepared } = opts

  // Refresh CLI links and gateway services WHILE staged + stagedUpgrade stay durable on disk,
  // so a crash or unit-write failure before activation is always retried on the next launch.
  if (prepared.payloadRoot) {
    const refreshFailure = await runPendingUpgradeRefresh(
      deps,
      prepared.payloadRoot,
      existing.payloadDir,
      `Linux AppImage post-upgrade refresh failed (${existing.version} -> ${runningVersion})`
    )

    if (refreshFailure) {
      return refreshFailure
    }
  }

  if (prepared.buildDir) {
    const syncMarker = deps.updateCompletedAppImagePath ?? updateCompletedAppImagePath
    const activated = await syncMarker(prepared.buildDir, activeAppImage).catch(() => false)

    if (!activated) {
      deps.log(
        `[install] aborting Linux AppImage upgrade (${existing.version} -> ${runningVersion}): failed to activate ${prepared.buildDir} marker`
      )
      await deps.dialog.showMessageBox({
        type: 'error',
        title: `Could not finish updating ${deps.appName}`,
        message: `Could not finalize ${deps.appName} ${runningVersion} metadata`,
        detail:
          `Could not update the runtime marker for ${deps.appName} ${runningVersion}. ` +
          'Prior payload files were kept intact. Try launching the new AppImage again.',
        buttons: ['Continue'],
        defaultId: 0,
        cancelId: 0,
        noLink: true
      })

      return {
        action: 'continue',
        reason: 'upgrade-failed',
        suppressCliProvision: true,
        error: 'could not activate upgraded payload marker'
      }
    }
  }

  return null
}

async function pruneSupersededPayload(
  deps: LinuxAppImageGuardDeps,
  env: NodeJS.ProcessEnv,
  buildDir: string,
  supersededBuildKey: string | null
): Promise<void> {
  try {
    await deps.pruneStalePayloads?.(payloadCopiesRoot(env, deps.homeDir), buildDir, supersededBuildKey)
  } catch (error) {
    deps.log(`[install] could not remove the superseded payload copy: ${String(error)}`)
  }
}

/**
 * Restart to update was the user's yes, and the updater has already replaced the installed file.
 * Hermes' children can inherit the flag, so an installed file this launch would still replace asks.
 */
function finishesInAppUpdate(
  env: NodeJS.ProcessEnv,
  existing: ExistingLinuxBundleInfo,
  runningAppImage: string
): boolean {
  return (
    env[APPIMAGE_IN_APP_UPDATE_ENV] === 'true' &&
    (!existing.appImagePath ||
      sameResolvedFile(existing.appImagePath, runningAppImage) ||
      !fs.existsSync(existing.appImagePath))
  )
}

async function confirmLinuxUpgrade(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo,
  runningVersion: string
): Promise<boolean> {
  const { response } = await deps.dialog.showMessageBox({
    type: 'question',
    title: `Update ${deps.appName}`,
    message: `Update installed ${deps.appName} from ${existing.version} to ${runningVersion}?`,
    detail: buildLinuxUpgradeDetail(deps.appName, existing, runningVersion),
    buttons: ['Update installed app', deps.isSecondaryHandoff ? 'Cancel' : 'Keep running here'],
    defaultId: 0,
    cancelId: 1,
    noLink: true
  })

  return response === 0
}

type StateCompatGateDeps = Pick<
  LinuxAppImageGuardDeps,
  'appName' | 'dialog' | 'checkStateCompat' | 'execPath' | 'env' | 'platform' | 'log'
>

/** Where the previous AppImage is now. Updaters before 1.1.1 delete it before this launch can refuse (#176269). */
function previousAppImageNotice(deps: StateCompatGateDeps, existing: ExistingLinuxBundleInfo | null): string {
  const env = deps.env ?? process.env

  if (pendingAppImageRollback(deps.execPath, env)) {
    return ' Quit to go back to the version you had.'
  }

  if (!existing?.appImagePath) {
    return ''
  }

  const previous = existing.appImagePath

  if (sameResolvedFile(previous, ownAppImage(deps.execPath, env) ?? '')) {
    return ' This version replaced the previous AppImage.'
  }

  return fs.existsSync(previous)
    ? ` ${deps.appName} ${existing.version} is still installed at ${previous}.`
    : ` The previous AppImage is no longer at ${previous}.`
}

function stateCompatBlockCopy(
  appName: string,
  blocked: StateCompatBlocked,
  previous: string
): { message: string; detail: string } {
  const explanation =
    blocked.stopClass === 'state_compat_unverified'
      ? {
          message: `${appName} could not check your saved chats`,
          detail:
            'A new version checks that it can read your saved chats before it opens, and this check did not finish. ' +
            'If the computer is busy, wait a moment and try again.'
        }
      : {
          message: `This version of ${appName} cannot read your saved chats`,
          detail:
            'At least one agent has saved work this version does not support. Open it with the version that saved it, ' +
            `then finish or clear that work, or restore a snapshot.\n\n${ROLLBACK_GUIDE}`
        }

  return {
    message: explanation.message,
    detail: formatStateCompatBlockDetail(
      { ...blocked, explanation },
      `${appName} stayed closed, and your chats and settings were not changed.${previous}`
    )
  }
}

async function runStateCompatCheck(
  deps: StateCompatGateDeps,
  payloadRoot?: string | null
): Promise<StateCompatCheckResult> {
  try {
    return deps.checkStateCompat
      ? await deps.checkStateCompat(payloadRoot)
      : unverifiedStateCompat('saved-state compatibility check is not configured')
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    return unverifiedStateCompat(`saved-state compatibility check failed: ${message}`)
  }
}

/** True when the user asked for another try, which only an unfinished check offers. */
async function askAfterBlockedStateCompat(
  deps: StateCompatGateDeps,
  existing: ExistingLinuxBundleInfo | null,
  blocked: StateCompatBlocked
): Promise<boolean> {
  const canRetry = blocked.stopClass === 'state_compat_unverified'

  try {
    const { response } = await deps.dialog.showMessageBox({
      type: 'warning',
      title: deps.appName,
      ...stateCompatBlockCopy(deps.appName, blocked, previousAppImageNotice(deps, existing)),
      buttons: canRetry ? ['Try again', 'Quit'] : ['Quit'],
      defaultId: 0,
      cancelId: canRetry ? 1 : 0,
      noLink: true
    })

    return canRetry && response === 0
  } catch (dialogError) {
    const message = dialogError instanceof Error ? dialogError.message : String(dialogError)

    deps.log(`[install] could not display state-compat refusal dialog: ${message}`)

    return false
  }
}

async function verifyLinuxStateCompat(
  deps: StateCompatGateDeps,
  existing: ExistingLinuxBundleInfo | null,
  payloadRoot?: string | null
): Promise<LinuxAppImageGuardResult | null> {
  for (;;) {
    const result = await runStateCompatCheck(deps, payloadRoot)

    if (result.ok) {
      return null
    }

    deps.log(`[install] Linux AppImage activation blocked (${result.stopClass}): ${result.reason}`)

    // Kept on refusal: the launch supervisor restores the previous AppImage once this process exits.
    const resumeRollbackTimeout = pausePendingAppImageRollbackTimeout(
      deps.execPath,
      deps.env ?? process.env,
      deps.platform ?? process.platform
    )

    if (!(await askAfterBlockedStateCompat(deps, existing, result))) {
      return {
        action: 'exit',
        reason: 'state-compat-blocked',
        stopClass: result.stopClass,
        error: result.reason
      }
    }

    resumeRollbackTimeout()
  }
}

async function performLinuxUpgrade(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo,
  runningAppImage: string,
  runningVersion: string,
  env: NodeJS.ProcessEnv
): Promise<LinuxAppImageGuardResult> {
  const inAppUpdate = finishesInAppUpdate(env, existing, runningAppImage)

  if (!inAppUpdate && !(await confirmLinuxUpgrade(deps, existing, runningVersion))) {
    deps.log(`[install] user declined Linux AppImage upgrade (${existing.version} -> ${runningVersion})`)

    return deps.isSecondaryHandoff
      ? { action: 'exit', reason: 'user-declined-secondary' }
      : { action: 'continue', reason: 'user-declined', suppressCliProvision: true }
  }

  // Verify/stage the new durable payload copy BEFORE stopping the running app or mutating files.
  let prepared: { payloadRoot: string; buildDir: string } | null = null

  const stagedUpgradeMeta: StagedUpgradeMeta = {
    previousBuildKey: existing.buildKey,
    previousPayloadDir: existing.payloadDir
  }

  if (deps.prepareNewPayload) {
    try {
      prepared = await deps.prepareNewPayload({ staged: true })
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)

      deps.log(`[install] Linux AppImage payload copy failed before stopping installed app: ${message}`)
      prepared = null
    }

    if (prepared?.buildDir) {
      const markStaged = deps.setCompletedBuildStaged ?? setCompletedBuildStaged
      const stagedOk = await markStaged(prepared.buildDir, true, stagedUpgradeMeta).catch(() => false)

      if (!stagedOk) {
        deps.log(`[install] could not mark ${prepared.buildDir} as staged before stopping installed app`)
        prepared = null
      }
    }

    if (!prepared?.payloadRoot) {
      const detail =
        `Could not prepare the runtime files for ${deps.appName} ${runningVersion} in permanent storage. ` +
        `Your existing ${deps.appName} ${existing.version} installation was left untouched. ` +
        'Free up disk space and try launching the new AppImage again.'

      deps.log(`[install] aborting Linux AppImage upgrade (${existing.version} -> ${runningVersion}): payload copy unavailable`)
      await deps.dialog.showMessageBox({
        type: 'error',
        title: `Could not update ${deps.appName}`,
        message: `Could not prepare ${deps.appName} ${runningVersion} for upgrade`,
        detail,
        buttons: ['Continue'],
        defaultId: 0,
        cancelId: 0,
        noLink: true
      })

      return {
        action: 'continue',
        reason: 'upgrade-failed',
        suppressCliProvision: true,
        error: 'durable payload copy unavailable'
      }
    }
  }

  const preSwapBlocked = await verifyLinuxStateCompat(deps, existing, prepared?.payloadRoot)

  if (preSwapBlocked) {
    return preSwapBlocked
  }

  const stopBlocked = await stopLinuxInstalledForUpgrade(deps, existing)

  if (stopBlocked) {
    return stopBlocked
  }

  // Nobody agreed to touch a file that turned up since; the updater's swap is done.
  const { activeAppImage, replacedInPlace } = inAppUpdate
    ? { activeAppImage: runningAppImage, replacedInPlace: false }
    : await swapPreviousAppImage(deps, runningAppImage, existing.appImagePath, runningVersion)

  let pruned: Promise<void> | undefined

  const activate = async (): Promise<LinuxAppImageContinue | null> => {
    if (prepared) {
      const finalizeFailure = await finalizeLinuxUpgradeAfterSwap(deps, {
        existing,
        runningVersion,
        activeAppImage,
        prepared
      })

      if (finalizeFailure) {
        return { ...finalizeFailure, activeAppImage }
      }
    }

    deps.log(
      `[install] upgraded Linux AppImage from ${existing.version} to ${runningVersion} (active: ${activeAppImage})`
    )

    pruned = prepared?.payloadRoot
      ? pruneSupersededPayload(deps, env, prepared.buildDir, existing.buildKey)
      : undefined

    return null
  }

  const relaunchTarget = replacedInPlace || deps.isSecondaryHandoff ? deps.relaunchTarget : undefined

  if (!relaunchTarget && pendingAppImageRollback(deps.execPath, env)) {
    return { action: 'continue', reason: 'upgraded', activate }
  }

  const failure = await activate()

  if (failure) {
    return failure
  }

  if (relaunchTarget) {
    // This process exits now, which would cut the deletion short.
    await pruned
    relaunchTarget(activeAppImage)

    return { action: 'relaunching', target: activeAppImage, upgraded: true }
  }

  return { action: 'continue', reason: 'upgraded' }
}

async function adoptStagedSoleInstall(
  deps: LinuxAppImageGuardDeps,
  env: NodeJS.ProcessEnv,
  runningAppImage: string
): Promise<LinuxAppImageGuardResult | null> {
  if (!deps.runningBuildKey) {
    return null
  }

  const buildDir = path.join(payloadCopiesRoot(env, deps.homeDir), deps.runningBuildKey)
  const { staged, stagedUpgrade } = await readStagedBuildMeta(buildDir)

  if (!staged) {
    return null
  }

  const payloadRoot = path.join(buildDir, 'agent-payload')

  if (stagedUpgrade && !fs.existsSync(payloadRoot)) {
    deps.log(`[install] staged sole AppImage payload missing at ${payloadRoot}; keeping staged state`)

    return {
      action: 'continue',
      reason: 'upgrade-failed',
      suppressCliProvision: true,
      error: 'staged payload directory missing'
    }
  }

  // Gate every staged marker (with or without stagedUpgrade metadata) before clearing staged or refreshing services.
  const stagedBlocked = await verifyLinuxStateCompat(deps, null, payloadRoot)

  if (stagedBlocked) {
    return stagedBlocked
  }

  const activate = async (): Promise<LinuxAppImageContinue | null> => {
    if (stagedUpgrade) {
      const refreshFailure = await runPendingUpgradeRefresh(
        deps,
        payloadRoot,
        stagedUpgrade.previousPayloadDir,
        'staged sole AppImage upgrade resume failed before activation'
      )

      if (refreshFailure) {
        return refreshFailure
      }
    }

    const syncMarker = deps.updateCompletedAppImagePath ?? updateCompletedAppImagePath
    const activated = await syncMarker(buildDir, runningAppImage).catch(() => false)

    if (!activated) {
      deps.log(`[install] could not adopt staged sole AppImage build at ${buildDir} for ${runningAppImage}`)

      return {
        action: 'continue',
        reason: 'upgrade-failed',
        suppressCliProvision: true,
        error: 'could not adopt staged AppImage payload marker'
      }
    }

    if (stagedUpgrade) {
      void pruneSupersededPayload(deps, env, buildDir, stagedUpgrade.previousBuildKey)
    }

    return null
  }

  const adopted = { action: 'continue', reason: stagedUpgrade ? 'upgraded' : 'no-existing-bundle' } as const

  return pendingAppImageRollback(deps.execPath, env) ? { ...adopted, activate } : ((await activate()) ?? adopted)
}

async function repairActiveGatewayService(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo
): Promise<LinuxAppImageGuardResult> {
  if (existing.payloadDir && deps.repairGatewayService) {
    try {
      if ((await deps.repairGatewayService(existing.payloadDir)) === false) {
        deps.log('[install] active build gateway systemd unit repair failed; will retry next launch')
      }
    } catch (error) {
      deps.log(`[install] active build gateway systemd unit repair failed: ${String(error)}`)
    }
  }

  return { action: 'continue', reason: 'already-active' }
}

async function dispatchLinuxBundleComparison(
  deps: LinuxAppImageGuardDeps,
  existing: ExistingLinuxBundleInfo,
  runningAppImage: string,
  runningVersion: string,
  env: NodeJS.ProcessEnv
): Promise<LinuxAppImageGuardResult> {
  const blocked = await verifyLinuxStateCompat(deps, existing)

  if (blocked) {
    return blocked
  }

  const cmp = compareBundleVersions(runningVersion, existing.version)

  if (cmp === 0 && sameResolvedFile(existing.appImagePath, runningAppImage)) {
    return await repairActiveGatewayService(deps, existing)
  }

  if (cmp === null) {
    deps.log(
      `[install] Linux AppImage version comparison inconclusive (${runningVersion} vs installed ${existing.version})`
    )

    return { action: 'continue', reason: 'uncomparable-version' }
  }

  if (cmp < 0) {
    return await handleLinuxDowngrade(deps, existing, runningVersion)
  }

  if (cmp === 0) {
    return await handleLinuxSameVersion(deps, existing, runningVersion)
  }

  return await performLinuxUpgrade(deps, existing, runningAppImage, runningVersion, env)
}

export async function guardLinuxAppImageLaunch(deps: LinuxAppImageGuardDeps): Promise<LinuxAppImageGuardResult> {
  const platform = deps.platform ?? process.platform

  if (platform !== 'linux') {
    return { action: 'continue', reason: 'not-linux' }
  }

  const env = deps.env ?? process.env
  const argv = deps.argv ?? process.argv

  if (!isStableBundledDesktop({ isPackaged: deps.isPackaged, stamp: deps.installStamp, env, argv })) {
    return { action: 'continue', reason: 'not-stable-bundle' }
  }

  const runningAppImage = ownAppImage(deps.execPath, env)

  if (!runningAppImage) {
    return { action: 'continue', reason: 'not-appimage' }
  }

  const runningVersion = deps.runningVersion ?? bundleStampVersion(deps.installStamp)

  if (!runningVersion) {
    return { action: 'continue', reason: 'uncomparable-version' }
  }

  try {
    const existing = deps.detectInstalledBundle
      ? await deps.detectInstalledBundle()
      : await detectInstalledLinuxStableBundle({
          homeDir: deps.homeDir,
          env,
          runningBuildKey: deps.runningBuildKey,
          runningAppImage
        })

    if (!existing) {
      const adoptFailure = await adoptStagedSoleInstall(deps, env, runningAppImage)

      return adoptFailure ?? { action: 'continue', reason: 'no-existing-bundle' }
    }

    if (deps.runningBuildKey && existing.buildKey === deps.runningBuildKey) {
      // The update did not land, but the version that failed may have saved something this one cannot read.
      const blocked = deps.updatePending ? await verifyLinuxStateCompat(deps, null, existing.payloadDir) : null

      return blocked ?? (await repairActiveGatewayService(deps, existing))
    }

    return await dispatchLinuxBundleComparison(deps, existing, runningAppImage, runningVersion, env)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    deps.log(`[install] Linux AppImage upgrade guard failed: ${message}`)

    return { action: 'continue', reason: 'error', error: message }
  }
}
