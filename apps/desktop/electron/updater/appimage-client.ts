import { type ChildProcess, execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import electronUpdater, { type UpdateCheckResult } from 'electron-updater'
import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import type {
  DownloadExecutorResult,
  DownloadExecutorTask,
  DownloadUpdateOptions,
  UpdateInfoAndProvider
} from 'electron-updater/out/AppUpdater'
import type { InstallOptions } from 'electron-updater/out/BaseUpdater'
import { FileWithEmbeddedBlockMapDifferentialDownloader } from 'electron-updater/out/differentialDownloader/FileWithEmbeddedBlockMapDifferentialDownloader'
import type { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'
import { load } from 'js-yaml'
import type { SemVer } from 'semver'

import feedContract from '../../update-feed.cjs'
import { stageDownloadedPayload } from '../appimage-payload-stage'
import { INSTALL_STAMP } from '../install-stamp'
import { LAUNCHER_READY_FD_ENV } from '../linux-launcher-ready'
import { restoreLaunchTmpdir } from '../linux-sandbox-relaunch'
import { copyAppImageStatus, linkOrCopyAppImage } from '../previous-appimage'
import {
  APPIMAGE_IN_APP_UPDATE_ENV,
  APPIMAGE_ROLLBACK_BACKUP_ENV,
  canRelaunch,
  mountFreeEnv,
  type RelaunchRollback,
  removeAppImageRollbackMarker,
  spawnRelaunch
} from '../relaunch-target'
import {
  checkAppImageArchiveStateCompat,
  resolveBundledPayloadSafely,
  type StateCompatStamp,
  unverifiedStateCompat
} from '../state-compat-guard'
import { collectRelaunchArgs } from '../updater-process'

import { AppImageStrategy, type AppImageStrategyDeps } from './appimage'
import { sameBaseCanaryFloorVersion } from './canary-version'
import { channelPublicBase } from './channel-protocol'
import { failStalledDownloads } from './download-stall'
import { ExternalStrategy } from './external'
import { downloadRanges, verifyDownload } from './range-executor'

import type { UpdaterStrategy } from './index'

/** What the caller gives the AppImage client; it builds the updater and finds the feed itself. */
export interface AppImageClientDeps extends Omit<
  AppImageStrategyDeps,
  'updater' | 'appImage' | 'feedUrl' | 'canReplace'
> {
  feedBaseUrl: string
  /** Target `HERMES_HOME` checked before swapping the downloaded AppImage (fails closed if missing). */
  hermesHome?: string
  /** Override for `process.resourcesPath` when resolving the running payload (tests). */
  resourcesPath?: string
  /** Override for baked `INSTALL_STAMP` when resolving the running payload (tests). */
  installStamp?: StateCompatStamp
  log: (message: string) => void
}

export interface RelaunchHost {
  argv: string[]
  execPath: string
  spawn: typeof spawnRelaunch
}

/**
 * Start the new AppImage once this process is gone, like every other self-relaunch on Linux
 * (app-relaunch.ts): started at once, as electron-updater does, it would lose the single-instance
 * lock to this process and quit, and it would inherit this image's mount entries.
 */
export function relaunchUpdatedAppImage(
  target: string,
  env: NodeJS.ProcessEnv,
  host: RelaunchHost = { argv: process.argv, execPath: process.execPath, spawn: spawnRelaunch },
  rollback?: RelaunchRollback
): ChildProcess {
  const childEnv: NodeJS.ProcessEnv = mountFreeEnv({ ...env }, target, host.execPath)
  delete childEnv[LAUNCHER_READY_FD_ENV]
  delete childEnv[APPIMAGE_ROLLBACK_BACKUP_ENV]
  restoreLaunchTmpdir(childEnv)

  // A launch without FUSE (--appimage-extract-and-run) must start the new image the same way.
  if (env.APPDIR && path.basename(env.APPDIR).startsWith('appimage_extracted_')) {
    childEnv.APPIMAGE_EXTRACT_AND_RUN = '1'
  }

  if (!canRelaunch(target, 'not restarting', childEnv)) {
    throw new Error(`Hermes was updated, but ${target} cannot be started. Start it yourself.`)
  }

  const args = collectRelaunchArgs(host.argv.slice(1))

  return rollback
    ? host.spawn(target, args, childEnv, host.execPath, { rollback })
    : host.spawn(target, args, childEnv, host.execPath)
}

/**
 * Put the download at destination in one rename, so a failure leaves whatever was there.
 * A download on another filesystem is first copied beside destination for the same reason.
 * `onCommitted` fires immediately after the rename succeeds so a post-rename cleanup error
 * still records that `destination` now holds the replacement.
 */
function moveIntoPlace(download: string, destination: string, onCommitted?: () => void): void {
  try {
    fs.renameSync(download, destination)
    onCommitted?.()

    return
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EXDEV') {
      throw error
    }
  }

  const staging: string = fs.mkdtempSync(path.join(path.dirname(destination), '.hermes-update-'))

  try {
    const staged: string = path.join(staging, path.basename(destination))
    fs.copyFileSync(download, staged, fs.constants.COPYFILE_FICLONE)
    fs.renameSync(staged, destination)
    onCommitted?.()
  } finally {
    fs.rmSync(staging, { recursive: true, force: true })
  }

  fs.rmSync(download, { force: true })
}

interface AppImageRollbackState {
  current: string
  destination: string
  download: string
  backup: string
  movedIntoPlace: boolean
  currentBackedUp: boolean
}

function rollbackAppImage(state: AppImageRollbackState): unknown {
  const { current, destination, download, backup, movedIntoPlace, currentBackedUp } = state
  let restoreError: unknown = null

  if (destination === current) {
    if (movedIntoPlace && currentBackedUp) {
      if (!fs.existsSync(download)) {
        try {
          fs.linkSync(current, download)
        } catch {
          // Cross-filesystem or already reclaimed; prioritize restoring the active AppImage.
        }
      }

      try {
        fs.renameSync(backup, current)
      } catch (err) {
        restoreError = err
      }
    } else if (currentBackedUp) {
      try {
        fs.rmSync(backup, { force: true })
      } catch {
        // Leave no secondary error masking the failed move.
      }
    }

    if (currentBackedUp) {
      removeAppImageRollbackMarker(backup)
    }

    return restoreError
  }

  if (currentBackedUp) {
    try {
      fs.renameSync(backup, current)
    } catch (err) {
      restoreError = err
    }

    removeAppImageRollbackMarker(backup)
  }

  if (movedIntoPlace) {
    try {
      if (fs.existsSync(download)) {
        fs.rmSync(destination, { force: true })
      } else {
        moveIntoPlace(destination, download)
      }
    } catch {
      try {
        fs.rmSync(destination, { force: true })
      } catch {
        // Best-effort cleanup of the unlaunched target file.
      }
    }
  }

  return restoreError
}

function combineRollbackError(current: string, originalError: unknown, restoreError: unknown): unknown {
  if (restoreError === null) {
    return originalError
  }

  return new AggregateError(
    [originalError, restoreError],
    `${String(originalError)}; rollback of ${current} also failed: ${String(restoreError)}`
  )
}

function isRelaunchChild(value: unknown): value is ChildProcess {
  return value !== null && typeof value === 'object' && typeof (value as ChildProcess).once === 'function'
}

export class RelaunchingAppImageUpdater extends electronUpdater.AppImageUpdater {
  // AppUpdater initializes this with its own session and proxy handling, but omits it from its .d.ts.
  declare protected readonly httpExecutor: ElectronHttpExecutor
  private readonly installedVersion: SemVer
  private lastRelaunchChild: ChildProcess | null = null
  private pendingRollback: RelaunchRollback | undefined

  constructor(
    private readonly relaunch: (
      target: string,
      env: NodeJS.ProcessEnv,
      rollback?: RelaunchRollback
    ) => ChildProcess | void,
    app?: AppAdapter
  ) {
    super(undefined, app)
    this.installedVersion = this.currentVersion
  }

  private setUpdaterVersion(version: SemVer): void {
    Object.defineProperty(this, 'currentVersion', {
      value: version,
      configurable: true,
      writable: true
    })
  }

  override async checkForUpdates(): Promise<UpdateCheckResult | null> {
    this.setUpdaterVersion(this.installedVersion)

    try {
      return await super.checkForUpdates()
    } finally {
      this.setUpdaterVersion(this.installedVersion)
    }
  }

  protected override async getUpdateInfoAndProvider(): Promise<UpdateInfoAndProvider> {
    this.setUpdaterVersion(this.installedVersion)
    const result: UpdateInfoAndProvider = await super.getUpdateInfoAndProvider()
    const floor: SemVer | null = sameBaseCanaryFloorVersion(this.installedVersion, result.info.version)

    if (floor) {
      // Bypass electron-updater's build-metadata-blind semver.eq() while keeping its
      // isUpdateSupported / isUserWithinRollout / allowDowngrade=false checks intact.
      this.setUpdaterVersion(floor)
    }

    return result
  }

  // Upstream's own delta reads a whole-file answer to the end for every changed block. downloadDelta replaces it,
  // so upstream is left only the full download.
  protected override doDownloadUpdate(options: DownloadUpdateOptions): Promise<DownloadExecutorResult> {
    return super.doDownloadUpdate({ ...options, disableDifferentialDownload: true })
  }

  protected override executeDownload(task: DownloadExecutorTask): Promise<DownloadExecutorResult> {
    return super.executeDownload({
      ...task,
      task: async (destination, ...args) => {
        if (!this.disableDifferentialDownload && (await this.downloadDelta(task, destination))) {
          fs.chmodSync(destination, 0o755)
        } else {
          await task.task(destination, ...args)
          await verifyDownload(destination, task.fileInfo.info.sha512)
        }
      }
    })
  }

  private async downloadDelta(task: DownloadExecutorTask, destination: string): Promise<boolean> {
    const { fileInfo, downloadUpdateOptions: options } = task
    const { cancellationToken } = options
    const oldFile: string | undefined = process.env.APPIMAGE

    if (!oldFile) {
      return false
    }

    try {
      const output = { file: destination, sha512: fileInfo.info.sha512 }

      await downloadRanges('Linux AppImage', this.httpExecutor, cancellationToken, this._logger, output, ranges =>
        new FileWithEmbeddedBlockMapDifferentialDownloader(fileInfo.info, ranges, {
          oldFile,
          newFile: destination,
          newUrl: fileInfo.url,
          logger: this._logger,
          requestHeaders: options.requestHeaders,
          cancellationToken,
          isUseMultipleRangeRequest: options.updateInfoAndProvider.provider.isUseMultipleRangeRequest,
          onProgress: progress => this.emit('download-progress', progress)
        }).download()
      )

      return true
    } catch (error) {
      if (cancellationToken.cancelled) {
        // Rejects with the CancellationError that makes AppUpdater emit 'update-cancelled', not 'error'.
        return cancellationToken.createPromise<boolean>(() => undefined)
      }

      this._logger.warn(`Cannot download the Linux delta, falling back to the full AppImage: ${error}`)

      return false
    }
  }

  /**
   * electron-updater's install, except that it unlinks the AppImage before moving the download in,
   * so a failed move left no Hermes to start. Here the old file goes only once the new one is in place.
   */
  protected override doInstall(options: InstallOptions): boolean {
    const current: string | undefined = process.env.APPIMAGE
    const download: string | null = this.installerPath

    if (!current || !path.isAbsolute(current) || current.includes('\0') || !download) {
      throw new Error(`Cannot install the update: APPIMAGE (${current}) or the download (${download}) is missing.`)
    }

    // Upstream's naming: a name without a version is the user's own, so the update keeps it, as it
    // keeps one that is already the download's (verbatim, so the unlink below can't hit the new file).
    const name: string = path.basename(current)
    const keep: boolean = path.basename(download) === name || !/\d+\.\d+\.\d+/.test(name)
    const destination: string = keep ? current : path.join(path.dirname(current), path.basename(download))
    const state: AppImageRollbackState = {
      current,
      destination,
      download,
      backup: path.join(path.dirname(current), `.${name}.hermes-rollback-${randomUUID()}`),
      movedIntoPlace: false,
      currentBackedUp: false
    }

    const commit = (): void => {
      if (state.currentBackedUp) {
        try {
          fs.rmSync(state.backup, { force: true })
        } catch {
          // The replacement already launched; do not roll back a running update on backup cleanup.
        }
      }

      if (destination !== current) {
        this.emit('appimage-filename-updated', destination)
      }
    }

    this.lastRelaunchChild = null
    this.pendingRollback = undefined

    try {
      if (destination === current) {
        state.currentBackedUp = linkOrCopyAppImage(current, state.backup)
        copyAppImageStatus(this.app.userDataPath, current, state.backup)
      }

      moveIntoPlace(download, destination, () => {
        state.movedIntoPlace = true
      })

      if (destination !== current) {
        fs.renameSync(current, state.backup)
        state.currentBackedUp = true
      }

      const env: NodeJS.ProcessEnv = { ...process.env, [APPIMAGE_IN_APP_UPDATE_ENV]: 'true' }

      if (options.isForceRunAfter) {
        this.pendingRollback = state.currentBackedUp
          ? {
              backup: state.backup,
              current,
              ...(path.resolve(destination) !== path.resolve(current) ? { removeOnRestore: destination } : {})
            }
          : undefined
        void this.spawnLog(destination, [], env)
      } else {
        execFileSync(destination, [], { env: { ...env, APPIMAGE_EXIT_AFTER_INSTALL: 'true' } })
      }

      const child = this.consumeRelaunchChild()

      if (child) {
        this.settleRelaunchChild(child, state)

        return true
      }
    } catch (error) {
      this.lastRelaunchChild = null
      this.pendingRollback = undefined
      throw combineRollbackError(current, error, rollbackAppImage(state))
    }

    commit()

    return true
  }

  private consumeRelaunchChild(): ChildProcess | null {
    const child = this.lastRelaunchChild
    this.lastRelaunchChild = null

    return child
  }

  private settleRelaunchChild(child: ChildProcess, state: AppImageRollbackState): void {
    if (typeof child.pid !== 'number' || child.pid <= 0) {
      child.once('error', () => undefined)
      throw new Error(`Failed to start relaunch helper for ${state.destination}.`)
    }

    // Keep the backup across `spawn`: the trampoline waits for Desktop to exit before exec'ing
    // the replacement AppImage, and restores the backup on exec failure; the new AppImage unlinks
    // the backup once it reaches launch-guard completion.
    let rolledBack = false
    const rollbackOnce = (reason: Error, skipIfBackupMissing: boolean): void => {
      if (rolledBack) {
        return
      }

      rolledBack = true
      let backupMissing = false

      if (skipIfBackupMissing && state.currentBackedUp) {
        try {
          backupMissing = !fs.lstatSync(state.backup, { throwIfNoEntry: false })
        } catch {
          backupMissing = false
        }
      }

      const restoreError = backupMissing ? null : rollbackAppImage(state)

      if (backupMissing) {
        removeAppImageRollbackMarker(state.backup)
      }
      const combined = combineRollbackError(state.current, reason, restoreError)
      this.emit('error', combined instanceof Error ? combined : new Error(String(combined)))
    }

    child.once('error', (spawnError: Error) => rollbackOnce(spawnError, false))
    child.once('exit', (code: number | null, signal: NodeJS.Signals | null) => {
      if ((code !== 0 || signal !== null) && !child.stdin?.writableEnded) {
        const detail = signal ? `signal ${signal}` : `code ${code}`
        rollbackOnce(new Error(`Relaunch helper for ${state.destination} exited before handoff (${detail}).`), true)
      }
    })
  }

  protected override spawnLog(command: string, _args?: string[], env?: NodeJS.ProcessEnv): Promise<boolean> {
    const rollback = this.pendingRollback
    this.pendingRollback = undefined
    const childEnv = env ?? process.env
    const child = rollback ? this.relaunch(command, childEnv, rollback) : this.relaunch(command, childEnv)
    this.lastRelaunchChild = isRelaunchChild(child) ? child : null

    return Promise.resolve(true)
  }
}

/** The feed electron-builder baked into app-update.yml, which the updater uses without an override. */
function bakedFeedUrl(resourcesPath: string): string | null {
  try {
    const config: unknown = load(fs.readFileSync(path.join(resourcesPath, 'app-update.yml'), 'utf8'))
    const url: unknown = config && typeof config === 'object' && 'url' in config ? config.url : null

    return typeof url === 'string' ? url : null
  } catch {
    return null
  }
}

export function createAppImageStrategy(
  deps: AppImageClientDeps,
  appImage: string,
  arch: string = process.arch,
  updater: InstanceType<typeof electronUpdater.AppImageUpdater> = new RelaunchingAppImageUpdater(
    (target, env, rollback) => relaunchUpdatedAppImage(target, env, undefined, rollback)
  )
): UpdaterStrategy {
  const feed = feedContract.linuxFeed(deps.channel, arch, deps.light)
  const override: string | null = deps.feedBaseUrl ? `${channelPublicBase(deps.feedBaseUrl)}/${feed.directory}/` : null
  const baked: string | null = bakedFeedUrl(process.resourcesPath)

  // A build made without the feed URL (local, or a fork without the R2 vars) has no app-update.yml. A feed override
  // doesn't make up for it: electron-updater still reads that file to place its download cache.
  if (!baked) {
    return new ExternalStrategy()
  }

  failStalledDownloads(updater)
  updater.autoDownload = false
  updater.autoInstallOnAppQuit = false
  updater.autoRunAppAfterInstall = true
  updater.channel = feed.channel
  updater.allowPrerelease = feed.allowPrerelease
  // Setting channel enables downgrades in electron-updater. This app never does.
  updater.allowDowngrade = false
  updater.on('error', error => deps.log(`AppImage updater: ${error.message}`))

  if (override) {
    // Cloudflare R2 rejects multipart Range headers with HTTP 400; disable multi-range so
    // electron-updater fetches individual blockmap ranges instead of falling back to full downloads.
    updater.setFeedURL({ provider: 'generic', url: override, channel: feed.channel, useMultipleRangeRequest: false })
  }

  const verifyStateCompat =
    deps.verifyStateCompat ??
    (async (files: readonly string[]) => {
      if (!deps.hermesHome) {
        return unverifiedStateCompat('HERMES_HOME is unavailable for AppImage saved-state compatibility check')
      }

      if (files.length !== 1) {
        return unverifiedStateCompat(`expected 1 downloaded AppImage file to inspect, got ${files.length}`)
      }

      const payload = resolveBundledPayloadSafely(
        deps.resourcesPath ?? process.resourcesPath,
        deps.installStamp === undefined ? INSTALL_STAMP : deps.installStamp
      )

      return checkAppImageArchiveStateCompat({
        archivePath: files[0],
        payload,
        hermesHome: deps.hermesHome
      })
    })

  // Light's image has no payload to unpack.
  const unpackDownload =
    deps.unpackDownload ??
    (deps.light ? undefined : (file: string) => stageDownloadedPayload(file, { log: deps.log }))

  return new AppImageStrategy({
    ...deps,
    unpackDownload,
    verifyStateCompat,
    updater,
    appImage,
    feedUrl: override ?? baked
  })
}
