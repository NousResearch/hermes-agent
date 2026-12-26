import path from 'node:path'

import { autoUpdater as nativeUpdater } from 'electron'
import electronUpdater, { type UpdateCheckResult, type UpdateInfo } from 'electron-updater'
import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import type {
  DownloadExecutorResult,
  DownloadExecutorTask,
  DownloadUpdateOptions,
  UpdateInfoAndProvider
} from 'electron-updater/out/AppUpdater'
import type { Provider } from 'electron-updater/out/providers/Provider'
import type { ResolvedUpdateFileInfo } from 'electron-updater/out/types'
import { SemVer } from 'semver'

import feedContract from '../../update-feed.cjs'
import { INSTALL_STAMP } from '../install-stamp'
import {
  checkMacZipArchiveStateCompat,
  resolveBundledPayloadSafely,
  type StateCompatStamp,
  unverifiedStateCompat
} from '../state-compat-guard'

import { sameBaseCanaryFloorVersion } from './canary-version'
import type { ChannelTarget } from './channel'
import { verifyChannelDownload } from './channel-native'
import { channelPublicBase } from './channel-protocol'
import { MacStrategy, type MacStrategyDeps, prepareMacInstall } from './mac'
import { cachePendingBlockMap, type RangeHttpExecutor, runMacDifferentialDownload } from './mac-differential'

export class CanaryAwareMacUpdater extends electronUpdater.MacUpdater {
  private activeCheckBaseline: SemVer | null = null

  constructor(app?: AppAdapter) {
    super(undefined, app)
  }

  private setUpdaterVersion(version: SemVer): void {
    Object.defineProperty(this, 'currentVersion', {
      value: version,
      configurable: true,
      writable: true
    })
  }

  override async checkForUpdates(): Promise<UpdateCheckResult | null> {
    if (this.activeCheckBaseline !== null) {
      return super.checkForUpdates()
    }

    const baseline: SemVer = this.currentVersion
    this.activeCheckBaseline = baseline

    try {
      return await super.checkForUpdates()
    } finally {
      this.setUpdaterVersion(baseline)
      this.activeCheckBaseline = null
    }
  }

  protected override async getUpdateInfoAndProvider(): Promise<UpdateInfoAndProvider> {
    const baseline: SemVer = this.activeCheckBaseline ?? this.currentVersion
    this.setUpdaterVersion(baseline)
    const result: UpdateInfoAndProvider = await super.getUpdateInfoAndProvider()
    const floor: SemVer | null = sameBaseCanaryFloorVersion(baseline, result.info.version)

    if (floor) {
      // Bypass electron-updater's build-metadata-blind semver.eq() while keeping its
      // isUpdateSupported / isUserWithinRollout / allowDowngrade=false checks intact.
      this.setUpdaterVersion(floor)
    }

    return result
  }

  private rangeHttpExecutor(): RangeHttpExecutor {
    return (this as unknown as { httpExecutor: RangeHttpExecutor }).httpExecutor
  }

  protected override executeDownload(taskOptions: DownloadExecutorTask): Promise<DownloadExecutorResult> {
    const wrappedTask: DownloadExecutorTask['task'] = async (
      destinationFile,
      downloadOptions,
      packageFile,
      removeTempDirIfAny
    ) => {
      await taskOptions.task(destinationFile, downloadOptions, packageFile, removeTempDirIfAny)

      if (!taskOptions.downloadUpdateOptions.disableDifferentialDownload && this.downloadedUpdateHelper) {
        await cachePendingBlockMap({
          zipUrl: taskOptions.fileInfo.url,
          expectedSize: taskOptions.fileInfo.info.size,
          pendingCacheDir: this.downloadedUpdateHelper.cacheDirForPendingUpdate,
          headers: taskOptions.downloadUpdateOptions.requestHeaders,
          cancellationToken: taskOptions.downloadUpdateOptions.cancellationToken,
          httpExecutor: this.rangeHttpExecutor(),
          logger: this._logger
        })
      }
    }

    return super.executeDownload({ ...taskOptions, task: wrappedTask })
  }

  protected override async differentialDownloadInstaller(
    fileInfo: ResolvedUpdateFileInfo,
    downloadUpdateOptions: DownloadUpdateOptions,
    installerPath: string,
    provider: Provider<UpdateInfo>,
    oldInstallerFileName: string
  ): Promise<boolean> {
    const testOnly = (this as unknown as { _testOnlyOptions?: { isUseDifferentialDownload?: boolean } | null })
      ._testOnlyOptions

    if ((testOnly != null && !testOnly.isUseDifferentialDownload) || !this.downloadedUpdateHelper) {
      return true
    }

    return runMacDifferentialDownload({
      fileInfo,
      downloadUpdateOptions,
      installerPath,
      oldFilePath: path.join(this.downloadedUpdateHelper.cacheDir, oldInstallerFileName),
      cacheDir: this.downloadedUpdateHelper.cacheDir,
      pendingCacheDir: this.downloadedUpdateHelper.cacheDirForPendingUpdate,
      appVersion: this.app.version,
      previousBlockmapBaseUrlOverride: this.previousBlockmapBaseUrlOverride,
      isUseMultipleRangeRequest: provider.isUseMultipleRangeRequest,
      httpExecutor: this.rangeHttpExecutor(),
      logger: this._logger,
      onProgress: this.listenerCount('download-progress') > 0 ? info => this.emit('download-progress', info) : undefined
    })
  }
}

export interface MacClientDeps extends Omit<MacStrategyDeps, 'updater' | 'prepareInstall'> {
  light: boolean
  feedBaseUrl: string
  /** Target `HERMES_HOME` checked before installing a bundled macOS ZIP (fails closed if missing). */
  hermesHome?: string
  /** Override for `process.resourcesPath` when resolving the running payload (tests). */
  resourcesPath?: string
  /** Override for baked `INSTALL_STAMP` when resolving the running payload (tests). */
  installStamp?: StateCompatStamp
  /** Exact per-build metadata, not a moving channel directory. */
  feed?: { url: string; channel: string }
  log: (message: string) => void
}

export function createChannelMacStrategy(
  deps: MacClientDeps,
  target: ChannelTarget,
  updater?: InstanceType<typeof electronUpdater.MacUpdater>
): MacStrategy {
  if (target.package.platform !== 'darwin') {
    throw new Error('Expected macOS channel target')
  }

  return createMacStrategy(
    {
      ...deps,
      channel: target.channel.name,
      feedBaseUrl: target.manifest.request.publicBase,
      feed: { url: target.feedUrl, channel: target.package.feed.channel },
      expectedVersion: target.package.version,
      verifyDownload: (files: string[]): Promise<void> => verifyChannelDownload(files, target.package.artifact)
    },
    updater
  )
}

export function createMacStrategy(
  deps: MacClientDeps,
  updater: InstanceType<typeof electronUpdater.MacUpdater> = new CanaryAwareMacUpdater()
): MacStrategy {
  const legacy = feedContract.darwinFeed(deps.channel, deps.light)
  const channel = deps.feed?.channel ?? legacy.channel

  if (deps.feed) {
    // The validated channel sequence, not SemVer precedence, decides whether a
    // pinned build is newer. Build metadata is intentionally precedence-neutral.
    Object.defineProperty(updater, 'currentVersion', {
      value: new SemVer('0.0.0'),
      configurable: true,
      writable: true
    })
  }

  updater.autoDownload = false
  updater.autoInstallOnAppQuit = false
  updater.autoRunAppAfterInstall = true
  updater.channel = channel
  updater.allowPrerelease = deps.feed ? Boolean(deps.expectedVersion?.includes('-')) : legacy.allowPrerelease
  // Setting channel enables downgrades in electron-updater. This app never does.
  updater.allowDowngrade = false
  updater.on('error', error => deps.log(`macOS updater: ${error.message}`))

  if (deps.feed) {
    const base = channelPublicBase(deps.feedBaseUrl)
    const url = new URL(channelPublicBase(deps.feed.url))

    if (!deps.feed.url.startsWith(`${base}/`) || url.origin !== new URL(base).origin) {
      throw new Error('Native feed authority mismatch')
    }

    if (!/^[a-z][a-z0-9-]*$/.test(channel) || !url.pathname.endsWith(`/${channel}-mac.yml`)) {
      throw new Error('Invalid macOS feed descriptor')
    }

    updater.setFeedURL({ provider: 'generic', url: new URL('./', url).href, channel })
  } else if (deps.feedBaseUrl) {
    const base = channelPublicBase(deps.feedBaseUrl)
    updater.setFeedURL({ provider: 'generic', url: `${base}/${legacy.directory}/`, channel })
  }

  const verifyStateCompat =
    deps.verifyStateCompat ??
    (deps.light
      ? undefined
      : async (files: readonly string[]) => {
          if (!deps.hermesHome) {
            return unverifiedStateCompat('HERMES_HOME is unavailable for macOS saved-state compatibility check')
          }

          if (files.length !== 1) {
            return unverifiedStateCompat(`expected 1 downloaded macOS update archive to inspect, got ${files.length}`)
          }

          const payload = resolveBundledPayloadSafely(
            deps.resourcesPath ?? process.resourcesPath,
            deps.installStamp === undefined ? INSTALL_STAMP : deps.installStamp
          )

          return checkMacZipArchiveStateCompat({
            archivePath: files[0],
            payload,
            hermesHome: deps.hermesHome
          })
        })

  return new MacStrategy({
    ...deps,
    verifyStateCompat,
    updater,
    // .../Hermes.app/Contents/MacOS/Hermes -> .../Hermes.app
    bundlePath: path.resolve(process.execPath, '..', '..', '..'),
    prepareInstall: () => prepareMacInstall(nativeUpdater)
  })
}
