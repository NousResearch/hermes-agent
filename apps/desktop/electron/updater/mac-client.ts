import { existsSync } from 'node:fs'
import path from 'node:path'

import { autoUpdater as nativeUpdater } from 'electron'
import electronUpdater, { type ResolvedUpdateFileInfo, type UpdateCheckResult } from 'electron-updater'
import type { AppAdapter } from 'electron-updater/out/AppAdapter'
import type {
  DownloadExecutorResult,
  DownloadExecutorTask,
  DownloadUpdateOptions,
  UpdateInfoAndProvider
} from 'electron-updater/out/AppUpdater'
import { GenericDifferentialDownloader } from 'electron-updater/out/differentialDownloader/GenericDifferentialDownloader'
import type { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'
import { compare, SemVer } from 'semver'

import feedContract from '../../update-feed.cjs'
import { INSTALL_STAMP } from '../install-stamp'
import {
  checkMacZipArchiveStateCompat,
  resolveBundledPayloadSafely,
  type StateCompatStamp,
  unverifiedStateCompat
} from '../state-compat-guard'

import { isNewerSameBaseCanary, sameBaseCanaryFloorVersion } from './canary-version'
import type { ChannelTarget } from './channel'
import { verifyChannelDownload } from './channel-native'
import { channelPublicBase } from './channel-protocol'
import { failStalledDownloads } from './download-stall'
import { MacStrategy, type MacStrategyDeps, prepareMacInstall } from './mac'
import { previousMacBlockMap, stageMacBlockMap } from './mac-blockmap'
import { downloadRanges, verifyDownload } from './range-executor'

export class CanaryAwareMacUpdater extends electronUpdater.MacUpdater {
  // AppUpdater initializes this with its own session and proxy handling, but omits it from its .d.ts.
  declare protected readonly httpExecutor: ElectronHttpExecutor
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

  protected override executeDownload(task: DownloadExecutorTask): Promise<DownloadExecutorResult> {
    const options = task.downloadUpdateOptions

    return super.executeDownload({
      ...task,
      task: async (destination, ...args) => {
        await task.task(destination, ...args)
        await verifyDownload(destination, task.fileInfo.info.sha512)
        const cache = this.downloadedUpdateHelper

        // A DMG install has no ZIP, so MacUpdater skips differentialDownloadInstaller entirely.
        // Seed the map before its done callback copies the first verified ZIP into the cache.
        if (cache && !options.disableDifferentialDownload && !existsSync(path.join(cache.cacheDir, 'update.zip'))) {
          try {
            await stageMacBlockMap(task.fileInfo, cache.cacheDirForPendingUpdate, this.httpExecutor, options)
          } catch (error) {
            if (options.cancellationToken.cancelled) {
              throw error
            }

            this._logger.warn(`Cannot cache the macOS blockmap: ${error}`)
          }
        }
      }
    })
  }

  protected override async differentialDownloadInstaller(
    file: ResolvedUpdateFileInfo,
    options: DownloadUpdateOptions,
    installerPath: string,
    provider: UpdateInfoAndProvider['provider'],
    oldInstallerFileName: string
  ): Promise<boolean> {
    const cache = this.downloadedUpdateHelper

    if (!cache || !file.info.sha512 || !file.info.size) {
      return true
    }

    try {
      const oldFile = path.join(cache.cacheDir, oldInstallerFileName)
      const next = await stageMacBlockMap(file, cache.cacheDirForPendingUpdate, this.httpExecutor, options)
      const previous = await previousMacBlockMap(
        file.url,
        oldFile,
        this.app.version,
        this.previousBlockmapBaseUrlOverride,
        this.httpExecutor,
        options
      )

      const output = { file: installerPath, sha512: file.info.sha512 }
      const token = options.cancellationToken

      await downloadRanges('macOS ZIP', this.httpExecutor, token, this._logger, output, async ranges => {
        // Keep the upstream planner, multipart transfer and end-to-end SHA-512 verification.
        const downloader = new GenericDifferentialDownloader(file.info, ranges, {
          oldFile,
          newFile: installerPath,
          newUrl: file.url,
          logger: this._logger,
          requestHeaders: options.requestHeaders,
          cancellationToken: options.cancellationToken,
          isUseMultipleRangeRequest: provider.isUseMultipleRangeRequest,
          onProgress: progress => this.emit('download-progress', progress)
        })

        await downloader.download(previous, next)
      })

      return false
    } catch (error) {
      if (options.cancellationToken.cancelled) {
        // Rejects with the CancellationError that makes AppUpdater emit 'update-cancelled', not 'error'.
        return options.cancellationToken.createPromise<boolean>(() => undefined)
      }

      this._logger.warn(`Cannot download the macOS delta, falling back to the full ZIP: ${error}`)

      return true
    }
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
    const installedVersion = deps.appVersion
    const supportsUpdate = updater.isUpdateSupported.bind(updater)

    // The validated channel sequence may authorize a reinstall at equal SemVer,
    // so keep the neutral comparison base. Preserve the real package version as
    // an independent floor: admitted, correctly signed stale bytes are never an
    // installable update. Canaries of one base compare equal, so their stamps decide.
    updater.isUpdateSupported = async updateInfo =>
      compare(updateInfo.version, installedVersion) >= 0 &&
      !isNewerSameBaseCanary(updateInfo.version, installedVersion) &&
      (await supportsUpdate(updateInfo))
    Object.defineProperty(updater, 'currentVersion', {
      value: new SemVer('0.0.0'),
      configurable: true,
      writable: true
    })
  }

  failStalledDownloads(updater)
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
