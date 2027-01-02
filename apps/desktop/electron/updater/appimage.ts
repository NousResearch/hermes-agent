import fs from 'node:fs'
import path from 'node:path'

import type { App } from 'electron'
import type { AppUpdater, UpdateInfo } from 'electron-updater'

import {
  formatStateCompatBlockSummary,
  type StateCompatCheckResult,
  unverifiedStateCompat
} from '../state-compat-guard'

import { applyPackagedHandoff } from './packaged-handoff'
import { consumePendingRelaunch, writePendingRelaunch } from './relaunch'

import type { UpdaterApplyOptions, UpdaterApplyResultWire, UpdaterStatusWire, UpdaterStrategy } from './index'

export interface AppImageStrategyDeps {
  updater: Pick<AppUpdater, 'checkForUpdates' | 'downloadUpdate' | 'quitAndInstall' | 'on' | 'removeListener'>
  channel: string
  appVersion: string
  relaunchApp?: Pick<App, 'getPath'>
  /** The AppImage file this launch runs from, which the update replaces. */
  appImage: string
  /** The feed directory, to name the new AppImage when this one cannot be replaced. */
  feedUrl: string | null
  canReplace?: (appImage: string) => boolean
  /** Unpack the downloaded AppImage's payload ahead of the restart. Never rejects: its first launch can do it. */
  unpackDownload?: (file: string) => Promise<void>
  /** Light carries no agent and owns no saved state, so its update skips the saved-state check. */
  light?: boolean
  /** Fetch what must be in place before `version` is installed. Rejects to keep the running app. */
  prepareCompanion?: (version: string, onProgress: (percent: number) => void) => Promise<void>
  /** Fail-closed D7b saved-state compatibility check on the downloaded AppImage before teardown/swap. */
  verifyStateCompat?: (files: readonly string[]) => Promise<StateCompatCheckResult>
  beforeInstall: () => Promise<void>
  onInstallFailure: () => Promise<void>
  emitProgress: (payload: { stage: string; message: string; percent: number | null }) => void
}

/** The install renames the new AppImage into this one's folder, so the folder must be writable. */
export function appImageReplaceable(appImage: string): boolean {
  try {
    fs.accessSync(path.dirname(appImage), fs.constants.W_OK | fs.constants.X_OK)

    return true
  } catch {
    return false
  }
}

export function appImageDownloadUrl(info: UpdateInfo, feedUrl: string | null): string | null {
  const file = info.files?.find(entry => entry.url.endsWith('.AppImage'))

  if (!file || !feedUrl) {
    return null
  }

  try {
    return new URL(file.url, feedUrl).href
  } catch {
    return null
  }
}

export class AppImageStrategy implements UpdaterStrategy {
  readonly mechanism = 'electron-updater' as const
  readonly canPrestage = true
  private applying = false
  private prepared: { version: string; files: string[] } | null = null
  private preparing: Promise<{ version: string } | null> | null = null
  /** Step of the running preparation, sent to the current `apply()` even when it joined a background one. */
  private step: 'fetch' | 'prepare' = 'fetch'
  private onStep: UpdaterApplyOptions['onStep']

  constructor(private readonly deps: AppImageStrategyDeps) {}

  preparedVersion(): string | undefined {
    return this.prepared?.version
  }

  async check(): Promise<UpdaterStatusWire> {
    if (this.applying) {
      throw new Error('An update is already in progress.')
    }

    const { status } = await this.checkRelease()

    return status
  }

  async prepare(): Promise<{ version: string } | null> {
    if (this.applying) {
      return null
    }

    if (this.preparing) {
      return this.preparing
    }

    this.step = 'fetch'

    const run = (async (): Promise<{ version: string } | null> => {
      const outcome = await this.prepareRelease()

      return outcome.kind === 'ready' ? { version: outcome.version } : null
    })()

    this.preparing = run

    try {
      return await run
    } finally {
      if (this.preparing === run) {
        this.preparing = null
      }
    }
  }

  private async prepareRelease(): Promise<
    | { kind: 'ready'; version: string; files: string[] }
    | { kind: 'up-to-date' }
    | { kind: 'not-replaceable'; info: UpdateInfo }
  > {
    const { info, status } = await this.checkRelease()

    if (!status.updateAvailable) {
      this.prepared = null

      return { kind: 'up-to-date' }
    }

    if (!(this.deps.canReplace ?? appImageReplaceable)(this.deps.appImage)) {
      return { kind: 'not-replaceable', info }
    }

    if (this.prepared?.version !== info.version) {
      this.prepared = null
      this.enter('fetch')
      const files = await this.deps.updater.downloadUpdate()
      this.enter('prepare')

      if (files.length === 1 && this.deps.unpackDownload) {
        if (this.applying) {
          this.deps.emitProgress({ stage: 'prepare', message: 'Unpacking the update.', percent: null })
        }

        await this.deps.unpackDownload(files[0])
      }

      this.prepared = { version: info.version, files }
    }

    return { kind: 'ready', version: info.version, files: this.prepared.files }
  }

  private enter(step: 'fetch' | 'prepare'): void {
    this.step = step
    this.onStep?.(step)
  }

  private async checkRelease(): Promise<{ status: UpdaterStatusWire; info: UpdateInfo }> {
    const result = await this.deps.updater.checkForUpdates()

    if (!result) {
      throw new Error('The AppImage updater is not active for this app.')
    }

    if (!result.isUpdateAvailable) {
      this.prepared = null
    }

    const preparedVersion =
      result.isUpdateAvailable && this.prepared?.version === result.updateInfo.version ? this.prepared.version : undefined

    return {
      info: result.updateInfo,
      status: {
        supported: true,
        mechanism: this.mechanism,
        prestageSupported: true,
        preparedVersion,
        prestageStatus: preparedVersion ? 'ready' : undefined,
        currentVersion: this.deps.appVersion,
        channel: this.deps.channel,
        latestTag: `v${result.updateInfo.version}`,
        updateAvailable: result.isUpdateAvailable,
        fetchedAt: Date.now()
      }
    }
  }

  async apply(opts?: UpdaterApplyOptions): Promise<UpdaterApplyResultWire> {
    if (this.applying) {
      throw new Error('An update is already in progress.')
    }

    this.applying = true
    this.onStep = opts?.onStep

    const progress = ({ percent }: { percent: number }): void => {
      this.deps.emitProgress({ stage: 'fetch', message: 'Downloading the Hermes update.', percent })
    }

    this.deps.updater.on('download-progress', progress)

    try {
      if (this.preparing) {
        this.deps.emitProgress({ stage: 'prepare', message: 'Preparing the update.', percent: null })
        this.onStep?.(this.step)
        await this.preparing.catch(() => null)
      }

      return await applyPackagedHandoff(
        {
          teardown: this.deps.beforeInstall,
          restore: this.deps.onInstallFailure,
          onStep: opts?.onStep,
          emitProgress: this.deps.emitProgress
        },
        async (stop: () => Promise<void>): Promise<UpdaterApplyResultWire> => {
          const outcome = await this.prepareRelease()

          if (outcome.kind === 'up-to-date') {
            // Without updateAvailable: false the app announces a new version on restart.
            return { ok: true, updateAvailable: false, mechanism: this.mechanism }
          }

          if (outcome.kind === 'not-replaceable') {
            return this.notReplaceable(outcome.info)
          }

          await this.deps.prepareCompanion?.(outcome.version, percent =>
            this.deps.emitProgress({ stage: 'fetch', message: 'Downloading the Hermes update for this computer.', percent })
          )

          const compat = this.deps.light ? null : await this.checkStateCompat(outcome.files)

          if (compat && !compat.ok) {
            if (
              compat.stopClass === 'state_compat_unverified' &&
              outcome.files.length > 0 &&
              outcome.files.some(file => !fs.existsSync(file))
            ) {
              this.prepared = null
            }

            return {
              ok: false,
              mechanism: this.mechanism,
              error: compat.stopClass,
              stopClass: compat.stopClass,
              message: formatStateCompatBlockSummary(compat)
            }
          }

          await stop()
          this.deps.emitProgress({
            stage: 'restart',
            message: 'Restarting Hermes to install the update.',
            percent: 100
          })
          // Tells the old AppImage, opened again after a crash, which version it was; a working new one clears it.
          const { relaunchApp, appVersion } = this.deps
          const marked = relaunchApp && writePendingRelaunch(relaunchApp, appVersion, undefined, outcome.version)

          try {
            this.install()
          } catch (error) {
            if (relaunchApp && marked) {
              consumePendingRelaunch(relaunchApp, appVersion)
            }

            throw error
          }

          return { ok: true, bundled: true, handedOff: true, mechanism: this.mechanism }
        }
      )
    } finally {
      this.deps.updater.removeListener('download-progress', progress)
      this.onStep = undefined
      this.applying = false
    }
  }

  private async checkStateCompat(files: readonly string[]): Promise<StateCompatCheckResult> {
    this.deps.emitProgress({ stage: 'prepare', message: 'Checking saved-state compatibility.', percent: null })

    try {
      return this.deps.verifyStateCompat
        ? await this.deps.verifyStateCompat(files)
        : unverifiedStateCompat('saved-state compatibility check is not configured')
    } catch (error) {
      return unverifiedStateCompat(
        `saved-state compatibility check failed: ${error instanceof Error ? error.message : String(error)}`
      )
    }
  }

  /** quitAndInstall reports a failed replacement only as an 'error' event, and then does not quit. */
  private install(): void {
    let failure: Error | undefined

    const failed = (error: Error): void => {
      failure ??= error
    }

    this.deps.updater.on('error', failed)

    try {
      this.deps.updater.quitAndInstall()
    } catch (error) {
      this.prepared = null
      throw error
    } finally {
      this.deps.updater.removeListener('error', failed)
    }

    if (failure) {
      this.prepared = null
      throw failure
    }
  }

  private notReplaceable(info: UpdateInfo): UpdaterApplyResultWire {
    const folder = path.dirname(this.deps.appImage)
    const downloadUrl = appImageDownloadUrl(info, this.deps.feedUrl)
    const download = downloadUrl ? `Download it from ${downloadUrl}` : 'Download the new AppImage'

    return {
      ok: false,
      mechanism: this.mechanism,
      error: 'appimage-not-writable',
      message:
        `Hermes ${info.version} can't be installed here because ${folder} is not writable. ` +
        `${download} and replace ${this.deps.appImage} with it, or move the AppImage to a folder you own ` +
        'and update again.',
      downloadUrl
    }
  }
}
