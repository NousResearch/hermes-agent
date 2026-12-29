import fs from 'node:fs'
import path from 'node:path'

import type { App } from 'electron'
import type { AppUpdater } from 'electron-updater'

import {
  formatStateCompatBlockSummary,
  type StateCompatCheckResult,
  unverifiedStateCompat
} from '../state-compat-guard'

import type { MacBundleSwap } from './mac-bundle-swap'
import { applyPackagedHandoff } from './packaged-handoff'
import { consumePendingRelaunch, writePendingRelaunch } from './relaunch'

import type { UpdaterApplyResultWire, UpdaterStatusWire, UpdaterStrategy } from './index'

export interface MacStrategyDeps {
  updater: Pick<AppUpdater, 'checkForUpdates' | 'downloadUpdate' | 'quitAndInstall' | 'on' | 'removeListener'>
  channel: string
  /** Light (remote-only) builds carry no local agent payload or state.db. */
  light?: boolean
  expectedVersion?: string
  verifyDownload?: (files: string[]) => Promise<void>
  /** Fail-closed D7b saved-state compatibility check on downloaded bundled ZIP before teardown/install. */
  verifyStateCompat?: (files: readonly string[]) => Promise<StateCompatCheckResult>
  appVersion: string
  relaunchApp?: Pick<App, 'getPath'>
  /** Squirrel verifies the signed app before any backend is stopped. */
  prepareInstall: () => Promise<void>
  /** Null: Squirrel's own installer replaces the app after it quits. */
  prepareSwap?: () => Promise<MacBundleSwap | null>
  beforeInstall: () => Promise<void>
  onInstallFailure: () => Promise<void>
  emitProgress: (payload: { stage: string; message: string; percent: number | null }) => void
  /** The running Hermes.app; Squirrel must be able to replace it in place. */
  bundlePath?: string
  /** fs.accessSync stand-in for tests. */
  access?: (file: string, mode: number) => void
}

const READ_ONLY_LOCATION =
  'Hermes can not install updates while it runs from this location (its disk image, or a temporary copy macOS made). ' +
  'Quit Hermes, drag Hermes into the Applications folder in Finder (if it is already there, drag it out and back in), ' +
  'then open it and install the update again.'

/**
 * Squirrel.Mac can not replace a bundle on a read-only volume, and finds out only
 * after quitAndInstall: Hermes quit, nothing installed, and the next start offered
 * the same update. App Translocation (a quarantined app run from Downloads) and a
 * mounted disk image are both read-only. Returns the user-facing reason, or null.
 */
export function macReadOnlyBundleReason(
  bundlePath: string,
  access: (file: string, mode: number) => void = fs.accessSync
): null | string {
  if (bundlePath.includes('/AppTranslocation/')) {
    return READ_ONLY_LOCATION
  }

  try {
    access(path.dirname(bundlePath), fs.constants.W_OK)
  } catch (error) {
    // EACCES (a root-owned folder) is Squirrel's to handle: it asks for an admin password.
    if ((error as NodeJS.ErrnoException).code === 'EROFS') {
      return READ_ONLY_LOCATION
    }
  }

  return null
}

export class MacStrategy implements UpdaterStrategy {
  readonly mechanism = 'electron-updater' as const
  readonly canPrestage: boolean
  private applying = false
  private prepared: { version: string; files: string[]; nativePrepared: boolean } | null = null
  private preparing: Promise<{ version: string } | null> | null = null

  constructor(private readonly deps: MacStrategyDeps) {
    this.canPrestage = !deps.expectedVersion
  }

  preparedVersion(): string | undefined {
    return this.prepared?.version
  }

  async check(): Promise<UpdaterStatusWire> {
    if (this.applying) {
      throw new Error('An update is already in progress.')
    }

    return (await this.checkRelease()).status
  }

  async prepare(): Promise<{ version: string } | null> {
    if (this.applying || !this.canPrestage) {
      return null
    }

    if (this.preparing) {
      return this.preparing
    }

    const run = (async (): Promise<{ version: string } | null> => {
      const outcome = await this.prepareRelease(false)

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

  private async prepareRelease(
    emitProgress: boolean
  ): Promise<
    { kind: 'ready'; version: string; files: string[] } | { kind: 'up-to-date' } | { kind: 'read-only'; reason: string }
  > {
    const readOnly = this.deps.bundlePath ? macReadOnlyBundleReason(this.deps.bundlePath, this.deps.access) : null

    if (readOnly) {
      return { kind: 'read-only', reason: readOnly }
    }

    const { status, version } = await this.checkRelease()

    if (!status.updateAvailable) {
      this.prepared = null

      return { kind: 'up-to-date' }
    }

    if (this.prepared?.version !== version) {
      this.prepared = null
      const files = await this.deps.updater.downloadUpdate()
      await this.deps.verifyDownload?.(files)

      if (this.deps.light) {
        if (emitProgress) {
          this.deps.emitProgress({ stage: 'prepare', message: 'Verifying the signed macOS update.', percent: null })
        }

        await this.deps.prepareInstall()
        this.prepared = { version, files, nativePrepared: true }
      } else {
        // Defer nativeUpdater.checkForUpdates() until apply() after D7b passes so an incompatible
        // update is never handed to Squirrel.Mac for installation on ordinary app exit.
        this.prepared = { version, files, nativePrepared: false }
      }
    }

    return { kind: 'ready', version, files: this.prepared.files }
  }

  private async checkRelease(): Promise<{ status: UpdaterStatusWire; version: string }> {
    const result = await this.deps.updater.checkForUpdates()

    if (!result) {
      throw new Error('The macOS updater is not active for this app.')
    }

    if (this.deps.expectedVersion && result.updateInfo.version !== this.deps.expectedVersion) {
      throw new Error('Native macOS feed does not match the pinned channel version')
    }

    if (!result.isUpdateAvailable) {
      this.prepared = null
    }

    const preparedVersion =
      result.isUpdateAvailable && this.prepared?.version === result.updateInfo.version
        ? this.prepared.version
        : undefined

    return {
      version: result.updateInfo.version,
      status: {
        supported: true,
        mechanism: this.mechanism,
        prestageSupported: this.canPrestage,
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

  private async commitSwap(swap: MacBundleSwap | null | undefined): Promise<boolean> {
    try {
      return (await swap?.commit()) ?? false
    } catch (error) {
      // The staged copy may have been set aside. The next try has to stage the update again.
      this.prepared = null
      throw error
    }
  }

  async apply(): Promise<UpdaterApplyResultWire> {
    if (this.applying) {
      throw new Error('An update is already in progress.')
    }

    this.applying = true

    const progress = ({ percent }: { percent: number }): void => {
      this.deps.emitProgress({ stage: 'fetch', message: 'Downloading the Hermes update.', percent })
    }

    this.deps.updater.on('download-progress', progress)

    try {
      if (this.preparing) {
        this.deps.emitProgress({ stage: 'prepare', message: 'Verifying the signed macOS update.', percent: null })
        await this.preparing.catch(() => null)
      }

      return await applyPackagedHandoff(
        {
          teardown: this.deps.beforeInstall,
          restore: this.deps.onInstallFailure,
          emitProgress: this.deps.emitProgress
        },
        async (stop: () => Promise<void>): Promise<UpdaterApplyResultWire> => {
          const outcome = await this.prepareRelease(true)

          if (outcome.kind === 'read-only') {
            throw new Error(outcome.reason)
          }

          if (outcome.kind === 'up-to-date') {
            return { ok: true, mechanism: this.mechanism }
          }

          if (!this.deps.light) {
            this.deps.emitProgress({
              stage: 'prepare',
              message: 'Checking saved-state compatibility.',
              percent: null
            })

            let compat: StateCompatCheckResult

            try {
              compat = this.deps.verifyStateCompat
                ? await this.deps.verifyStateCompat(outcome.files)
                : unverifiedStateCompat('saved-state compatibility check is not configured')
            } catch (error) {
              compat = unverifiedStateCompat(
                `saved-state compatibility check failed: ${error instanceof Error ? error.message : String(error)}`
              )
            }

            if (!compat.ok) {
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
          }

          if (!this.prepared?.nativePrepared) {
            this.deps.emitProgress({ stage: 'prepare', message: 'Verifying the signed macOS update.', percent: null })

            try {
              await this.deps.prepareInstall()
            } catch (error) {
              this.prepared = null
              throw error
            }

            if (this.prepared?.version === outcome.version) {
              this.prepared.nativePrepared = true
            }
          }

          let swap: MacBundleSwap | null | undefined

          try {
            swap = await this.deps.prepareSwap?.()
          } catch (error) {
            // The staged copy is gone. The next try has to stage the update again.
            this.prepared = null
            throw error
          }

          await stop()

          const installed = await this.commitSwap(swap)

          this.deps.emitProgress({
            stage: 'restart',
            message: 'Restarting Hermes to install the update.',
            percent: 100
          })
          // Only a verified, explicit install counts. Background staging alone must never warn.
          const { relaunchApp, appVersion } = this.deps
          const marked = relaunchApp && writePendingRelaunch(relaunchApp, appVersion, undefined, outcome.version)

          try {
            this.deps.updater.quitAndInstall()
          } catch (error) {
            if (relaunchApp && marked) {
              consumePendingRelaunch(relaunchApp, appVersion)
            }

            if (installed) {
              throw new Error(`Hermes ${outcome.version} is installed. Quit and reopen Hermes to start using it.`, {
                cause: error
              })
            }

            throw error
          }

          return { ok: true, bundled: true, handedOff: true, mechanism: this.mechanism }
        }
      )
    } finally {
      this.deps.updater.removeListener('download-progress', progress)
      this.applying = false
    }
  }
}

export interface NativeMacUpdater {
  once(event: 'update-downloaded', listener: () => void): unknown
  once(event: 'update-not-available', listener: () => void): unknown
  once(event: 'error', listener: (error: Error) => void): unknown
  removeListener(event: 'update-downloaded', listener: () => void): unknown
  removeListener(event: 'update-not-available', listener: () => void): unknown
  removeListener(event: 'error', listener: (error: Error) => void): unknown
  checkForUpdates(): void
}

/**
 * Bundled macOS updates are large (~1 GiB) and Squirrel.Mac must stream the ZIP
 * over loopback, unpack the full bundle, and finish codesign/Gatekeeper checks.
 * Under CPU or disk load (for example local model inference) 2 minutes is too tight.
 */
export const MAC_VERIFY_TIMEOUT_MS = 600_000

/** Download completion alone does not mean Squirrel accepted the signature. */
export function prepareMacInstall(native: NativeMacUpdater, timeoutMs: number = MAC_VERIFY_TIMEOUT_MS): Promise<void> {
  return new Promise<void>((resolve: () => void, reject: (error: Error) => void): void => {
    const cleanup = (): void => {
      clearTimeout(timer)
      native.removeListener('error', failed)
      native.removeListener('update-downloaded', ready)
      native.removeListener('update-not-available', notAvailable)
    }

    const failed = (error: Error): void => {
      cleanup()
      reject(error)
    }

    const notAvailable = (): void => {
      failed(new Error('macOS updater reported no update available to verify.'))
    }

    const ready = (): void => {
      cleanup()
      resolve()
    }

    const timer = setTimeout((): void => failed(new Error('macOS update verification timed out.')), timeoutMs)
    native.once('error', failed)
    native.once('update-downloaded', ready)
    native.once('update-not-available', notAvailable)

    try {
      native.checkForUpdates()
    } catch (error) {
      failed(error as Error)
    }
  })
}
