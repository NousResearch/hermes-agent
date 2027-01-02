// updater/app-installer.ts — the win32 out-of-store MSIX strategy.
//
// The OS App Installer owns the apply. The package was installed from an
// .appinstaller, which registered the feed URI as the package's update source;
// the OS checks it and swaps the package wholesale. The app's only jobs:
//   check()  ask the OS whether an update is available, surfacing UNKNOWN
//            honestly;
//   apply()  stage the descriptor, tear down, open it, and quit with
//            a pending-relaunch marker so Hermes comes back by itself.
//
// Pure-injectable: the impure pieces (package check, shell, quit, relaunch
// marker) are injected, so vitest covers the arm without a payload.

import {
  type AppInstallerCheck,
  parseCheckOutput,
  type PayloadPythonRunner,
  win32AppInstallerFeedPath
} from '../app-updater'

import type { ChannelTarget } from './channel'
import { channelPublicBase } from './channel-protocol'
import type { StagedMsixResult, StageMsixProgress } from './msix-stage'
import { applyPackagedHandoff } from './packaged-handoff'
import type { RelaunchRegistration } from './relaunch'
import { runningWorkRefusal } from './running-work'

import type { UpdaterApplyOptions, UpdaterApplyResultWire, UpdaterStatusWire } from './index'

export interface StagedMsixHandoff {
  stagedPackageFullName?: string
  fallbackInstallerFile?: string
}

export interface AppInstallerStrategyDeps {
  /** Whether the installed package has an update, and the feed Windows registered for it. */
  checkPackage: () => Promise<AppInstallerCheck>
  /** Channel + variant from the baked install stamp. */
  channel: string
  /** Verification must bind descriptor, artifact digest, native identity and signer. */
  feed?: { url: string; version: string; verifyPrepared: (file: string) => Promise<void> }
  light: boolean
  /** The App Installer feed base URL; empty when nothing configured it. */
  feedBaseUrl: string
  installer: { prepare: (url: string) => Promise<string>; open: (file: string) => Promise<string> }
  /** Optional descriptor reader that extracts MainBundle/MainPackage Version so pre-staged MSIX invalidates on newer releases. */
  readDescriptorVersion?: (descriptorFile: string) => Promise<string | null>
  /** Optional best-effort resolver mapping the 4-part Windows quad to a release tag for display/notes. */
  resolveReleaseTag?: (windowsVersion: string) => Promise<string | null>
  /**
   * Optional pre-stop MSIX stager (`StagePackageByUriAsync`; the relaunch waiter registers the expected full name).
   * Runs while Hermes and its bundled backend stay live; returning `null` falls back to App Installer UI.
   */
  stagePackage?: (
    descriptorFile: string,
    descriptorUrl: string,
    onProgress: (progress: StageMsixProgress) => void
  ) => Promise<StagedMsixResult | null>
  /** Fetch what must be in place before the package in `descriptorFile` is installed. Rejects to keep the running app. */
  prepareCompanion?: (descriptorFile: string, onProgress: (percent: number) => void) => Promise<void>
  /** What the gateways running from this package are doing; Windows waits for them to exit. */
  activeWork?: () => Promise<readonly unknown[]>
  /** Graceful backend teardown before the package swap. */
  teardownBundledBackend: () => void | Promise<void>
  restoreBundledBackend: () => Promise<void>
  /** Progress emitter for the updates overlay. */
  emitUpdateProgress: (payload: { stage: string; message: string; percent: number | null }) => void
  /** App version label for the status wire. */
  appVersion: string
  /** Quit the app (after handing the swap to the OS). */
  quit: () => void
  /** Retain marker and waiter ownership until the OS accepts the handoff. */
  registerPendingRelaunch: (fromVersion: string, handoff?: StagedMsixHandoff) => Promise<RelaunchRegistration>
}

export interface CheckOutcome {
  status: UpdaterStatusWire
}

/**
 * Ask the OS whether an App Installer update is available. `available: null`
 * (checker unavailable) is surfaced as an honest unknown on the wire —
 * NEVER as "no update".
 */
export function appInstallerCheckToStatus(check: AppInstallerCheck, appVersion: string): UpdaterStatusWire {
  return {
    supported: true,
    mechanism: 'app-installer',
    currentVersion: appVersion,
    updateAvailable: check.available ?? undefined,
    // null = unknown (checker unavailable) — surface honestly, never "no update".
    error: check.available === null ? check.error || 'update check unavailable' : undefined,
    fetchedAt: Date.now()
  }
}

export function createChannelAppInstallerStrategy(
  deps: AppInstallerStrategyDeps,
  target: ChannelTarget,
  verifyPrepared: (file: string, target: ChannelTarget) => Promise<void>
): AppInstallerStrategy {
  if (target.package.platform !== 'win32') {
    throw new Error('Expected Windows channel target')
  }

  return new AppInstallerStrategy({
    ...deps,
    channel: target.channel.name,
    feedBaseUrl: target.manifest.request.publicBase,
    feed: {
      url: target.feedUrl,
      version: target.package.version,
      verifyPrepared: (file: string): Promise<void> => verifyPrepared(file, target)
    }
  })
}

interface PreparedMsix {
  version: string
  stagedFullName: string
  descriptorFile: string
}

/** apply() is called right after asking what is running. After longer than this, ask again even without a download. */
const WORK_ANSWER_HOLDS_MS = 2_000

export class AppInstallerStrategy {
  readonly mechanism = 'app-installer' as const
  readonly canPrestage: boolean
  private prepared: PreparedMsix | null = null
  private preparing: Promise<{ version: string } | null> | null = null
  private descriptorChain: Promise<void> = Promise.resolve()

  constructor(private readonly deps: AppInstallerStrategyDeps) {
    this.canPrestage = Boolean(deps.stagePackage && !deps.feed)
  }

  preparedVersion(): string | undefined {
    return this.prepared?.version
  }

  async activeWork(): Promise<readonly unknown[]> {
    return (await this.deps.activeWork?.()) ?? []
  }

  private async resolveAppInstallerUrl(): Promise<string | null> {
    const feedBaseUrl = this.deps.feedBaseUrl
    const feed = this.deps.feed
    let sourceUri: string | undefined = feed?.url

    if (sourceUri) {
      channelPublicBase(sourceUri)
      const base = channelPublicBase(feedBaseUrl)

      if (!sourceUri.startsWith(`${base}/`) || new URL(sourceUri).origin !== new URL(base).origin) {
        throw new Error('Native feed authority mismatch')
      }
    }

    if (!feedBaseUrl && !sourceUri) {
      sourceUri = (await this.deps.checkPackage()).sourceUri

      if (sourceUri) {
        channelPublicBase(sourceUri)
      }
    }

    if (!feedBaseUrl && !sourceUri) {
      return null
    }

    return (
      sourceUri ||
      `${feedBaseUrl.replace(/\/+$/, '')}/${win32AppInstallerFeedPath(this.deps.channel, this.deps.light)}${this.deps.channel}.appinstaller`
    )
  }

  private serializeDescriptor<T>(task: () => Promise<T>): Promise<T> {
    const run = this.descriptorChain.then(task, task)
    this.descriptorChain = run.then(
      () => undefined,
      () => undefined
    )

    return run
  }

  private readLiveFeed(appinstallerUrl: string): Promise<{ file: string; version: string | null }> {
    return this.serializeDescriptor(async () => {
      const file = await this.deps.installer.prepare(appinstallerUrl)

      const version = this.deps.readDescriptorVersion
        ? await this.deps.readDescriptorVersion(file).catch((): null => null)
        : null

      return { file, version: version?.trim() || null }
    })
  }

  async check(): Promise<UpdaterStatusWire> {
    if (this.deps.feed) {
      return {
        supported: true,
        mechanism: this.mechanism,
        channel: this.deps.channel,
        prestageSupported: false,
        currentVersion: this.deps.appVersion,
        updateAvailable: newerWindowsVersion(this.deps.feed.version, this.deps.appVersion),
        fetchedAt: Date.now()
      }
    }

    const check = await this.deps.checkPackage()

    if (check.available === false) {
      this.prepared = null
    }

    let liveVersion: string | undefined

    if (check.available && this.canPrestage && this.deps.readDescriptorVersion) {
      const appinstallerUrl = await this.resolveAppInstallerUrl().catch((): null => null)

      if (appinstallerUrl) {
        const live = await this.readLiveFeed(appinstallerUrl).catch((): null => null)

        if (live?.version) {
          liveVersion = live.version

          if (this.prepared && this.prepared.version !== liveVersion) {
            this.prepared = null
          }
        }
      }
    }

    const releaseTag =
      check.available && liveVersion ? await this.deps.resolveReleaseTag?.(liveVersion).catch((): null => null) : null

    const status = appInstallerCheckToStatus(check, this.deps.appVersion)

    const preparedVersion =
      check.available && this.prepared && (!liveVersion || this.prepared.version === liveVersion)
        ? this.prepared.version
        : undefined

    return {
      ...status,
      channel: this.deps.channel,
      latestTag: liveVersion ?? status.latestTag,
      ...(releaseTag ? { releaseTag } : {}),
      prestageSupported: this.canPrestage,
      preparedVersion,
      prestageStatus: preparedVersion ? 'ready' : undefined
    }
  }

  async prepare(): Promise<{ version: string } | null> {
    if (!this.canPrestage || !this.deps.stagePackage) {
      return null
    }

    if (this.preparing) {
      return this.preparing
    }

    const stagePackage = this.deps.stagePackage

    const run = (async (): Promise<{ version: string } | null> => {
      const appinstallerUrl = await this.resolveAppInstallerUrl()

      if (!appinstallerUrl) {
        return null
      }

      if (this.prepared && !this.deps.readDescriptorVersion) {
        return { version: this.prepared.version }
      }

      const { file, version: liveVersion } = await this.readLiveFeed(appinstallerUrl)

      if (this.prepared && (!liveVersion || this.prepared.version === liveVersion)) {
        return { version: this.prepared.version }
      }

      this.prepared = null
      const staged = await stagePackage(file, appinstallerUrl, () => undefined)

      if (staged?.alreadyCurrent) {
        this.prepared = null

        return null
      }

      if (!staged?.stagedFullName) {
        return null
      }

      const version = staged.version || staged.stagedFullName
      this.prepared = { version, stagedFullName: staged.stagedFullName, descriptorFile: file }

      return { version }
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

  /** Work can start during a download, which can take minutes. The backend still runs, and nothing has changed yet. */
  private async askAgain(due: boolean, opts?: UpdaterApplyOptions): Promise<UpdaterApplyResultWire | null> {
    const refusal = due ? await runningWorkRefusal(this, opts?.confirmActiveWork === true) : null

    if (refusal) {
      this.deps.emitUpdateProgress({ stage: 'activeWork', message: '', percent: null })
    }

    return refusal
  }

  async apply(opts?: UpdaterApplyOptions): Promise<UpdaterApplyResultWire> {
    const asked = performance.now()
    let downloading = this.preparing !== null
    const feed = this.deps.feed

    // Reading the feed downloads its descriptor, so this is the download step until the installer's turn.
    opts?.onStep?.('fetch')

    if (this.preparing) {
      await this.preparing.catch(() => null)
    }

    const appinstallerUrl = await this.resolveAppInstallerUrl()

    if (feed && !newerWindowsVersion(feed.version, this.deps.appVersion)) {
      return { ok: true, mechanism: this.mechanism }
    }

    if (!appinstallerUrl) {
      this.deps.emitUpdateProgress({
        stage: 'manual',
        message: 'bundled install: update by installing the new app release',
        percent: null
      })

      return { ok: true, manual: true, bundled: true, mechanism: this.mechanism }
    }

    let stagedHandoff: StagedMsixHandoff | undefined
    let automaticRelaunch = true

    return applyPackagedHandoff(
      {
        teardown: this.deps.teardownBundledBackend,
        restore: this.deps.restoreBundledBackend,
        onStep: opts?.onStep,
        emitProgress: this.deps.emitUpdateProgress,
        relaunch: {
          register: async (): Promise<RelaunchRegistration> => {
            const registration = await this.deps.registerPendingRelaunch(this.deps.appVersion, stagedHandoff)

            // From here the waiter installs a staged package whenever Hermes exits, even during teardown.
            if (stagedHandoff && registration.automatic) {
              opts?.onStep?.('install')
            }

            return registration
          },
          onManual: (): void => {
            automaticRelaunch = false
            this.deps.emitUpdateProgress({
              stage: 'restart',
              percent: 100,
              message: 'Automatic relaunch could not be registered. Reopen Hermes after App Installer finishes.'
            })
          }
        }
      },
      async (stop: () => Promise<void>): Promise<UpdaterApplyResultWire> => {
        let file: string
        let prefetchedFile: string | undefined
        let downloaded: PreparedMsix | null = null

        if (this.prepared && !this.deps.feed && this.deps.readDescriptorVersion) {
          const live = await this.readLiveFeed(appinstallerUrl).catch((): null => null)

          if (live?.version && live.version !== this.prepared.version) {
            this.prepared = null
            prefetchedFile = live.file
          }
        }

        if (this.prepared && !this.deps.feed) {
          file = this.prepared.descriptorFile
          stagedHandoff = {
            stagedPackageFullName: this.prepared.stagedFullName,
            fallbackInstallerFile: file
          }
        } else {
          downloading = true
          file = prefetchedFile ?? (await this.serializeDescriptor(() => this.deps.installer.prepare(appinstallerUrl)))
          await this.deps.feed?.verifyPrepared(file)

          if (this.deps.stagePackage && !this.deps.feed) {
            this.deps.emitUpdateProgress({
              stage: 'fetch',
              message: 'Downloading and staging the Hermes update.',
              percent: null
            })

            const staged = await this.deps.stagePackage(file, appinstallerUrl, this.deps.emitUpdateProgress)

            if (staged?.alreadyCurrent) {
              this.prepared = null

              return { ok: true, updateAvailable: false, bundled: true, mechanism: this.mechanism }
            }

            if (staged?.stagedFullName) {
              stagedHandoff = { stagedPackageFullName: staged.stagedFullName, fallbackInstallerFile: file }
              downloaded = {
                version: staged.version || staged.stagedFullName,
                stagedFullName: staged.stagedFullName,
                descriptorFile: file
              }
            }
          }

        }

        await this.deps.prepareCompanion?.(file, percent =>
          this.deps.emitUpdateProgress({
            stage: 'fetch',
            message: 'Downloading the Hermes update for this computer.',
            percent
          })
        )

        const refusal = await this.askAgain(downloading || performance.now() - asked > WORK_ANSWER_HOLDS_MS, opts)

        if (refusal) {
          this.prepared ??= downloaded

          return refusal
        }

        this.deps.emitUpdateProgress({
          stage: 'restart',
          message: stagedHandoff
            ? 'Restarting Hermes to finish installing the update.'
            : 'Applying the Hermes update — the window will close and the App Installer will finish.',
          percent: 100
        })
        await stop()

        // The relaunch waiter registers a staged package. Otherwise App Installer opens the local
        // descriptor (the ms-appinstaller protocol is disabled by default).
        if (!stagedHandoff || !automaticRelaunch) {
          const error = await this.deps.installer.open(file)

          if (error) {
            this.prepared = null
            throw new Error(`App Installer could not open: ${error}`)
          }
        }

        this.deps.quit()

        return { ok: true, manual: false, bundled: true, handedOff: true, mechanism: this.mechanism }
      }
    )
  }
}

export function newerWindowsVersion(target: string, current: string): boolean {
  const parse = (version: string): number[] => {
    if (!/^\d+\.\d+\.\d+\.\d+$/.test(version)) {
      throw new Error('Windows channel updates require native numeric versions')
    }

    const parts = version.split('.').map(Number)

    if (parts.some((part: number): boolean => part > 65535)) {
      throw new Error('Invalid Windows native version')
    }

    return parts
  }

  const left = parse(target)
  const right = parse(current)

  for (let index = 0; index < 4; index += 1) {
    if (left[index] !== right[index]) {
      return left[index] > right[index]
    }
  }

  return false
}

export { parseCheckOutput }

export { win32AppInstallerFeedPath }
export type { AppInstallerCheck, PayloadPythonRunner }
