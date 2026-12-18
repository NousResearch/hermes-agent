import { extractWindowsQuadFromPackageFullName } from './channel-release-tag'
import { applyPackagedHandoff } from './packaged-handoff'
import type { RelaunchRegistration } from './relaunch'

import type { UpdaterApplyResultWire, UpdaterStatusWire, UpdaterStrategy } from './index'

export type StoreMode = 'check' | 'download' | 'install'

export interface StoreResult {
  available: boolean | null
  packages: string[]
  ok: boolean
  error?: string
}

export interface StoreStrategyDeps {
  run: (mode: StoreMode) => Promise<StoreResult>
  appVersion: string
  channel?: string
  identityName?: string
  resolveReleaseTag?: (windowsVersion: string) => Promise<string | null>
  registerPendingRelaunch: (fromVersion: string) => Promise<RelaunchRegistration>
  teardown: () => Promise<void>
  restore: () => Promise<void>
  quit: () => void
  emitProgress: (progress: { stage: string; message: string; percent: number | null }) => void
}

export class StoreStrategy implements UpdaterStrategy {
  readonly mechanism = 'microsoft-store' as const

  constructor(private readonly deps: StoreStrategyDeps) {}

  async check(): Promise<UpdaterStatusWire> {
    const result = await this.deps.run('check')
    const updateAvailable = result.ok && result.available === true
    let releaseTag: string | null = null

    if (updateAvailable && this.deps.resolveReleaseTag) {
      const quad = extractWindowsQuadFromPackageFullName(result.packages, this.deps.identityName)

      if (quad) {
        releaseTag = await this.deps.resolveReleaseTag(quad).catch(() => null)
      }
    }

    return {
      supported: true,
      mechanism: this.mechanism,
      ...(this.deps.channel ? { channel: this.deps.channel } : {}),
      currentVersion: this.deps.appVersion,
      updateAvailable,
      ...(releaseTag ? { releaseTag } : {}),
      error: result.ok && result.available !== null ? undefined : result.error || 'Microsoft Store check unavailable',
      fetchedAt: Date.now()
    }
  }

  async apply(): Promise<UpdaterApplyResultWire> {
    return applyPackagedHandoff(
      {
        teardown: this.deps.teardown,
        restore: this.deps.restore,
        emitProgress: this.deps.emitProgress,
        relaunch: {
          register: (): Promise<RelaunchRegistration> => this.deps.registerPendingRelaunch(this.deps.appVersion),
          onManual: (): never => {
            throw new Error('Could not register automatic relaunch for the Store update')
          }
        }
      },
      async (stop: () => Promise<void>): Promise<UpdaterApplyResultWire> => {
        this.deps.emitProgress({
          stage: 'fetch',
          message: 'Downloading the update from Microsoft Store.',
          percent: null
        })
        const downloaded = await this.deps.run('download')

        if (!downloaded.ok || downloaded.available === null) {
          throw new Error(downloaded.error || 'Microsoft Store download did not complete')
        }

        if (!downloaded.available) {
          return { ok: true, updateAvailable: false, mechanism: this.mechanism }
        }

        this.deps.emitProgress({
          stage: 'prepare',
          message: 'Waiting for Hermes background work to finish before installing.',
          percent: null
        })
        await stop()
        this.deps.emitProgress({
          stage: 'restart',
          message: 'Microsoft Store is installing the update. Hermes will reopen.',
          percent: null
        })
        const installed = await this.deps.run('install')

        if (!installed.ok || installed.available !== true) {
          throw new Error(installed.error || 'Microsoft Store did not confirm installation')
        }

        this.deps.quit()

        return { ok: true, bundled: true, handedOff: true, mechanism: this.mechanism }
      }
    )
  }
}
