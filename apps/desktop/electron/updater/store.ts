import { applyPackagedHandoff } from './packaged-handoff'
import type { RelaunchRegistration } from './relaunch'
import { UpdateFailure } from './update-failure'

import type { UpdaterApplyOptions, UpdaterApplyResultWire, UpdaterStatusWire, UpdaterStrategy } from './index'

export type StoreMode = 'check' | 'download' | 'install'

export interface StoreResult {
  available: boolean | null
  packages: string[]
  ok: boolean
  error?: string
  /** The StorePackageUpdateState name when the Store ended the request without completing it. */
  state?: string
}

export interface StoreStrategyDeps {
  run: (mode: StoreMode) => Promise<StoreResult>
  appVersion: string
  channel?: string
  registerPendingRelaunch: (fromVersion: string) => Promise<RelaunchRegistration>
  teardown: () => Promise<void>
  restore: () => Promise<void>
  quit: () => void
  emitProgress: (progress: { stage: string; message: string; percent: number | null }) => void
}

function storeFailure(state: string | undefined, message: string): Error {
  return state ? new UpdateFailure(state === 'CANCELED' ? 'canceled' : 'store_refused', message) : new Error(message)
}

export class StoreStrategy implements UpdaterStrategy {
  readonly mechanism = 'microsoft-store' as const

  constructor(private readonly deps: StoreStrategyDeps) {}

  async check(): Promise<UpdaterStatusWire> {
    const result = await this.deps.run('check')

    // StorePackageUpdate.Package identifies the installed package with an update, not its
    // incoming version, so omit releaseTag instead of matching the running build as the target.
    return {
      supported: true,
      mechanism: this.mechanism,
      ...(this.deps.channel ? { channel: this.deps.channel } : {}),
      currentVersion: this.deps.appVersion,
      updateAvailable: result.ok && result.available === true,
      error: result.ok && result.available !== null ? undefined : result.error || 'Microsoft Store check unavailable',
      fetchedAt: Date.now()
    }
  }

  async apply(opts?: UpdaterApplyOptions): Promise<UpdaterApplyResultWire> {
    return applyPackagedHandoff(
      {
        teardown: this.deps.teardown,
        restore: this.deps.restore,
        onStep: opts?.onStep,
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
          throw storeFailure(downloaded.state, downloaded.error || 'Microsoft Store download did not complete')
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
          throw storeFailure(installed.state, installed.error || 'Microsoft Store did not confirm installation')
        }

        this.deps.quit()

        return { ok: true, bundled: true, handedOff: true, mechanism: this.mechanism }
      }
    )
  }
}
