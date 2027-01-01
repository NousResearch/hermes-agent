import * as fs from 'node:fs'
import * as path from 'node:path'

import { compareBundleVersions } from '../mac-applications-guard'
import { type PresenceWindow, sendToEveryWindow } from '../presence'

import type { PrestageState, UpdaterStatusWire, UpdaterStrategy } from './index'

export interface PrestagePreference {
  enabled: boolean
  supported: boolean
}

export interface PrestageStatusPatch {
  preparedVersion?: string
  prestageStatus: PrestageState
  prestageSupported: boolean
}

export interface PrestageControllerDeps {
  configPath: string
  emitStatusPatch: (patch: PrestageStatusPatch) => void
  log: (message: string) => void
}

function readUpdateConfigObject(configPath: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(fs.readFileSync(configPath, 'utf8'))

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

function writeUpdateConfigObject(configPath: string, data: Record<string, unknown>): void {
  fs.mkdirSync(path.dirname(configPath), { recursive: true })
  const tmp = `${configPath}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2), 'utf8')
  fs.renameSync(tmp, configPath)
}

/** Key identifying one checked update target so a failed pre-stage is not retried in a tight loop. */
function targetKey(status: UpdaterStatusWire): string {
  return [status.mechanism ?? '', status.channel ?? '', status.latestTag ?? '', status.currentVersion ?? ''].join('|')
}

function normalizeVersion(version: null | string | undefined): string {
  return (version ?? '').trim().replace(/^v/i, '')
}

const WINDOWS_QUAD_RE = /^\d+\.\d+\.\d+\.\d+$/

function compareWindowsQuadVersions(left: string, right: string): -1 | 0 | 1 | null {
  if (!WINDOWS_QUAD_RE.test(left) || !WINDOWS_QUAD_RE.test(right)) {
    return null
  }

  const a = left.split('.').map(Number)
  const b = right.split('.').map(Number)

  for (let i = 0; i < 4; i += 1) {
    if (a[i] !== b[i]) {
      return a[i] < b[i] ? -1 : 1
    }
  }

  return 0
}

function isAtLeastTargetVersion(prepared: string | undefined, status: UpdaterStatusWire): boolean {
  if (!prepared) {
    return false
  }

  const target = normalizeVersion(status.latestTag)

  if (!target) {
    return true
  }

  const left = normalizeVersion(prepared)
  const cmp = compareBundleVersions(left, target) ?? compareWindowsQuadVersions(left, target)

  return cmp === null ? left === target : cmp >= 0
}

/**
 * Coordinates opt-outtable background pre-download / pre-staging for packaged
 * desktop updaters (Linux AppImage, macOS Squirrel.Mac, Windows MSIX).
 *
 * Pre-staging runs silently after a check finds an available update while the
 * app remains interactive, never steals focus, and never restarts on its own.
 */
export class PrestageController {
  private applying = false
  private inFlight: Promise<void> | null = null
  private failedKey: string | null = null
  private lastCheck: { status: UpdaterStatusWire; strategy: UpdaterStrategy } | null = null

  constructor(private readonly deps: PrestageControllerDeps) {}

  isEnabled(): boolean {
    const config = readUpdateConfigObject(this.deps.configPath)

    return config.backgroundPrestage !== false
  }

  getPreference(strategy: UpdaterStrategy | null): PrestagePreference {
    return {
      enabled: this.isEnabled(),
      supported: Boolean(strategy?.canPrestage && strategy.prepare)
    }
  }

  setPreference(enabled: boolean, strategy: UpdaterStrategy | null): PrestagePreference {
    const config = readUpdateConfigObject(this.deps.configPath)
    writeUpdateConfigObject(this.deps.configPath, { ...config, backgroundPrestage: enabled })

    const pref = this.getPreference(strategy)

    if (enabled) {
      this.failedKey = null

      if (this.lastCheck && this.lastCheck.strategy === strategy) {
        this.maybeStart(this.lastCheck.status, this.lastCheck.strategy)
      }
    }

    return pref
  }

  /** This version did not start and the old one is back: leave it in Updates, but don't offer it unasked. */
  holdFailedStart(version: string): void {
    try {
      const config = readUpdateConfigObject(this.deps.configPath)
      writeUpdateConfigObject(this.deps.configPath, { ...config, failedStartVersion: normalizeVersion(version) })
    } catch (error) {
      this.deps.log(`[updates] could not remember that ${version} did not start: ${String(error)}`)
    }
  }

  markApplying(active: boolean): void {
    this.applying = active
  }

  observeCheck(
    status: UpdaterStatusWire,
    strategy: UpdaterStrategy | null,
    opts?: { force?: boolean }
  ): UpdaterStatusWire {
    const supported = Boolean(strategy?.canPrestage && strategy.prepare)

    if (!supported || !strategy) {
      return { ...status, prestageSupported: false }
    }

    if (opts?.force) {
      this.failedKey = null
    }

    const { failedStartVersion } = readUpdateConfigObject(this.deps.configPath)

    if (failedStartVersion && failedStartVersion === normalizeVersion(status.latestTag)) {
      status = { ...status, failedStart: true }
    }

    this.lastCheck = { status, strategy }

    const candidate = status.updateAvailable ? (status.preparedVersion ?? strategy.preparedVersion?.()) : undefined
    const prepared = isAtLeastTargetVersion(candidate, status) ? candidate : undefined

    if (prepared) {
      return {
        ...status,
        prestageSupported: true,
        preparedVersion: prepared,
        prestageStatus: 'ready'
      }
    }

    if (this.inFlight) {
      return {
        ...status,
        prestageSupported: true,
        prestageStatus: 'staging'
      }
    }

    const started = this.maybeStart(status, strategy)

    return {
      ...status,
      prestageSupported: true,
      prestageStatus: started ? 'staging' : status.prestageStatus
    }
  }

  /** Visible for tests that need to await completion of an async background pre-stage. */
  waitForIdle(): Promise<void> {
    return this.inFlight ?? Promise.resolve()
  }

  private maybeStart(status: UpdaterStatusWire, strategy: UpdaterStrategy, retryOnStale = true): boolean {
    if (
      !this.isEnabled() ||
      this.applying ||
      this.inFlight ||
      !strategy.canPrestage ||
      !strategy.prepare ||
      !status.updateAvailable ||
      status.error ||
      status.failedStart ||
      status.retirement
    ) {
      return false
    }

    const key = targetKey(status)

    if (this.failedKey === key) {
      return false
    }

    const prepare = strategy.prepare.bind(strategy)
    this.deps.log(`[updates] starting background pre-stage (${strategy.mechanism})`)
    this.deps.emitStatusPatch({ prestageStatus: 'staging', prestageSupported: true })

    let staleResult = false

    const run = (async (): Promise<void> => {
      try {
        const result = await prepare()
        const activeStatus = this.lastCheck?.status ?? status

        if (result?.version && isAtLeastTargetVersion(result.version, activeStatus)) {
          if (normalizeVersion(result.version) !== normalizeVersion(activeStatus.latestTag)) {
            this.lastCheck = { status: { ...activeStatus, latestTag: result.version }, strategy }
          }

          this.deps.log(`[updates] background pre-stage ready: ${result.version}`)
          this.deps.emitStatusPatch({
            preparedVersion: result.version,
            prestageStatus: 'ready',
            prestageSupported: true
          })
        } else if (result?.version) {
          staleResult = true
          this.deps.log(`[updates] discarding stale pre-stage (${result.version}); feed advanced`)

          if (!retryOnStale) {
            this.deps.emitStatusPatch({ prestageStatus: 'idle', prestageSupported: true })
          }
        } else {
          this.deps.emitStatusPatch({ prestageStatus: 'idle', prestageSupported: true })
        }
      } catch (error) {
        this.failedKey = key
        const message = error instanceof Error ? error.message : String(error)
        this.deps.log(`[updates] background pre-stage failed (manual Update now still works): ${message}`)
        this.deps.emitStatusPatch({ prestageStatus: 'failed', prestageSupported: true })
      }
    })()

    const tracked = run.finally(() => {
      if (this.inFlight === tracked) {
        this.inFlight = null
      }

      if (staleResult && retryOnStale && this.lastCheck && this.lastCheck.strategy === strategy) {
        this.maybeStart(this.lastCheck.status, this.lastCheck.strategy, false)
      }
    })

    this.inFlight = tracked

    return true
  }
}

export interface PrestageIpcHost {
  handle(channel: string, listener: (_event: unknown, ...args: unknown[]) => unknown): void
}

export interface PrestageWindowHost {
  getAllWindows(): ReadonlyArray<Pick<PresenceWindow, 'isDestroyed' | 'webContents'>>
}

export function createDesktopPrestageController(
  configPath: string,
  windows: PrestageWindowHost,
  log: (line: string) => void
): PrestageController {
  return new PrestageController({
    configPath,
    emitStatusPatch: patch => {
      sendToEveryWindow(windows.getAllWindows(), 'hermes:updates:status', patch)
    },
    log
  })
}

export function registerPrestageIpc(
  ipc: PrestageIpcHost,
  controller: PrestageController,
  resolveStrategy: () => Promise<UpdaterStrategy | null>
): void {
  ipc.handle('hermes:updates:prestage:get', async (): Promise<PrestagePreference> => {
    const strategy = await resolveStrategy().catch(() => null)

    return controller.getPreference(strategy)
  })

  ipc.handle('hermes:updates:prestage:set', async (_event: unknown, enabled: unknown): Promise<PrestagePreference> => {
    const strategy = await resolveStrategy().catch(() => null)

    return controller.setPreference(Boolean(enabled), strategy)
  })
}
