// updater/index.ts — the desktop update strategy surface.
//
// Every install shape updates through a different owner:
//   app-installer   out-of-store MSIX on win32 — the OS App Installer owns
//                   the apply (the .appinstaller feed registered at install).
//   microsoft-store StoreContext checks and requests the package update.
//   external        Steward-owned deployments with no in-app updater.
//   windows-handoff git checkout on win32 — detached updater binary or the
//                   repo hand-off script owns the swap.
//   posix-handoff   git checkout on macOS/Linux — the repo posix hand-off
//                   script owns the swap.
//   manual          checkout with no staged updater — the user runs
//                   `hermes update` themselves.
//
// The build stamp declares the owner. Runtime dispatch needs no payload probe
// or Store inference; the strategy reports its mechanism to the renderer.

import type { InstallStamp } from '../install-stamp'

import type { ChannelRetirementStatus } from './channel-strategy'

export type UpdaterMechanism =
  'app-installer' | 'electron-updater' | 'external' | 'microsoft-store' | 'windows-handoff' | 'posix-handoff' | 'manual'

/** The facts the mechanism dispatch keys on. Pure data — injectable for tests. */
export interface MechanismFacts {
  platform: NodeJS.Platform
  source?: InstallStamp['source']
  updateMechanism: InstallStamp['updateMechanism'] | undefined
}

/**
 * The stamp names the artifact owner. A missing payload must never turn a
 * packaged app into a checkout, and Light needs no payload to update itself.
 */
export function resolveUpdaterMechanism(facts: MechanismFacts): UpdaterMechanism {
  if (facts.source === 'commit-build') {
    return 'external'
  }

  if (facts.updateMechanism && facts.updateMechanism !== 'self') {
    return facts.updateMechanism
  }

  return facts.platform === 'win32' ? 'windows-handoff' : 'posix-handoff'
}

export type PrestageState = 'idle' | 'staging' | 'ready' | 'failed'

/** The status shape main.ts already sends over `hermes:updates:check`. */
export interface UpdaterStatusWire {
  supported: boolean
  mechanism?: UpdaterMechanism
  updateAvailable?: boolean
  /** Version already downloaded/staged in the background and ready for immediate restart. */
  preparedVersion?: string
  /** Current background pre-stage lifecycle state for packaged updates. */
  prestageStatus?: PrestageState
  /** True when the active strategy supports background pre-download/pre-stage. */
  prestageSupported?: boolean
  /** `owner/repo@branch` this check compared; set only when config.yaml names the update source. */
  source?: string
  /** The configured GitHub `owner/repo`, for links and notes. */
  repository?: string
  branch?: string
  currentBranch?: string
  reason?: string
  message?: string
  advice?: string
  error?: string
  behind?: number | null
  currentSha?: string
  currentVersion?: string
  channel?: string
  /** source_check can persist a channel; runtimes older than the selector cannot. */
  channelSelectable?: boolean
  retirement?: ChannelRetirementStatus
  latestTag?: string | null
  /** GitHub release tag for patch-notes lookup when distinct from native latestTag (e.g. MSIX quad or vX.Y.Z+canary.*). */
  releaseTag?: string | null
  targetSha?: string
  commits?: { sha: string; summary: string; author: string; at: number }[]
  dirty?: boolean
  hermesRoot?: string
  fetchedAt?: number
}

/** The result shape main.ts already sends over `hermes:updates:apply`. */
export interface UpdaterApplyResultWire {
  ok: boolean
  mechanism?: UpdaterMechanism
  error?: string
  message?: string
  manual?: boolean
  bundled?: boolean
  command?: string
  hermesRoot?: string
  handedOff?: boolean
  updater?: string | null
  [key: string]: unknown
}

export interface UpdaterApplyOptions {
  /** The user has seen what the install waits for, and goes ahead. */
  confirmActiveWork?: boolean
  /** The user chose to stop that work instead of waiting for it. */
  stopActiveWork?: boolean
  /** Set by main for metrics only: `fetch` as a download starts, `prepare` once it is downloaded, `install` once Hermes stopped for the installer. */
  onStep?: (step: 'fetch' | 'prepare' | 'install') => void
}

export interface UpdaterStrategy {
  readonly mechanism: UpdaterMechanism
  readonly canPrestage?: boolean
  check(opts?: { force?: boolean }): Promise<UpdaterStatusWire>
  apply(opts?: UpdaterApplyOptions): Promise<UpdaterApplyResultWire>
  /** Download and stage an available update quietly while the app keeps running. */
  prepare?(): Promise<{ version: string } | null>
  /** Version currently staged in memory/cache and ready for immediate restart, if any. */
  preparedVersion?(): string | undefined
  /** What will keep Hermes closed until it finishes, when this update installs only after that. */
  activeWork?(): Promise<readonly unknown[]>
}
