import type { DesktopUpdateStatus, DesktopVersionInfo } from '@/global'
import type { UpdateTarget } from '@/lib/update-copy'

const SOURCE_UPDATE_MECHANISMS = new Set(['posix-handoff', 'windows-handoff'])
const PACKAGED_UPDATE_MECHANISMS = new Set(['electron-updater', 'app-installer', 'microsoft-store'])

export type SourceUpdateChannel = 'stable' | 'canary' | 'main'

/** What a source checkout follows, for display; null where a package owns the channel. */
export type SourceUpdateTrack =
  | { kind: 'stable' }
  | { kind: 'canary' }
  | { kind: 'main' }
  | { kind: 'branch'; name: string }

function isSourceStatusForTarget(
  status: DesktopUpdateStatus | null,
  target: UpdateTarget
): status is DesktopUpdateStatus {
  if (!status?.supported) {
    return false
  }

  if (target === 'client') {
    return SOURCE_UPDATE_MECHANISMS.has(status.mechanism ?? '')
  }

  return status.mechanism === undefined || SOURCE_UPDATE_MECHANISMS.has(status.mechanism)
}

export function sourceUpdateTrack(
  status: DesktopUpdateStatus | null,
  target: UpdateTarget = 'client'
): SourceUpdateTrack | null {
  if (!isSourceStatusForTarget(status, target)) {
    return null
  }

  if (status.channel === 'stable') {
    return { kind: 'stable' }
  }

  if (status.channel === 'canary') {
    return { kind: 'canary' }
  }

  if (status.channel !== undefined || !status.branch) {
    return null
  }

  return status.branch === 'main' ? { kind: 'main' } : { kind: 'branch', name: status.branch }
}

/**
 * The selectable channel of a source checkout, or null where the selector must not
 * appear: packages own their channel, runtimes older than the flag cannot save one,
 * and a custom branch is neither stable releases, canary, nor every commit on main.
 */
export function sourceUpdateChannel(
  status: DesktopUpdateStatus | null,
  target: UpdateTarget = 'client'
): SourceUpdateChannel | null {
  if (!isSourceStatusForTarget(status, target) || !status.channelSelectable) {
    return null
  }

  if (status.channel === 'stable') {
    return 'stable'
  }

  if (status.channel === 'canary') {
    return 'canary'
  }

  return status.channel === undefined && status.branch === 'main' ? 'main' : null
}

export interface PackagedUpdateChannel {
  channel: string
  storeManaged: boolean
}

function isNonPackagedInstall(status: DesktopUpdateStatus | null, version: DesktopVersionInfo | null): boolean {
  const mechanism = status?.mechanism ?? ''

  return (
    SOURCE_UPDATE_MECHANISMS.has(mechanism) ||
    version?.payload === 'bootstrap' ||
    version?.source === 'commit-build' ||
    status?.reason === 'commit-build'
  )
}

function hasPackagedMechanism(status: DesktopUpdateStatus | null, version: DesktopVersionInfo | null): boolean {
  return (
    PACKAGED_UPDATE_MECHANISMS.has(status?.mechanism ?? '') ||
    PACKAGED_UPDATE_MECHANISMS.has(version?.updateMechanism ?? '')
  )
}

/**
 * Resolve a packaged Desktop build's baked release channel and Microsoft Store
 * ownership from `$updateStatus` and `$desktopVersion`, returning `null` for
 * source checkouts, bootstrap shells, commit builds, and browser/dev installs.
 */
export function packagedUpdateChannel(
  status: DesktopUpdateStatus | null,
  version: DesktopVersionInfo | null
): PackagedUpdateChannel | null {
  if (isNonPackagedInstall(status, version)) {
    return null
  }

  const storeManaged = version?.updateMechanism === 'microsoft-store' || status?.mechanism === 'microsoft-store'
  const versionChannel = version?.channel?.trim() || null
  const statusChannel = hasPackagedMechanism(status, version) ? status?.channel?.trim() || null : null
  const channel = versionChannel ?? statusChannel ?? (storeManaged ? 'stable' : null)

  return channel ? { channel, storeManaged } : null
}
