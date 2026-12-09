import type { DesktopUpdateStatus, DesktopVersionInfo } from '@/global'

const SOURCE_UPDATE_MECHANISMS = new Set(['posix-handoff', 'windows-handoff'])
const PACKAGED_UPDATE_MECHANISMS = new Set(['electron-updater', 'app-installer', 'microsoft-store'])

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
