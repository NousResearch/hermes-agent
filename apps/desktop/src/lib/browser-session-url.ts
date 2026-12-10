import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { SessionRouteOwner } from '@/app/routes'
import { hostHas } from '@/lib/host-capabilities'
import { windowConnectionOverride, windowProfileOverride } from '@/store/windows'

function normalizedOwner(owner?: SessionRouteOwner | null): { connectionId: string; profile: string } | null {
  if (!owner) {
    return null
  }

  const connectionId = owner.connectionId?.trim() || LOCAL_CONNECTION_ID
  const profile = (owner.targetProfile ?? owner.profile ?? '').trim() || 'default'

  return { connectionId, profile }
}

function windowSearchOwner(search: string): { connectionId: string; profile: string } | null {
  try {
    const params = new URLSearchParams(search)
    const profile = params.get('profile')?.trim() || ''
    const connectionId = params.get('connectionId')?.trim() || ''

    if (!profile && !connectionId) {
      return null
    }

    return { connectionId: connectionId || LOCAL_CONNECTION_ID, profile: profile || 'default' }
  } catch {
    return null
  }
}

export function sessionRouteOwnerForWindow(
  owner?: SessionRouteOwner | null,
  search = typeof window === 'undefined' ? '' : window.location.search
): SessionRouteOwner | undefined {
  const target = normalizedOwner(owner)

  if (!target) {
    return undefined
  }

  const searchOwner = windowSearchOwner(search)

  if (
    searchOwner &&
    searchOwner.connectionId === target.connectionId &&
    searchOwner.profile === target.profile
  ) {
    return undefined
  }

  return target
}

export function clearStaleBrowserProfileSearch(owner?: SessionRouteOwner | null): boolean {
  if (typeof window === 'undefined' || !hostHas('tabStartupProfile')) {
    return false
  }

  const url = new URL(window.location.href)
  const windowMode = url.searchParams.get('win')

  if (windowMode === 'secondary' || windowMode === 'hud') {
    return false
  }

  const target = normalizedOwner(owner)

  if (!target) {
    return false
  }

  const urlProfile = windowProfileOverride()
  const urlConnection = windowConnectionOverride()

  if (!urlProfile && !urlConnection) {
    return false
  }

  const currentConnection = urlConnection || LOCAL_CONNECTION_ID
  const currentProfile = urlProfile || 'default'

  if (currentConnection === target.connectionId && currentProfile === target.profile) {
    return false
  }

  url.searchParams.delete('profile')
  url.searchParams.delete('connectionId')
  url.searchParams.delete('peer')
  url.searchParams.delete('profileWindow')
  window.history.replaceState(window.history.state, '', `${url.pathname}${url.search}${url.hash}`)

  return true
}
