import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { ParsedSessionRouteOwner, SessionRouteOwner } from '@/app/routes'
import { hostHas } from '@/lib/host-capabilities'
import { windowConnectionOverride, windowProfileOverride } from '@/store/windows'

const NEW_CHAT_PATH = '/'

function normalizedOwner(owner?: SessionRouteOwner | null): { connectionId: string; profile: string } | null {
  if (!owner) {
    return null
  }

  const connectionId = owner.connectionId?.trim() || LOCAL_CONNECTION_ID
  const profile = (owner.targetProfile ?? owner.profile ?? '').trim() || 'default'

  return { connectionId, profile }
}

function parseRouteOwnerSearch(search: string): ParsedSessionRouteOwner | null {
  const query = search.startsWith('?') ? search.slice(1) : search

  if (!query) {
    return null
  }

  const params = new URLSearchParams(query)
  const connectionId = params.get('connection')?.trim() || ''
  const profile = params.get('profile')?.trim() || ''

  if (connectionId && connectionId !== LOCAL_CONNECTION_ID) {
    return { connectionId, profile: profile || 'default' }
  }

  if (profile) {
    return { connectionId: LOCAL_CONNECTION_ID, profile }
  }

  return null
}

function hashPathname(raw: string): string {
  const cut = raw.search(/[?#]/)

  return cut === -1 ? raw : raw.slice(0, cut)
}

export function newChatRoute(owner?: SessionRouteOwner | null): string {
  const target = normalizedOwner(owner)

  if (!target || target.connectionId === LOCAL_CONNECTION_ID) {
    return NEW_CHAT_PATH
  }

  return `${NEW_CHAT_PATH}?${new URLSearchParams({ connection: target.connectionId, profile: target.profile }).toString()}`
}

export function routeNewChatOwnerFromHash(
  hash = typeof window === 'undefined' ? '' : window.location.hash
): ParsedSessionRouteOwner | null {
  const raw = hash.replace(/^#/, '')

  if (hashPathname(raw) !== NEW_CHAT_PATH) {
    return null
  }

  const queryIndex = raw.indexOf('?')

  return queryIndex === -1 ? null : parseRouteOwnerSearch(raw.slice(queryIndex))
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

function replaceNewChatHashRoute(
  nextRoute: string,
  navigate?: (to: string, options?: { replace?: boolean }) => void
): void {
  if (navigate) {
    navigate(nextRoute, { replace: true })

    return
  }

  const latest = new URL(window.location.href)
  latest.hash = `#${nextRoute}`
  window.history.replaceState(window.history.state, '', `${latest.pathname}${latest.search}${latest.hash}`)
}

export function syncBrowserNewChatUrl(
  owner?: SessionRouteOwner | null,
  navigate?: (to: string, options?: { replace?: boolean }) => void
): boolean {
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

  if (target.connectionId === LOCAL_CONNECTION_ID) {
    const currentProfile = windowProfileOverride()
    const hasPeerParams =
      url.searchParams.has('connectionId') || url.searchParams.has('peer') || url.searchParams.has('profileWindow')
    const rawHash = url.hash.replace(/^#/, '')
    const hashNeedsReset = hashPathname(rawHash) === NEW_CHAT_PATH && rawHash !== NEW_CHAT_PATH
    let changed = false

    if (currentProfile !== target.profile || hasPeerParams) {
      url.searchParams.set('profile', target.profile)
      url.searchParams.delete('connectionId')
      url.searchParams.delete('peer')
      url.searchParams.delete('profileWindow')
      window.history.replaceState(window.history.state, '', `${url.pathname}${url.search}${url.hash}`)
      changed = true
    }

    if (hashNeedsReset) {
      replaceNewChatHashRoute(NEW_CHAT_PATH, navigate)
      changed = true
    }

    return changed
  }

  const cleared = clearStaleBrowserProfileSearch(target)
  const nextRoute = newChatRoute(sessionRouteOwnerForWindow(target))
  const currentHashRoute = window.location.hash.replace(/^#/, '') || NEW_CHAT_PATH

  if (currentHashRoute !== nextRoute) {
    replaceNewChatHashRoute(nextRoute, navigate)

    return true
  }

  return cleared
}
