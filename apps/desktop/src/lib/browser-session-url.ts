import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { hostHas } from '@/lib/host-capabilities'
import {
  NEW_CHAT_ROUTE,
  normalizedRouteOwner,
  type ParsedSessionRouteOwner,
  routePathname,
  type SessionRouteOwner,
  sessionRouteOwner
} from '@/lib/route-owner'
import { windowConnectionOverride, windowProfileOverride } from '@/store/windows'

export function newChatRoute(owner?: SessionRouteOwner | null): string {
  const target = normalizedRouteOwner(owner)

  if (!target || target.connectionId === LOCAL_CONNECTION_ID) {
    return NEW_CHAT_ROUTE
  }

  return `${NEW_CHAT_ROUTE}?${new URLSearchParams({ connection: target.connectionId, profile: target.profile }).toString()}`
}

export function routeNewChatOwnerFromHash(
  hash = typeof window === 'undefined' ? '' : (window.location?.hash ?? '')
): ParsedSessionRouteOwner | null {
  const raw = hash.replace(/^#/, '')

  if (routePathname(raw) !== NEW_CHAT_ROUTE) {
    return null
  }

  const queryIndex = raw.indexOf('?')

  return queryIndex === -1 ? null : sessionRouteOwner(raw.slice(queryIndex))
}

export function supportsBrowserDraftUrl(): boolean {
  if (typeof window === 'undefined' || !window.location || !hostHas('tabStartupProfile')) {
    return false
  }

  const windowMode = new URLSearchParams(window.location.search).get('win')

  return windowMode !== 'secondary' && windowMode !== 'hud'
}

export function browserDraftOwnerFromHash(
  hash = typeof window === 'undefined' ? '' : (window.location?.hash ?? '')
): ParsedSessionRouteOwner | null {
  return supportsBrowserDraftUrl() ? routeNewChatOwnerFromHash(hash) : null
}

export function browserOuterLocalDraftOwner(): ParsedSessionRouteOwner | null {
  if (!supportsBrowserDraftUrl() || windowConnectionOverride()) {
    return null
  }

  const profile = windowProfileOverride()

  return profile ? { connectionId: LOCAL_CONNECTION_ID, profile } : null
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
  const target = normalizedRouteOwner(owner)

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
  if (!supportsBrowserDraftUrl()) {
    return false
  }

  const url = new URL(window.location.href)
  const target = normalizedRouteOwner(owner)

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
  if (!supportsBrowserDraftUrl()) {
    return false
  }

  const url = new URL(window.location.href)
  const livePath = routePathname(url.hash.replace(/^#/, '')) || NEW_CHAT_ROUTE

  if (livePath !== NEW_CHAT_ROUTE) {
    return false
  }

  const target = normalizedRouteOwner(owner)

  if (!target) {
    return false
  }

  if (target.connectionId === LOCAL_CONNECTION_ID) {
    const currentProfile = windowProfileOverride()
    const hasPeerParams =
      url.searchParams.has('connectionId') || url.searchParams.has('peer') || url.searchParams.has('profileWindow')
    const rawHash = url.hash.replace(/^#/, '')
    const hashNeedsReset = routePathname(rawHash) === NEW_CHAT_ROUTE && rawHash !== NEW_CHAT_ROUTE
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
      replaceNewChatHashRoute(NEW_CHAT_ROUTE, navigate)
      changed = true
    }

    return changed
  }

  const cleared = clearStaleBrowserProfileSearch(target)
  const nextRoute = newChatRoute(sessionRouteOwnerForWindow(target))
  const currentHashRoute = window.location.hash.replace(/^#/, '') || NEW_CHAT_ROUTE

  if (currentHashRoute !== nextRoute) {
    replaceNewChatHashRoute(nextRoute, navigate)

    return true
  }

  return cleared
}
