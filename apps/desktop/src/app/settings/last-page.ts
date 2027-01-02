import { atom } from 'nanostores'
import { parsePath } from 'react-router'

import { hostHas } from '@/lib/host-capabilities'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $connection } from '@/store/session'
import { $portalShell } from '@/store/shell-variant'

import { SETTINGS_ROUTE } from '../routes'

import { isSettingsView, TAB_SUBVIEWS } from './settings-views'
import { resolveSettingsSubpage } from './subpages'
import type { SettingsView } from './types'

export interface SettingsEntryLocation {
  pathname: string
  search?: string
}

/** The last detail page visited in this window, as a `?tab=…` search. In memory: the point is
 *  moving between a chat and Settings, not surviving an app restart. */
const $lastSettingsPage = atom<string | null>(null)

/** The destination a Settings URL names, normalised for the next visit. Null for anything that is
 *  not a detail page the user could return to: the home, an agent page, a stale tab or subpage. */
export function settingsDestination(search: string): string | null {
  const params = new URLSearchParams(search)

  // Agent pages share /settings but own their navigation (settings-back.ts); they are scoped to a
  // profile that may be gone by the next visit.
  if (params.get('agentProfile') || params.get('panel')) {
    return null
  }

  const tab = params.get('tab')

  if (!isSettingsView(tab)) {
    return null
  }

  // Usage and System are the redesign's Settings pages. Classic keeps them in the Command Center
  // and redirects a hand-typed `?tab=system` there, so restoring one would bounce the user out of
  // Settings entirely.
  if ((tab === 'usage' || tab === 'system') && !$portalShell.get()) {
    return null
  }

  // The nav offers Web Access only where this host can serve the app from this machine.
  if (tab === 'web-access' && (!hostHas('webAccessHost') || $connection.get()?.mode === 'remote')) {
    return null
  }

  // The Connections alias redirects to Gateways on arrival: remember where it landed.
  const view = tab === 'connections' ? 'gateway' : tab
  const destination = new URLSearchParams()

  destination.set('tab', view)

  const page = params.get('page')

  if (page) {
    destination.set('page', page)
  }

  appendValidSubView(view, params, destination)
  if (page && resolveSettingsSubpage(view, destination) !== page) {
    return null
  }

  return destination.toString() || null
}

function appendValidSubView(view: SettingsView, params: URLSearchParams, destination: URLSearchParams): void {
  const subview = TAB_SUBVIEWS[view]

  if (!subview) {
    return
  }

  const value = params.get(subview.key)

  if (!value || !subview.allowed.includes(value)) {
    return
  }

  if (subview.key === 'pview' && value === 'local' && !$localModelsEnabled.get()) {
    return
  }

  destination.set(subview.key, value)
}
/** Record the Settings page on screen. Agent pages leave the memory untouched; an explicit visit to
 *  the Portal Settings home clears it so returning from chat respects the user's choice. */
export function rememberSettingsPage(search: string): void {
  const params = new URLSearchParams(search)

  if (params.get('agentProfile') || params.get('panel')) {
    return
  }

  const tab = params.get('tab')

  if ($portalShell.get() && (!tab || tab === 'home')) {
    $lastSettingsPage.set(null)

    return
  }

  const destination = settingsDestination(search)

  if (destination) {
    $lastSettingsPage.set(destination)
  }
}

/** The remembered `?tab=…` search, re-validated against the shell and features this window has
 *  now. Null when there is nothing (still) reachable to return to. */
export function rememberedSettingsPage(): string | null {
  const remembered = $lastSettingsPage.get()

  // Re-normalise: availability can change after recording (a shell switch, the --local flag, a
  // remote connection), and a stale sub-view must not ride along.
  return remembered ? settingsDestination(remembered) : null
}

/** The route a plain "open Settings" command goes to (the rail row, ⌘,, the titlebar gear, the
 *  palette's row). From inside global Settings it lands on the home — never trapping the user on
 *  a detail page — while from chats or Portal Agent pages (`/settings?agentProfile=…`) it reopens
 *  the last detail page still valid here, else the home. */
export function settingsEntryRoute(location: SettingsEntryLocation | string = currentRouteLocation()): string {
  const pathname = typeof location === 'string' ? location : location.pathname
  const search = typeof location === 'string' ? '' : (location.search ?? '')
  const onGlobalSettings =
    pathname === SETTINGS_ROUTE && !($portalShell.get() && Boolean(new URLSearchParams(search).get('agentProfile')))

  if (onGlobalSettings) {
    return SETTINGS_ROUTE
  }

  const remembered = rememberedSettingsPage()

  return remembered ? `${SETTINGS_ROUTE}?${remembered}` : SETTINGS_ROUTE
}

/** HashRouter keeps the route in the hash; a load without one is simply not inside Settings. */
function currentRouteLocation(): SettingsEntryLocation {
  const parsed = parsePath(window.location.hash.slice(1))

  return {
    pathname: parsed.pathname || window.location.pathname,
    search: parsed.search || ''
  }
}

/** Forget the page (a window-level reset, and tests). */
export function clearRememberedSettingsPage(): void {
  $lastSettingsPage.set(null)
}
