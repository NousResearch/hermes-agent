import { atom } from 'nanostores'
import { parsePath } from 'react-router'

import { hostHas } from '@/lib/host-capabilities'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $connection } from '@/store/session'
import { $portalShell } from '@/store/shell-variant'

import { SETTINGS_ROUTE } from '../routes'

import { isSettingsView } from './settings-views'
import { resolveSettingsSubpage } from './subpages'

/** Where in Settings the user was, not why they got there: search hits and page-owned params
 *  (`field`, `setting`, `key`, `session`, `agent`, `cloudAgent`, `plugin`, …) would replay a jump
 *  on the next visit, so only the destination itself is kept. */
const REMEMBERED_PARAMS = ['tab', 'page', 'pview', 'kview', 'bview'] as const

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

  const destination = new URLSearchParams()

  for (const key of REMEMBERED_PARAMS) {
    const value = params.get(key)

    if (value) {
      destination.set(key, value)
    }
  }

  // The Connections alias redirects to Gateways on arrival: remember where it landed.
  const view = tab === 'connections' ? 'gateway' : tab

  destination.set('tab', view)

  // Local models ships behind the --local launch flag; without it the pane refuses to render.
  if (destination.get('pview') === 'local' && !$localModelsEnabled.get()) {
    destination.delete('pview')
  }

  const page = destination.get('page')

  if (page && resolveSettingsSubpage(view, destination) !== page) {
    return null
  }

  return destination.toString() || null
}

/** Record the Settings page on screen. Home and agent pages leave the memory untouched. */
export function rememberSettingsPage(search: string): void {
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
 *  palette's row). From inside Settings it still lands on the home — the Settings row must never
 *  trap a user on the detail page they are already on — and from anywhere else it reopens the last
 *  detail page still valid here, else the home. */
export function settingsEntryRoute(pathname: string = currentRoutePathname()): string {
  if (pathname === SETTINGS_ROUTE) {
    return SETTINGS_ROUTE
  }

  const remembered = rememberedSettingsPage()

  return remembered ? `${SETTINGS_ROUTE}?${remembered}` : SETTINGS_ROUTE
}

/** HashRouter keeps the route in the hash; a load without one is simply not inside Settings. */
function currentRoutePathname(): string {
  return parsePath(window.location.hash.slice(1)).pathname || window.location.pathname
}

/** Forget the page (a window-level reset, and tests). */
export function clearRememberedSettingsPage(): void {
  $lastSettingsPage.set(null)
}
