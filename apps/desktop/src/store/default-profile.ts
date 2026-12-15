import { atom } from 'nanostores'

import type { DesktopDefaultProfileChange, DesktopProfileRoute } from '@/global'
import { withTimeout } from '@/lib/with-timeout'

// Electron owns persistence and cross-window changes. This atom is only a
// mirror: changing the preference must not re-home an existing conversation.
export const $defaultProfileRoute = atom<DesktopProfileRoute | null>(null)
let revision = 0

// The saved default is the startup profile, and the target of a generic New
// session only until this window picks an owner itself (a profile switch, the
// per-profile "+", an agent's New chat, `/profile`, `/new` in a chat). A pick
// counts once its backend opened: a pick that is still dialing, or failed,
// leaves generic New session on the default. After that, generic New session
// follows the window's own selection instead of yanking it back. The pick
// remembers the default it overrode: choosing a newer default (here or in
// another window) is the newest choice and applies again, while loading,
// renaming or removing the same preference keeps the pick.
let pickedOver: DesktopProfileRoute | null | undefined
let pickGeneration = 0

/** This window started picking a new-chat owner. The returned commit records
 *  the pick once its backend opened, unless a later pick (or a generic New
 *  session) replaced it meanwhile. */
export function beginProfilePick(): () => void {
  const generation = ++pickGeneration
  pickedOver = undefined

  return () => {
    if (generation === pickGeneration) {
      pickedOver = $defaultProfileRoute.get()
    }
  }
}

/** Generic New session took the default: no pick, landed or pending, stands. */
export function clearProfilePick(): void {
  pickGeneration += 1
  pickedOver = undefined
}

/** Whether this window picked a new-chat owner since the current default was set. */
export function profilePickedInWindow(): boolean {
  return pickedOver !== undefined && pickedOver === $defaultProfileRoute.get()
}

function publish(route: DesktopProfileRoute | null, change: 'loaded' | DesktopDefaultProfileChange): void {
  const current = $defaultProfileRoute.get()

  if (current?.connectionId !== route?.connectionId || current?.profile !== route?.profile) {
    const held = change !== 'chosen' && profilePickedInWindow()
    $defaultProfileRoute.set(route)

    if (held) {
      pickedOver = route
    }
  }
}

export async function refreshDefaultProfile(): Promise<DesktopProfileRoute | null> {
  const getDefault = window.hermesDesktop?.profile?.getDefault

  if (!getDefault) {
    return $defaultProfileRoute.get()
  }

  const requestRevision = ++revision
  const route = await withTimeout(getDefault(), 5_000, 'Timed out loading the default profile')

  // Reading the stored preference is not a new choice: a pick made while the
  // read was pending survives it.
  if (requestRevision === revision) {
    publish(route, 'loaded')
  }

  return $defaultProfileRoute.get()
}

export async function setDefaultProfile(route: DesktopProfileRoute): Promise<DesktopProfileRoute> {
  const setDefault = window.hermesDesktop?.profile?.setDefault

  if (!setDefault) {
    throw new Error('This Desktop version cannot save a default profile.')
  }

  const requestRevision = ++revision
  const saved = await withTimeout(setDefault(route), 5_000, 'Timed out saving the default profile')

  if (requestRevision === revision) {
    publish(saved, 'chosen')
  }

  return saved
}

/** This window rewrote the startup route (profile rename or delete). */
export function noteDefaultProfileRoute(route: DesktopProfileRoute | null): void {
  revision += 1
  publish(route, route ? 'renamed' : 'removed')
}

export function subscribeDefaultProfile(): (() => void) | undefined {
  // A bridge that names no change predates the distinction: treat it as chosen.
  return window.hermesDesktop?.profile?.onDefaultChanged?.((route, change = 'chosen') => {
    revision += 1
    publish(route, change)
  })
}
