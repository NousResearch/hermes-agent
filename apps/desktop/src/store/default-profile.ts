import { atom } from 'nanostores'

import type { DesktopProfileRoute } from '@/global'
import { withTimeout } from '@/lib/with-timeout'

// Electron owns persistence and cross-window changes. This atom is only a
// mirror: changing the preference must not re-home an existing conversation.
export const $defaultProfileRoute = atom<DesktopProfileRoute | null>(null)
let revision = 0

// The saved default is the startup profile, and the target of a generic New
// session only until this window picks an owner itself (a profile switch, an
// agent's New chat, `/profile`). After that pick, generic New session follows
// the window's own selection instead of yanking it back to the default. The
// pick remembers the default it overrode, so a newer default (saved here or in
// another window) is the newest choice and applies again.
let pickedOver: DesktopProfileRoute | null | undefined

/** This window explicitly chose a new-chat owner. */
export function noteProfilePick(): void {
  pickedOver = $defaultProfileRoute.get()
}

/** Whether this window picked a new-chat owner since the current default was set. */
export function profilePickedInWindow(): boolean {
  return pickedOver !== undefined && pickedOver === $defaultProfileRoute.get()
}

function publish(route: DesktopProfileRoute | null): void {
  const current = $defaultProfileRoute.get()

  if (current?.connectionId !== route?.connectionId || current?.profile !== route?.profile) {
    $defaultProfileRoute.set(route)
  }
}

export async function refreshDefaultProfile(): Promise<DesktopProfileRoute | null> {
  const getDefault = window.hermesDesktop?.profile?.getDefault

  if (!getDefault) {
    return $defaultProfileRoute.get()
  }

  const requestRevision = ++revision
  const route = await withTimeout(getDefault(), 5_000, 'Timed out loading the default profile')

  if (requestRevision === revision) {
    publish(route)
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
    publish(saved)
  }

  return saved
}

/** This window rewrote the startup route (profile rename or delete). */
export function noteDefaultProfileRoute(route: DesktopProfileRoute | null): void {
  revision += 1
  publish(route)
}

export function subscribeDefaultProfile(): (() => void) | undefined {
  return window.hermesDesktop?.profile?.onDefaultChanged?.(route => {
    revision += 1
    publish(route)
  })
}
