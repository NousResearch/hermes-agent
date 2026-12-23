/**
 * PARKED PANES — registered contributions that are deliberately OUT of the
 * layout tree. A parked pane keeps its contribution, so a keep-alive body (a
 * live Browser guest) stays mounted — hidden and inert in its keep-alive host
 * — while adoption must not dock it back. The contribution's owner parks and
 * unparks it: a preview tab whose session is not on screen.
 *
 * An atom so a parked body can react to being parked (a Browser mutes its
 * page while its session is off screen).
 *
 * Memory-only: after a relaunch there is no live body left to keep.
 */

import { atom } from 'nanostores'

export const $parkedTreePanes = atom<ReadonlySet<string>>(new Set())

export function isTreePaneParked(paneId: string): boolean {
  return $parkedTreePanes.get().has(paneId)
}

/** Panes whose keep-alive body must mount although it was never shown: a page
 *  the agent opened for a chat that is off screen. Every other body waits for
 *  its pane's first appearance, so a restored tab stays unloaded. */
export const $offscreenStartPanes = atom<ReadonlySet<string>>(new Set())

function withPane(panes: ReadonlySet<string>, paneId: string, present: boolean): ReadonlySet<string> {
  if (panes.has(paneId) === present) {
    return panes
  }

  const next = new Set(panes)

  if (present) {
    next.add(paneId)
  } else {
    next.delete(paneId)
  }

  return next
}

export function setTreePaneParked(paneId: string, isParked: boolean): void {
  $parkedTreePanes.set(withPane($parkedTreePanes.get(), paneId, isParked))

  if (!isParked) {
    $offscreenStartPanes.set(withPane($offscreenStartPanes.get(), paneId, false))
  }
}

/** Start a pane's body where it is, shown or not; a no-op once it has mounted. */
export function startTreePaneBody(paneId: string): void {
  $offscreenStartPanes.set(withPane($offscreenStartPanes.get(), paneId, true))
}

/** Park a pane and start its body where nobody sees it. */
export function startTreePaneOffscreen(paneId: string): void {
  setTreePaneParked(paneId, true)
  startTreePaneBody(paneId)
}
