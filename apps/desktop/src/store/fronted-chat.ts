import { atom } from 'nanostores'

import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree, isPaneVisible, noteActiveTreeGroup, revealTreePane } from '@/components/pane-shell/tree/store'
import { isEditableTarget } from '@/lib/keybinds/combo'

/** The composer (`'main'` | `'tile:<id>'`) of the open chat the user was just taken to: a new object
 *  per open. Set only here; the composer's owner registry gives it the keyboard (floating-target.ts),
 *  which the stores that front a pane must not import. */
export const $frontedChat = atom<{ target: string } | null>(null)

/** Call `onMove` once, at the user's next press, key or text field. */
export function onNextMove(onMove: () => void): () => void {
  if (typeof window === 'undefined') {
    return () => {}
  }

  const watch = new AbortController()

  const move = (event: Event) => {
    if (event.type !== 'focusin' || isEditableTarget(event.target)) {
      watch.abort()
      onMove()
    }
  }

  for (const type of ['pointerdown', 'keydown', 'focusin']) {
    window.addEventListener(type, move, { capture: true, signal: watch.signal })
  }

  return () => watch.abort()
}

/** An open that may finish long after its click. Once the user has moved on, its chat still comes to
 *  the front but leaves the keyboard alone. */
interface OpenWatch {
  movedOn: boolean
}

let clicked: OpenWatch | null = null
let movedOn = false

/** Start watching at the click. */
export function watchOpen(): OpenWatch {
  const watch = { movedOn: false }
  onNextMove(() => (watch.movedOn = true))
  clicked = watch

  return watch
}

/** The watch the click started, for the later half of an open that crosses the plugin host. */
export function takeOpenWatch(): OpenWatch {
  const watch = clicked ?? watchOpen()
  clicked = null

  return watch
}

export function frontFor<T>(watch: OpenWatch | null, front: () => T): T {
  movedOn = Boolean(watch?.movedOn)

  try {
    return front()
  } finally {
    movedOn = false
  }
}

/** Front a new tab, unless it is ready only now, while the user types in another chat: there it would
 *  cover that message box or take its place, so it waits in the tab strip. */
export function frontNewTab(watch: OpenWatch, front: () => void): void {
  if (!watch.movedOn || !document.activeElement?.closest('[data-slot="composer-rich-input"]')) {
    frontFor(watch, front)
  }
}

/** The one step for a chat brought to the front by hand: its zone becomes the active one and its
 *  composer gets the keyboard. Any other pane only takes the zone. */
export function enterPane(groupId: null | string, paneId: string): void {
  noteActiveTreeGroup(groupId)
  const target = paneId === 'workspace' ? 'main' : paneId.startsWith('session-tile:') && paneId.replace('session-', '')

  if (target && !movedOn) {
    $frontedChat.set({ target })
  }
}

/** Reveal an open chat's pane and enter it. False when it is not on screen. */
export function frontPane(paneId: string): boolean {
  revealTreePane(paneId)

  if (paneId === 'workspace') {
    enterPane(null, paneId)

    return true
  }

  const tree = $layoutTree.get()
  const group = tree ? findGroupOfPane(tree, paneId) : null

  if (!group || !isPaneVisible(paneId)) {
    return false
  }

  enterPane(group.id, paneId)

  return true
}
