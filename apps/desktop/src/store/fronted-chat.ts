import { atom } from 'nanostores'

import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree, isPaneVisible, noteActiveTreeGroup, revealTreePane } from '@/components/pane-shell/tree/store'
import { isEditableTarget } from '@/lib/keybinds/combo'

/** The composer (`'main'` | `'tile:<id>'`) of the open chat the user was just taken to: a new object
 *  per open. Set only here; the composer's owner registry gives it the keyboard (floating-target.ts),
 *  which the stores that front a pane must not import. */
export const $frontedChat = atom<{ target: string } | null>(null)

/** An open that may finish long after its click. Once the user has moved on (a press, a key, a text
 *  field), its chat still comes to the front but leaves the keyboard alone. */
export interface OpenWatch {
  movedOn: boolean
}

/** Start watching at the click. Whoever finishes the open passes this same watch to {@link frontFor}. */
export function watchOpen(): OpenWatch {
  const watch = { movedOn: false }

  if (typeof window !== 'undefined') {
    const listening = new AbortController()

    const move = (event: Event) => {
      if (event.type !== 'focusin' || isEditableTarget(event.target)) {
        listening.abort()
        watch.movedOn = true
      }
    }

    for (const type of ['pointerdown', 'keydown', 'focusin']) {
      window.addEventListener(type, move, { capture: true, signal: listening.signal })
    }
  }

  return watch
}

let movedOn = false

export function frontFor<T>(watch: OpenWatch | null, front: () => T): T {
  movedOn = Boolean(watch?.movedOn)

  try {
    return front()
  } finally {
    movedOn = false
  }
}

/** Front a new tab, unless it is ready only now, while the user types in another chat: there it would
 *  cover that message box or take its place, so it waits in the tab strip. An empty message box is not
 *  typing: leaving a page (Routines) for the chats puts the keyboard in one by itself. */
export function frontNewTab(watch: OpenWatch, front: () => void): void {
  const box = document.activeElement?.closest('[data-slot="composer-rich-input"]')

  if (!watch.movedOn || !box?.textContent?.trim()) {
    frontFor(box ? null : watch, front)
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
