/** Holds a quit while the user is asked about what it would end: running turns, unsaved files, Browser pages. */

import type { BrowserWindow } from 'electron'

import { createQuitPages } from './preview-guest-unsaved'
import { type ActiveWork, quitPromptFor } from './quit-guard'
import { confirmQuit } from './unsaved-edits-guard'

interface QuitHoldOptions {
  /** The quit goes ahead whatever anyone holds: an update, the teardown itself. */
  mustGo: () => boolean
  /** Whether quitting takes running turns down with it. */
  ownsBackend: () => boolean
  pages?: ReturnType<typeof createQuitPages>
  /** The window to ask in, brought on screen if none is. */
  parent: () => BrowserWindow | undefined
  prompts: Parameters<typeof confirmQuit>[2]
  quit: () => void
  /** What every window reports it is running. */
  work: () => ActiveWork
}

export function createQuitHold({
  mustGo,
  ownsBackend,
  pages = createQuitPages(),
  parent,
  prompts,
  quit,
  work
}: QuitHoldOptions) {
  // A second Cmd-Q must not stack dialogs; the quit that follows "quit anyway" comes by here again.
  let isAsking = false
  let isConfirmed = false

  const isSettled = () => isConfirmed || mustGo()

  return {
    /** The session ends, or the user has said yes: nothing is asked any more. */
    confirm: () => {
      isConfirmed = true
    },
    hasPages: pages.any,
    isSettled,

    /** True when the quit was stopped and the question is on screen; its confirm button quits again. */
    hold(event: { preventDefault: () => void }): boolean {
      // A page that always asks to stay cannot keep the app: quitting again while it asks quits.
      isConfirmed ||= isAsking && pages.insists()

      if (isSettled()) {
        return false
      }

      if (isAsking || pages.hold(quit)) {
        event.preventDefault()

        return true
      }

      const ending = { ...work(), unsavedPages: pages.take() }
      const prompt = quitPromptFor(ending, false, ownsBackend())
      const window = prompt && parent()

      if (!prompt || !window || window.isDestroyed()) {
        return false
      }

      event.preventDefault()
      isAsking = true

      void confirmQuit(prompt, window, prompts, Boolean(ending.unsavedFiles)).then(confirmed => {
        isAsking = false

        if (confirmed) {
          isConfirmed = true
          quit()
        }
      })

      return true
    }
  }
}
