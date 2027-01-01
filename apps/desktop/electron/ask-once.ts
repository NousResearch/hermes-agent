/**
 * The one rule for everything that ends a window or the app: it asks once, and asking for the same thing
 * again while that question is on screen means it. So nothing that is asked, a page that always wants to
 * stay least of all, can keep a window or the app from closing. A double click or a held key is no second
 * request: it must not lose what the question is about.
 */

import type { App } from 'electron'

/** As long as Leave and Allow ignore a click (src/app/chat/right-rail/preview-page-question.tsx). */
export const SETTLE_MS = 500

let lastRepeatAt = -Infinity

/** Keeps note of keys that repeat because they are held; their shortcuts do not say so themselves. */
export function watchHeldKeys(app: Pick<App, 'on'>): void {
  app.on('web-contents-created', (_event, contents) =>
    contents.on('before-input-event', (_input, { isAutoRepeat }) => {
      if (isAutoRepeat) {
        lastRepeatAt = performance.now()
      }
    })
  )
}

/** Says that the question is on screen, or that nothing can show it. Until then no second request counts. */
export type NoteShown = (isShown: boolean) => void

export function createAskOnce({
  ask,
  go,
  mustGo
}: {
  /** Null: there is nothing to ask. Else whether the user lets it go. */
  ask: (noteShown: NoteShown) => null | Promise<boolean>
  /** Does the same again; it passes this time. */
  go: () => void
  /** It goes ahead whatever anyone holds. */
  mustGo: () => boolean
}) {
  let state: 'asking' | 'idle' | 'settled' | 'unshown' = 'idle'
  let shownAt = Infinity

  const isMeant = () => {
    const now = performance.now()

    return state === 'unshown' || (now - shownAt >= SETTLE_MS && now - lastRepeatAt >= SETTLE_MS)
  }

  return {
    isSettled: () => state === 'settled' || mustGo(),
    settle: () => {
      state = 'settled'
    },
    /** The next request is a first one again. */
    release: () => {
      state = 'idle'
    },

    /** True when `event` was stopped, to ask first or because the question has only just come up. */
    hold(event: { preventDefault: () => void }): boolean {
      if (state === 'settled' || mustGo() || (state !== 'idle' && isMeant())) {
        state = 'settled'

        return false
      }

      if (state !== 'idle') {
        event.preventDefault()

        return true
      }

      shownAt = Infinity

      const answer = ask(isShown => {
        if (isShown) {
          shownAt = performance.now()
        } else if (state === 'asking') {
          state = 'unshown'
        }
      })

      if (!answer) {
        return false
      }

      event.preventDefault()
      state = 'asking'
      void answer.then(leaves => {
        // Asked for again meanwhile: it is gone already.
        if (state === 'settled') {
          return
        }

        if (leaves) {
          state = 'settled'
          go()
        } else if (state === 'asking') {
          state = 'idle'
        }
      })

      return true
    }
  }
}
