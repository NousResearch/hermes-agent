/**
 * The one rule for everything that ends a window or the app: it asks once, and asking for the same thing
 * again while that question is open, or before it is on screen, means it. So nothing that is asked, a page
 * that always wants to stay least of all, can keep a window or the app from closing.
 */
export function createAskOnce({
  ask,
  go,
  mustGo
}: {
  /** Null: there is nothing to ask. Else whether the user lets it go. */
  ask: () => null | Promise<boolean>
  /** Does the same again; it passes this time. */
  go: () => void
  /** It goes ahead whatever anyone holds. */
  mustGo: () => boolean
}) {
  let state: 'asking' | 'idle' | 'settled' = 'idle'

  return {
    isAsking: () => state === 'asking',
    isSettled: () => state === 'settled' || mustGo(),
    settle: () => {
      state = 'settled'
    },

    /** True when `event` was stopped to ask first. */
    hold(event: { preventDefault: () => void }): boolean {
      if (state !== 'idle' || mustGo()) {
        state = 'settled'

        return false
      }

      const answer = ask()

      if (!answer) {
        return false
      }

      event.preventDefault()
      state = 'asking'
      void answer.then(leaves => {
        // Asked for again meanwhile: it is gone already.
        if (state === 'asking') {
          state = leaves ? 'settled' : 'idle'

          if (leaves) {
            go()
          }
        }
      })

      return true
    }
  }
}
