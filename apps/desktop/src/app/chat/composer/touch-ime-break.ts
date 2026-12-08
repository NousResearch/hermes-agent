// A phone keyboard's ↵ doubles as the IME's commit key. Pressed while a word is
// still in the composition buffer, the key commits that word and the line break
// we wanted would be swallowed — which read as "the first press does nothing,
// the second one opens the line". The intent is remembered here and landed once
// the buffer is empty (`flush`, from compositionend), with a fallback for IMEs
// that keep a composition open indefinitely (Gboard), so the key never looks
// dead.
//
// Each press owns a token, not a slot in a shared count: a timer armed by an
// earlier press must not land a *later* press's break before that press's own
// composition ends. `note` → `compositionend` lands the press and its timer then
// finds the token gone; a press made 5 ms earlier still waits for its own
// deadline, on its own composition.

export const TOUCH_BREAK_FALLBACK_MS = 220

export interface TouchImeBreak {
  /** Presses still waiting to land (or to be cancelled). */
  readonly pending: number
  /** Remember a break and arm the fallback for `land`. */
  note: (land: () => void) => void
  /** The buffer is empty: land every outstanding break now. Returns how many. */
  flush: (land: () => void) => number
  /** Drop every intent (blur, send, a dead editor). */
  cancel: () => void
}

/** `schedule` is injected so a test can drive the fallback without real time. */
export function createTouchImeBreak(
  schedule: (run: () => void, ms: number) => void = (run, ms) => {
    window.setTimeout(run, ms)
  }
): TouchImeBreak {
  let nextToken = 0
  const outstanding = new Set<number>()

  return {
    get pending() {
      return outstanding.size
    },
    note(land) {
      nextToken += 1
      const token = nextToken
      outstanding.add(token)

      schedule(() => {
        // An earlier `flush`, a `cancel`, or this press's own `flush` already
        // retired the token: nothing is owed to it. Tokens make that check
        // per-press, so one press's timer cannot land another press's break.
        if (!outstanding.delete(token)) {
          return
        }

        land()
      }, TOUCH_BREAK_FALLBACK_MS)
    },
    flush(land) {
      const count = outstanding.size
      outstanding.clear()

      for (let i = 0; i < count; i += 1) {
        land()
      }

      return count
    },
    cancel() {
      outstanding.clear()
    }
  }
}
