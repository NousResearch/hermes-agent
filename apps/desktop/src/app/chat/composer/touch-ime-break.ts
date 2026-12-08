// A phone keyboard's ↵ doubles as the IME's commit key. Pressed while a word is
// still in the composition buffer, the key commits that word and the line break
// we wanted would be swallowed — which read as "the first press does nothing,
// the second one opens the line". The intent is remembered here and landed once
// the buffer is empty (`flush`, from compositionend), with a fallback for IMEs
// that keep a composition open indefinitely (Gboard), so the key never looks
// dead.
//
// Counted, not a boolean: two Returns inside one fallback window are two lines,
// and a boolean would let the second timer find the flag already cleared by the
// first — two presses, one line.

export const TOUCH_BREAK_FALLBACK_MS = 220

export interface TouchImeBreak {
  /** Outstanding breaks waiting for the buffer to empty. */
  readonly pending: number
  /** Remember a break and arm the fallback for `land`. */
  note: (land: () => void) => void
  /** The buffer is empty: land every outstanding break now. Returns how many. */
  flush: (land: () => void) => number
  /** Drop the intent (blur, send, a dead editor). */
  cancel: () => void
}

/** `schedule` is injected so a test can drive the fallback without real time. */
export function createTouchImeBreak(
  schedule: (run: () => void, ms: number) => void = (run, ms) => {
    window.setTimeout(run, ms)
  }
): TouchImeBreak {
  let pending = 0

  return {
    get pending() {
      return pending
    },
    note(land) {
      pending += 1
      schedule(() => {
        if (pending === 0) {
          return
        }

        pending -= 1
        land()
      }, TOUCH_BREAK_FALLBACK_MS)
    },
    flush(land) {
      const count = pending
      pending = 0

      for (let i = 0; i < count; i += 1) {
        land()
      }

      return count
    },
    cancel() {
      pending = 0
    }
  }
}
