/**
 * Keyboard transcript navigation, in one place: Shift+↑/↓ scroll a single row, PgUp/PgDn half a
 * viewport, Ctrl+↑/↓ jump turn to turn. The input handler keeps one call site for all three, so a
 * new chord does not grow that (already over-target) handler past the code-health ratchet.
 */

export interface TranscriptKey {
  ctrl: boolean
  downArrow: boolean
  meta: boolean
  pageDown: boolean
  pageUp: boolean
  shift: boolean
  upArrow: boolean
}

/** The slice of the input-handler context the page step needs. */
export interface TranscriptTerminal {
  scrollRef: { current: null | { getViewportHeight(): number } }
  stdout?: null | { rows?: number }
}

/**
 * Ctrl+↑ / Ctrl+↓: previous / next turn. `0` leaves the key to its existing owner — Alt/Option+
 * arrows are tmux's session switching, Shift+arrows already scroll a single row, and plain arrows
 * drive completions and composer history.
 */
export const turnJumpDirection = (key: TranscriptKey): -1 | 0 | 1 =>
  key.ctrl && !key.meta && !key.shift && (key.upArrow || key.downArrow) ? (key.upArrow ? -1 : 1) : 0

/**
 * Run whichever transcript-navigation action the key names and report whether it handled it.
 * Callers must `return` on `true`: the key has been consumed even when the target is absent.
 */
export function handleTranscriptKey(
  key: TranscriptKey,
  jumpTurn: ((direction: -1 | 1) => void) | undefined,
  scroll: (rows: number) => void,
  terminal: TranscriptTerminal
): boolean {
  const jump = turnJumpDirection(key)

  if (jump) {
    jumpTurn?.(jump)

    return true
  }

  if (key.shift && (key.upArrow || key.downArrow)) {
    scroll(key.upArrow ? -1 : 1)

    return true
  }

  if (key.pageUp || key.pageDown) {
    // Half-viewport keeps 50% continuity and stays under Ink's
    // `delta < innerHeight` DECSTBM fast-path threshold.
    const viewport =
      terminal.scrollRef.current?.getViewportHeight() ?? Math.max(6, (terminal.stdout?.rows ?? 24) - 8)
    const step = Math.max(4, Math.floor(viewport / 2))

    scroll(key.pageUp ? -step : step)

    return true
  }

  return false
}
