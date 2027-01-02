import type { Terminal } from '@xterm/xterm'

import { isWindowsPlatform } from '@/lib/platform'

import { mainScreenHistory } from './revive-snapshot'

export interface ReviveHistory {
  isReplaying: () => boolean
  /** Settles once the restored history (if any) has been written. */
  ready: Promise<void>
  /** Idempotent; skipped when the server owns the shell and replays it. */
  restore: () => void
  /** The user typed into the new shell: clears are theirs from here on. */
  settle: () => void
  /** Empty rows on a screen the start cleared; they must not use up saved history. */
  unusedRows: () => number
}

// On Windows the console of a new shell can clear the screen while it starts, and
// so can an SSH host after its greeting. Such a clear moves the restored rows into
// the scrollback and leaves the scrollback alone, or the next snapshot loses them.
function protectFromStart(term: Terminal) {
  let cleared = false
  term.options.scrollOnEraseInDisplay = true

  const eraseHandler = term.parser.registerCsiHandler({ final: 'J' }, ([mode]) => {
    cleared ||= mode === 2

    return mode === 3
  })

  return {
    release: () => {
      eraseHandler.dispose()
      term.options.scrollOnEraseInDisplay = false
    },
    wasCleared: () => cleared
  }
}

// Replay last session's scrollback before the fresh shell boots. The process
// is NOT revived — a new shell starts one line below the restored history.
// Stripping the boot gap still applies to the live shell output that follows,
// so the fresh prompt lands flush under the restored block.
export function createReviveHistory(term: Terminal, reviveBuffer: string, isPersistent: () => boolean): ReviveHistory {
  let markHistoryReady: () => void = () => undefined
  // Parser replies to queries inside the replayed bytes are not user input.
  let replaying = false
  let protection: null | ReturnType<typeof protectFromStart> = null
  let settled = false

  const historyReady = new Promise<void>(resolve => {
    markHistoryReady = resolve
  })

  // Browser capability is negotiated by start metadata. Delay local history
  // until then, otherwise the server replay would duplicate it.
  let historyRestored = false

  const restoreHistory = () => {
    if (historyRestored) {
      return
    }

    historyRestored = true

    if (reviveBuffer && !isPersistent()) {
      replaying = true
      term.write(mainScreenHistory(reviveBuffer))
      term.write('\r\n', () => {
        replaying = false
        protection = isWindowsPlatform() ? protectFromStart(term) : null
        markHistoryReady()
      })
    } else {
      markHistoryReady()
    }
  }

  return {
    isReplaying: () => replaying,
    ready: historyReady,
    restore: restoreHistory,
    settle: () => {
      if (protection && !settled) {
        settled = true
        // Behind the start output xterm has queued but not parsed yet.
        term.write('', protection.release)
      }
    },
    unusedRows: () => {
      if (!protection?.wasCleared()) {
        return 0
      }

      const buffer = term.buffer.normal
      let used = term.rows

      while (used > 0 && !buffer.getLine(buffer.baseY + used - 1)?.translateToString(true)) {
        used -= 1
      }

      return term.rows - used
    }
  }
}
