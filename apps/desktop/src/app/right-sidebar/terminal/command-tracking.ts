import { reportTerminalCommand } from './terminals'

// A started command needs a moment to take the terminal from the shell; asking
// later than that also keeps an instant `ls` from flashing through the tab.
const SETTLE_MS = 300
// At most one question per window while output streams. Nothing runs while it is quiet.
const PROBE_THROTTLE_MS = 1000

interface TerminalCommandTrackerOptions {
  getSessionId: () => string | null
  terminalApi: Window['hermesDesktop']['terminal']
}

/** Name the tab after the command in front of its shell. Two events can change that:
 *  Enter (a silent command may start) and output (a prompt came back). */
export function trackTerminalCommand(id: string, { getSessionId, terminalApi }: TerminalCommandTrackerOptions) {
  let timer = 0
  let probedAt = 0

  const probe = () => {
    timer = 0
    probedAt = Date.now()
    const sessionId = getSessionId()

    if (sessionId) {
      void terminalApi
        .foregroundCommand?.(sessionId)
        .then(command => {
          // An answer about an ended shell must not name the next one.
          if (getSessionId() === sessionId) {
            reportTerminalCommand(id, command)
          }
        })
        .catch(() => {
          // Best-effort: the tab keeps the name it has.
        })
    }
  }

  const dispose = () => window.clearTimeout(timer)

  return {
    dispose,
    input: (data: string) => {
      if (data.includes('\r')) {
        dispose()
        timer = window.setTimeout(probe, SETTLE_MS)
      }
    },
    output: () => {
      timer ||= window.setTimeout(probe, Math.max(SETTLE_MS, PROBE_THROTTLE_MS - (Date.now() - probedAt)))
    }
  }
}
