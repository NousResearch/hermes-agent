import type { EventEmitter } from 'node:events'

// A Linux desktop session ends Hermes from outside. A shutdown or restart is announced first, and logind waits a few
// seconds for apps that asked it to. A logout only sends signals, often while the display is already going away.
// Electron turns those signals into a normal quit too, but the lost display can end the process before that starts,
// so the exit has to be recorded before anything else.
// macOS asks apps to quit instead, so only the signals matter there: closing the terminal, Ctrl-C or `kill`. The quit
// Electron itself starts for a signal hangs on macOS once the teardown has held it.
export interface SessionEndOptions {
  platform?: NodeJS.Platform
  /** Electron's powerMonitor. Its own types omit the `shutdown` event's argument. */
  powerMonitor: Pick<EventEmitter, 'on'>
  /** The ordinary quit, which may still ask about running chats. */
  quit: () => void
  /** Records the exit and answers that question. Runs before `quit` at every sign of the session ending. */
  settle: (reason: string) => void
  signals?: { on(signal: 'SIGHUP' | 'SIGINT' | 'SIGTERM', listener: () => void): unknown }
}

export function onSessionEnd({
  platform = process.platform,
  powerMonitor,
  quit,
  settle,
  signals = process
}: SessionEndOptions): void {
  if (platform === 'win32') {
    return
  }

  const end = (reason: string) => {
    settle(reason)
    quit()
  }

  if (platform === 'linux') {
    // Electron ignores `shutdown` for logind's delay when it is powerMonitor's very first listener.
    powerMonitor.on('resume', () => undefined)
    powerMonitor.on('shutdown', (event: { preventDefault: () => void }) => {
      event.preventDefault()
      end('system shutdown')
    })
  }

  // `on`, not `once`: with no listener left, a repeated signal would kill Hermes while it quits.
  for (const signal of ['SIGTERM', 'SIGHUP'] as const) {
    signals.on(signal, () => end(signal))
  }

  // Ctrl-C is the user's own quit, not a session end. The terminal and the Wayland launcher each deliver a copy.
  signals.on('SIGINT', quit)
}
