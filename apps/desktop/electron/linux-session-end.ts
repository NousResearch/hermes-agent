import type { EventEmitter } from 'node:events'

// A Linux desktop session ends Hermes from outside. A shutdown or restart is announced first, and logind waits a few
// seconds for apps that asked it to. A logout only sends signals, often while the display is already going away.
// Electron turns those signals into a normal quit too, but the lost display can end the process before that starts,
// so `end` has to record the exit as its first step.
export interface LinuxSessionEndOptions {
  /** Runs at every sign of the session ending, so more than once. Must not wait for the user. */
  end: (reason: string) => void
  platform?: NodeJS.Platform
  /** Electron's powerMonitor. Its own types omit the `shutdown` event's argument. */
  powerMonitor: Pick<EventEmitter, 'on'>
  signals?: { on(signal: 'SIGHUP' | 'SIGTERM', listener: () => void): unknown }
}

export function onLinuxSessionEnd({
  end,
  platform = process.platform,
  powerMonitor,
  signals = process
}: LinuxSessionEndOptions): void {
  if (platform !== 'linux') {
    return
  }

  // Electron ignores `shutdown` for logind's delay when it is powerMonitor's very first listener.
  powerMonitor.on('resume', () => undefined)
  powerMonitor.on('shutdown', (event: { preventDefault: () => void }) => {
    event.preventDefault()
    end('system shutdown')
  })

  // `on`, not `once`: with no listener left, a repeated signal would kill Hermes while it quits.
  for (const signal of ['SIGTERM', 'SIGHUP'] as const) {
    signals.on(signal, () => end(signal))
  }
}
