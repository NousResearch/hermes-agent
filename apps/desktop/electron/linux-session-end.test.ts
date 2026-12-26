import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import { onLinuxSessionEnd } from './linux-session-end'

/** Electron's Linux powerMonitor: it asks logind to wait for a `shutdown` listener, but never for its first listener. */
function fakePowerMonitor() {
  const monitor = new EventEmitter()
  let delaysShutdown = false

  monitor.once('newListener', () => {
    monitor.on('newListener', event => {
      delaysShutdown ||= event === 'shutdown'
    })
  })

  return { monitor, delaysShutdown: () => delaysShutdown }
}

function start(platform: NodeJS.Platform = 'linux') {
  const { monitor, delaysShutdown } = fakePowerMonitor()
  const signals = new EventEmitter()
  const end = vi.fn()
  onLinuxSessionEnd({ end, platform, powerMonitor: monitor, signals })

  return { delaysShutdown, end, monitor, signals }
}

describe('onLinuxSessionEnd', () => {
  it('holds a system shutdown open and ends Hermes before anything is killed', () => {
    const { delaysShutdown, end, monitor } = start()
    const event = { preventDefault: vi.fn() }

    expect(delaysShutdown()).toBe(true)
    monitor.emit('shutdown', event)

    expect(event.preventDefault).toHaveBeenCalledOnce()
    expect(end).toHaveBeenCalledOnce()
  })

  it.each(['SIGTERM', 'SIGHUP'])('ends Hermes on %s, and a repeat cannot kill it while it quits', signal => {
    const { end, signals } = start()

    signals.emit(signal)
    expect(end).toHaveBeenCalledOnce()
    expect(signals.listenerCount(signal)).toBe(1)
  })

  it.each(['darwin', 'win32'] as const)('leaves %s to its own quit events', platform => {
    const { monitor, signals } = start(platform)

    expect([...monitor.eventNames(), ...signals.eventNames()].filter(name => name !== 'newListener')).toEqual([])
  })
})
