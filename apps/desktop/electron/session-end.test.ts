import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import { onSessionEnd } from './session-end'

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
  const calls: string[] = []

  onSessionEnd({
    platform,
    powerMonitor: monitor,
    quit: () => calls.push('quit'),
    settle: () => calls.push('settle'),
    signals
  })

  return { calls, delaysShutdown, monitor, signals }
}

describe('onSessionEnd', () => {
  it('holds a system shutdown open and ends Hermes before anything is killed', () => {
    const { calls, delaysShutdown, monitor } = start()
    const event = { preventDefault: vi.fn() }

    expect(delaysShutdown()).toBe(true)
    monitor.emit('shutdown', event)

    expect(event.preventDefault).toHaveBeenCalledOnce()
    expect(calls).toEqual(['settle', 'quit'])
  })

  describe.each(['linux', 'darwin'] as const)('on %s', platform => {
    it.each(['SIGTERM', 'SIGHUP'])('ends Hermes on %s, and a repeat cannot kill it while it quits', signal => {
      const { calls, signals } = start(platform)

      signals.emit(signal)
      expect(calls).toEqual(['settle', 'quit'])
      expect(signals.listenerCount(signal)).toBe(1)
    })

    it('keeps both copies of a Ctrl-C on the ordinary quit, which may still ask about running chats', () => {
      const { calls, signals } = start(platform)

      signals.emit('SIGINT')
      signals.emit('SIGINT')
      expect(calls).toEqual(['quit', 'quit'])
    })
  })

  it.each(['darwin', 'win32'] as const)('leaves a %s shutdown to the quit the system asks for', platform => {
    expect(start(platform).monitor.listenerCount('shutdown')).toBe(0)
  })

  it('leaves Windows signals alone', () => {
    expect(start('win32').signals.eventNames()).toEqual([])
  })
})
