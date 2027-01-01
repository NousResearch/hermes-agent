import { beforeEach, describe, expect, it } from 'vitest'

import {
  $connectionSockets,
  _resetConnectionSocketsForTests,
  reportConnectionSocket,
  retireConnectionSocket
} from '@/store/connection-sockets'

describe('connection sockets', () => {
  beforeEach(() => _resetConnectionSocketsForTests())

  it('shows a pending dial ahead of a retired open socket, then restores its state on cancellation', () => {
    const previous = {}
    const dialing = {}

    reportConnectionSocket(previous, 'box', 'open')
    retireConnectionSocket(previous)
    reportConnectionSocket(dialing, 'box', 'connecting')
    expect($connectionSockets.get().box).toBe('connecting')

    retireConnectionSocket(dialing)
    expect($connectionSockets.get().box).toBe('open')
  })

  it('publishes connections whose ids match Object.prototype keys', () => {
    reportConnectionSocket({}, 'constructor', 'open')
    reportConnectionSocket({}, 'tostring', 'connecting')
    reportConnectionSocket({}, '__proto__', 'closed')

    const sockets = $connectionSockets.get()

    expect(Object.entries(sockets)).toEqual([
      ['constructor', 'open'],
      ['tostring', 'connecting'],
      ['__proto__', 'closed']
    ])
    expect(Object.getPrototypeOf(sockets)).toBeNull()
    expect($connectionSockets.get().toString).toBeUndefined()
  })

  it('ranks and settles several sockets to a prototype-named connection', () => {
    const dialing = {}

    reportConnectionSocket({}, 'constructor', 'closed')
    reportConnectionSocket(dialing, 'constructor', 'connecting')

    expect(Object.entries($connectionSockets.get())).toEqual([['constructor', 'connecting']])

    retireConnectionSocket(dialing)

    expect(Object.entries($connectionSockets.get())).toEqual([['constructor', 'closed']])
  })
})
