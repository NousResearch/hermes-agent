import { beforeEach, describe, expect, it } from 'vitest'

import {
  $connectionSockets,
  _resetConnectionSocketsForTests,
  noteRosterAnswered,
  reportConnectionSocket,
  retireConnectionSocket
} from '@/store/connection-sockets'

describe('connection sockets', () => {
  beforeEach(() => _resetConnectionSocketsForTests())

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

  it('keeps what a socket last said when the roster left that connection resting', () => {
    const socket = {}

    reportConnectionSocket(socket, 'cloud', 'open')
    retireConnectionSocket(socket)

    noteRosterAnswered(Date.now(), [{ connectionId: 'cloud', error: 'timed out', resting: true }])
    expect($connectionSockets.get().cloud).toBe('open')

    noteRosterAnswered(Date.now(), [{ connectionId: 'cloud', error: 'timed out' }])
    expect($connectionSockets.get().cloud).toBeUndefined()
  })
})
