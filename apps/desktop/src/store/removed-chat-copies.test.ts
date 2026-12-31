import '@/store/removed-chat-copies'

import { afterEach, expect, it, vi } from 'vitest'

import { _resetCoveredSessionRowsForTests, latestCoveredRows } from '@/store/covered-session-rows'
import { setCronSessions, setMessagingSessions, setSessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

afterEach(() => {
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  _resetCoveredSessionRowsForTests()
})

/** How often a refresh with only new row objects reads a row's id, and how often it reads storage. */
function workOf(count: number) {
  let idReads = 0

  const rows = (prefix: string) =>
    Array.from({ length: count }, (_, index) => {
      const row = makeSessionInfo({ connection_id: 'office', message_count: 2 })

      return Object.defineProperty(row, 'id', { enumerable: true, get: () => ((idReads += 1), `${prefix}-${index}`) })
    })

  latestCoveredRows('recents', [], rows('chat'), [])
  latestCoveredRows('messaging', [], rows('telegram'), [])
  setSessions(rows('chat'))
  const next = rows('chat')
  const storage = vi.spyOn(Storage.prototype, 'getItem')
  idReads = 0
  setSessions(next)
  const storageReads = storage.mock.calls.length
  storage.mockRestore()

  return { idReads, storageReads }
}

it('remembers a refreshed list in work that grows with its length, without reading the saved pages', () => {
  const small = workOf(100)
  _resetCoveredSessionRowsForTests()
  const large = workOf(1000)

  expect(small.idReads).toBeGreaterThan(0)
  expect(large.idReads).toBeLessThan(small.idReads * 12)
  expect(large.storageReads).toBe(0)
})
