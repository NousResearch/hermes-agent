// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async () => (await import('./group-test-utils')).pluginSdkMock({}))

import { $canonicalRoomLive, holdCanonicalRoomLive, publishCanonicalRoomLive } from './canonical-group-details'
import { translateBotsIn } from './i18n-test-helper'
import { __resetRoomFinishedNotifyForTests, notifyRoomFinished, ROOM_FINISHED_REPEAT_MS } from './room-finished-notify'
import { setPluginCtx } from './shared'

const notify = vi.fn()
const room = { connectionId: 'local', profile: 'default', roomId: 'room-1', roomName: 'Launch plan' }
const idle = { working: false, failed: false, needsYou: false }
const working = { ...idle, working: true }
let release: () => void

beforeEach(() => {
  setPluginCtx({ i18n: { t: translateBotsIn('en') }, os: { notify } } as never)
  release = holdCanonicalRoomLive(room)
})

afterEach(() => {
  release()
  $canonicalRoomLive.set({})
  setPluginCtx(null)
  __resetRoomFinishedNotifyForTests()
  notify.mockReset()
})

it('asks the OS for attention once when a run this window watched ends', () => {
  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, idle)
  publishCanonicalRoomLive(room, idle)

  expect(notify).toHaveBeenCalledTimes(1)
  expect(notify).toHaveBeenCalledWith({ title: 'Launch plan finished', body: 'Settled — nobody had more to say' })
})

it('stays quiet for a room first seen idle, and for one still working', () => {
  publishCanonicalRoomLive(room, idle)
  publishCanonicalRoomLive({ ...room, roomId: 'room-2' }, working)

  expect(notify).not.toHaveBeenCalled()
})

it('says why the run stopped: waiting on the user wins over a failed member', () => {
  const other = { ...room, roomId: 'room-2', roomName: undefined }

  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, { ...idle, failed: true, needsYou: true })
  publishCanonicalRoomLive(other, working)
  publishCanonicalRoomLive(other, { ...idle, failed: true })

  expect(notify.mock.calls.map(([input]) => input)).toEqual([
    { title: 'Launch plan finished', body: 'Needs you' },
    { title: 'Group chat finished', body: 'A member failed' }
  ])
})

it('reads the notification in the current language', () => {
  setPluginCtx({ i18n: { t: translateBotsIn('de') }, os: { notify } } as never)

  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, idle)

  expect(notify).toHaveBeenCalledWith({ title: 'Launch plan ist fertig', body: 'Beendet — niemand hatte mehr zu sagen' })
})

it('lets two views of one room, a poll apart, raise one notification per run', () => {
  notifyRoomFinished('room', 'Launch plan', idle, 1_000)
  notifyRoomFinished('room', 'Launch plan', idle, 3_000)
  notifyRoomFinished('room', 'Launch plan', idle, 1_000 + ROOM_FINISHED_REPEAT_MS)

  expect(notify).toHaveBeenCalledTimes(2)
})

it('never breaks the publishing view when the shell has no OS door or it throws', () => {
  setPluginCtx({ i18n: { t: translateBotsIn('en') } } as never)
  publishCanonicalRoomLive(room, working)
  expect(() => publishCanonicalRoomLive(room, idle)).not.toThrow()

  setPluginCtx({ i18n: { t: translateBotsIn('en') }, os: { notify: () => { throw new Error('no shell') } } } as never)
  publishCanonicalRoomLive(room, working)
  expect(() => publishCanonicalRoomLive(room, idle)).not.toThrow()
  expect($canonicalRoomLive.get()[JSON.stringify(['local', 'default', 'room-1'])]).toEqual(idle)
})
