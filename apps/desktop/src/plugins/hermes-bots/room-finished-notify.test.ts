// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async () => (await import('./group-test-utils')).pluginSdkMock({}))

import { $canonicalRoomLive, holdCanonicalRoomLive, publishCanonicalRoomLive } from './canonical-group-details'
import { translateBotsIn } from './i18n-test-helper'
import { __resetRoomFinishedNotifyForTests } from './room-finished-notify'
import { setPluginCtx } from './shared'

const notify = vi.fn()
const room = { connectionId: 'local', profile: 'default', roomId: 'room-1', roomName: 'Launch plan' }
const idle = { working: false, failed: false, needsYou: false }
const working = { ...idle, working: true }
let release: () => void

beforeEach(() => {
  vi.useFakeTimers()
  setPluginCtx({ i18n: { t: translateBotsIn('en') }, os: { notify } } as never)
  release = holdCanonicalRoomLive(room)
})

afterEach(() => {
  release()
  $canonicalRoomLive.set({})
  setPluginCtx(null)
  __resetRoomFinishedNotifyForTests()
  notify.mockReset()
  vi.useRealTimers()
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
  const unnamed = { ...room, roomId: 'room-2', roomName: undefined }

  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, { ...idle, failed: true, needsYou: true })
  publishCanonicalRoomLive(unnamed, working)
  publishCanonicalRoomLive(unnamed, { ...idle, failed: true })

  expect(notify.mock.calls.map(([input]) => input)).toEqual([
    { title: 'Launch plan finished', body: 'Needs you' },
    { title: 'Group chat finished', body: 'A member failed' }
  ])
})

it('raises one notification per run when a lagging second view repeats the transition', () => {
  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, idle)
  // A second view of the room, one poll behind, still saw the run working.
  vi.advanceTimersByTime(2_000)
  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, idle)
  expect(notify).toHaveBeenCalledTimes(1)

  // A later run is a new one.
  vi.advanceTimersByTime(60_000)
  publishCanonicalRoomLive(room, working)
  publishCanonicalRoomLive(room, idle)
  expect(notify).toHaveBeenCalledTimes(2)
})
