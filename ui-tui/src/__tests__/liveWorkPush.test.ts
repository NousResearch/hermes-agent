import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { LIVE_WORK_BACKSTOP_MS, LIVE_WORK_POLL_MS } from '../app/liveWork.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useMainApp } from '../app/useMainApp.js'

// An idle TUI on a gateway that pushes `live_work.changed` sends no list requests between backstop
// ticks, and re-reads only the lists an event names. Older gateways keep the 1.5 s poll.
let unmount = () => {}
let gw: EventEmitter & { request: ReturnType<typeof vi.fn> }

const LISTS = ['subagent.list', 'process.list', 'session.list']

const takeLists = () => {
  const sent = gw.request.mock.calls.map(([method]) => method as string).filter(method => LISTS.includes(method))
  gw.request.mockClear()

  return sent
}

const push = async (type: string, payload: unknown) => {
  gw.emit('event', { payload, type })
  await vi.advanceTimersByTimeAsync(0)
}

const mount = async (liveWorkEvents: boolean) => {
  gw = Object.assign(new EventEmitter(), {
    attached: true,
    drain: vi.fn(),
    getLogTail: () => '',
    isCanonical: true,
    request: vi.fn(async () => ({}))
  })

  const Harness = () => {
    useMainApp(gw as never)

    return null
  }

  const stream = () => Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

  const stdin = Object.assign(new PassThrough(), {
    isTTY: true,
    ref: () => {},
    setRawMode: () => {},
    unref: () => {}
  })

  const view = renderSync(React.createElement(Harness), {
    patchConsole: false,
    stderr: stream() as never,
    stdin: stdin as never,
    stdout: stream() as never
  })

  unmount = () => {
    view.unmount()
    view.cleanup()
  }

  patchUiState({ gatewayConnected: true, liveWorkEvents, sid: 'mine', storedSid: 'mine-tip' })
  await vi.advanceTimersByTimeAsync(10)
}

beforeEach(() => {
  vi.useFakeTimers()
  resetUiState()
})

afterEach(() => {
  unmount()
  vi.useRealTimers()
  resetUiState()
})

it('reads once, then stays quiet until the backstop', async () => {
  await mount(true)
  expect(new Set(takeLists())).toEqual(new Set(LISTS))
  await vi.advanceTimersByTimeAsync(LIVE_WORK_BACKSTOP_MS - 1000)
  expect(takeLists()).toEqual([])
  await vi.advanceTimersByTimeAsync(1000)
  expect(takeLists()).toEqual(LISTS)
})

it('re-reads only what an event names', async () => {
  await mount(true)
  takeLists()

  await push('live_work.changed', { roster: false, session_ids: ['theirs'] })
  expect(takeLists()).toEqual([])
  await push('live_work.changed', { roster: false, session_ids: ['mine'] })
  expect(takeLists()).toEqual(['subagent.list', 'process.list'])
  await push('live_work.changed', { roster: true, session_ids: [] })
  expect(takeLists()).toEqual(['session.list'])
  await push('live_work.changed', { roster: false })
  expect(takeLists()).toEqual(['subagent.list', 'process.list'])
})

it('re-reads the roster when its own stored row moves', async () => {
  await mount(true)
  takeLists()

  await push('sessions.changed', { changes: [{ profile: 'default', seq: 1, session_ids: ['theirs'] }] })
  expect(takeLists()).toEqual([])

  for (const id of ['mine', 'mine-tip']) {
    await push('sessions.changed', { changes: [{ profile: 'default', seq: 2, session_ids: [id] }] })
    expect(takeLists()).toEqual(['session.list'])
  }
})

it('keeps the 1.5 s poll on a gateway that does not push', async () => {
  await mount(false)
  takeLists()
  await vi.advanceTimersByTimeAsync(3000)
  expect(takeLists()).toEqual([...LISTS, ...LISTS])
})

it('drops a reply older than the one already shown', async () => {
  await mount(true)
  const replies: ((value: unknown) => void)[] = []
  gw.request.mockImplementation(() => new Promise(resolve => replies.push(resolve)))
  await push('live_work.changed', { roster: true, session_ids: [] })
  await push('live_work.changed', { roster: true, session_ids: [] })
  replies[1]!({ sessions: [{ id: 'mine' }, { id: 'theirs' }] })
  await vi.advanceTimersByTimeAsync(0)
  replies[0]!({ sessions: [{ id: 'mine' }] })
  await vi.advanceTimersByTimeAsync(0)
  expect(getUiState().liveSessionCount).toBe(2)
})

it('retries a failed read before the backstop', async () => {
  await mount(true)
  takeLists()
  gw.request.mockRejectedValueOnce(new Error('timed out'))
  await push('live_work.changed', { roster: true, session_ids: [] })
  expect(takeLists()).toEqual(['session.list'])
  await vi.advanceTimersByTimeAsync(LIVE_WORK_POLL_MS)
  expect(takeLists()).toEqual(['session.list'])
  await vi.advanceTimersByTimeAsync(LIVE_WORK_POLL_MS * 2)
  expect(takeLists()).toEqual([])
})

it('takes the capability from each gateway.ready', async () => {
  await mount(false)
  await push('gateway.ready', { live_work_events: true })
  expect(getUiState().liveWorkEvents).toBe(true)
  await push('gateway.ready', {})
  expect(getUiState().liveWorkEvents).toBe(false)
})
