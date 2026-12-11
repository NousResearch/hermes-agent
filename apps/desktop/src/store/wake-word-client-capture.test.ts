// Issue #119089: a dead client PCM chain must land the ear in an honest off
// state with the reason visible — not a "listening" toggle that can never fire.
import { beforeEach, describe, expect, it, vi } from 'vitest'

const capture = vi.hoisted(() => ({
  options: null as {
    frameLength?: number
    onError?: (error: Error) => void
    request: (method: string, params?: Record<string, unknown>) => Promise<unknown>
  } | null,
  stop: vi.fn()
}))

vi.mock('@/lib/wake-client-capture', () => ({
  startClientWakeCapture: vi.fn(async (options: typeof capture.options) => {
    capture.options = options

    return { active: true, stop: capture.stop }
  })
}))

// The window's sockets: `primary` lives as long as the window; `onScreen` is the one the agent
// on screen routes to right now (a pooled secondary when that agent is a named one).
const sockets = vi.hoisted(() => ({ onScreen: null as unknown, primary: null as unknown }))

vi.mock('@/store/gateway', () => ({
  $gateway: { get: () => sockets.onScreen },
  gatewayRouteState: (connectionId: null | string, profile: string) => ({
    gateway: connectionId === null && profile === 'default' ? sockets.primary : null
  }),
  primaryGatewayProfile: () => 'default'
}))

import {
  $wakeWord,
  applyWakeStartResult,
  armWakeWord,
  pauseWakeWord,
  resetWakeWordState,
  toggleWakeWord
} from './wake-word'

const flush = () => new Promise<void>(resolve => setTimeout(resolve, 0))

beforeEach(() => {
  capture.options = null
  capture.stop.mockClear()
  resetWakeWordState()
})

describe('client capture failure surfacing (issue #119089)', () => {
  it('lands the ear off with the reason when the PCM chain dies after arming', async () => {
    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await flush()

    expect($wakeWord.get()).toMatchObject({ listening: true, notice: '' })
    expect(capture.options?.onError).toBeTypeOf('function')

    capture.options?.onError?.(new Error('client wake capture hears only silence'))

    expect(capture.stop).toHaveBeenCalled()
    expect($wakeWord.get()).toMatchObject({
      listening: false,
      notice: 'client wake capture hears only silence'
    })
  })
})

describe('one socket per arm', () => {
  const fakeSocket = () => ({
    request: vi.fn(async (method: string) =>
      method === 'wake.status'
        ? { available: true, enabled: true, listening: false }
        : method === 'wake.start'
          ? { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }
          : { fed: true, paused: true, stopped: true }
    )
  })

  it("arms, feeds, pauses and stops over the window's primary socket whichever agent is on screen", async () => {
    // The backend leases the listener to the transport that sent wake.start and refuses the
    // rest from any other: following the route to an agent's pooled socket left the ear deaf
    // and every re-toggle answered "another surface owns the listener".
    const armed = fakeSocket()
    const other = fakeSocket()
    sockets.primary = armed
    sockets.onScreen = other

    await armWakeWord()
    await flush()
    sockets.onScreen = fakeSocket()
    await capture.options?.request('wake.feed', { pcm: 'AAAA', sample_rate: 16000 })
    await pauseWakeWord()
    await toggleWakeWord()

    expect(armed.request.mock.calls.map(([method]) => method)).toEqual([
      'wake.status',
      'wake.start',
      'wake.feed',
      'wake.pause',
      'wake.stop'
    ])
    expect(other.request).not.toHaveBeenCalled()
    expect($wakeWord.get()).toMatchObject({ listening: false, notice: '' })
  })
})
