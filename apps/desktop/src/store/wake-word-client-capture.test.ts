// Issue #119089: a dead client PCM chain must land the ear in an honest off
// state with the reason visible — not a "listening" toggle that can never fire.
import { beforeEach, describe, expect, it, vi } from 'vitest'

const capture = vi.hoisted(() => ({
  options: null as {
    frameLength?: number
    onError?: (error: Error) => void
  } | null,
  stop: vi.fn()
}))

vi.mock('@/lib/wake-client-capture', () => ({
  startClientWakeCapture: vi.fn(async (options: typeof capture.options) => {
    capture.options = options

    return { active: true, stop: capture.stop }
  })
}))

import { startClientWakeCapture } from '@/lib/wake-client-capture'

import {
  $wakeWord,
  applyWakeStartResult,
  armWakeWord,
  reserveVoiceHandoff,
  resetWakeWordState,
  resumeWakeAfterVoice,
  startWakeWord
} from './wake-word'

const flush = () => new Promise<void>(resolve => setTimeout(resolve, 0))

beforeEach(() => {
  vi.mocked(startClientWakeCapture).mockClear()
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

describe('voice handoff fence', () => {
  const startReply = { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }

  it('an arm still in flight when voice reserves the microphone never opens a browser capture', async () => {
    let reply: (value: unknown) => void = () => undefined

    const request = vi.fn((method: string) =>
      method === 'wake.status'
        ? Promise.resolve({ available: true, listening: false })
        : new Promise(resolve => {
            reply = resolve
          })
    )

    const arming = armWakeWord(request as never)

    await flush()
    reserveVoiceHandoff()
    reply(startReply)
    await arming
    await flush()

    expect(startClientWakeCapture).not.toHaveBeenCalled()
  })

  it('a /wake on style start whose reply lands after the reservation never opens a browser capture', async () => {
    let reply: (value: typeof startReply) => void = () => undefined

    const starting = startWakeWord(
      () =>
        new Promise<typeof startReply>(resolve => {
          reply = resolve
        })
    )

    reserveVoiceHandoff()
    reply(startReply)

    // null tells the caller the reply was fenced, so it must not report or query a start.
    await expect(starting).resolves.toBeNull()
    await flush()

    expect(startClientWakeCapture).not.toHaveBeenCalled()
    expect($wakeWord.get().listening).toBe(false)
  })

  it('a status reply landing after the reservation never dispatches a stale wake.start during arm', async () => {
    let status: (value: unknown) => void = () => undefined

    const request = vi.fn((method: string) =>
      method === 'wake.status'
        ? new Promise(resolve => {
            status = resolve
          })
        : Promise.resolve(startReply)
    )

    const arming = armWakeWord(request as never)

    await flush()
    reserveVoiceHandoff()
    status({ available: true, enabled: true, listening: false })
    await arming

    expect(request.mock.calls.filter(([method]) => method === 'wake.start')).toHaveLength(0)
    expect($wakeWord.get().available).toBe(false)
  })

  it('a status reply landing after the reservation never dispatches a stale wake.start after voice', async () => {
    let status: (value: unknown) => void = () => undefined

    const request = vi.fn((method: string) =>
      method === 'wake.status'
        ? new Promise(resolve => {
            status = resolve
          })
        : Promise.resolve(method === 'wake.start' ? startReply : {})
    )

    const resuming = resumeWakeAfterVoice(request as never)

    await flush()
    reserveVoiceHandoff()
    status({ available: true, enabled: true, listening: false })
    await resuming

    expect(request.mock.calls.filter(([method]) => method === 'wake.start')).toHaveLength(0)
  })

  it('a start whose reply lands in the same generation resolves with the reply', async () => {
    await expect(startWakeWord(() => Promise.resolve(startReply))).resolves.toEqual(startReply)
    expect($wakeWord.get().listening).toBe(true)
  })

  it('a start issued after the reservation opens its capture normally', async () => {
    reserveVoiceHandoff()
    applyWakeStartResult(startReply)
    await flush()

    expect(startClientWakeCapture).toHaveBeenCalledTimes(1)
  })
})
