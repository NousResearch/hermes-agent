// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createVoiceAckGate, VOICE_ACK_DELAY_MS, type VoiceAckKind, voiceAckKind } from './voice-acknowledgement'

let tool: null | string
let replyText: boolean
let speak: ReturnType<typeof vi.fn<(kind: VoiceAckKind) => Promise<unknown>>>

function gate() {
  return createVoiceAckGate({ activeTool: () => tool, hasReplyText: () => replyText, speak })
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
  tool = null
  replyText = false
  speak = vi.fn(async (_kind: VoiceAckKind) => true)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('voice acknowledgement', () => {
  it('acknowledges a tool start once, with the line for that kind of tool', async () => {
    const ack = gate()
    ack.arm()
    tool = 'web_search'
    await vi.advanceTimersByTimeAsync(200)

    expect(speak).toHaveBeenCalledExactlyOnceWith('web')

    // A second tool in the same turn and a long wait add nothing.
    tool = 'terminal'
    await vi.advanceTimersByTimeAsync(VOICE_ACK_DELAY_MS * 3)
    expect(speak).toHaveBeenCalledOnce()
    expect(ack.phase()).toBe('played')
  })

  it('acknowledges a silent turn after the delay with the default line', async () => {
    gate().arm()
    await vi.advanceTimersByTimeAsync(VOICE_ACK_DELAY_MS - 150)
    expect(speak).not.toHaveBeenCalled()

    await vi.advanceTimersByTimeAsync(200)
    expect(speak).toHaveBeenCalledExactlyOnceWith('default')
  })

  it('acknowledges a silent turn 700 ms after the submit, not before', async () => {
    gate().arm()
    await vi.advanceTimersByTimeAsync(699)
    expect(speak).not.toHaveBeenCalled()

    await vi.advanceTimersByTimeAsync(1)
    expect(speak).toHaveBeenCalledExactlyOnceWith('default')
  })

  it('never speaks once the model produced reply text, even when a tool starts after it', async () => {
    const ack = gate()
    ack.arm()
    replyText = true
    tool = 'web_search'
    await vi.advanceTimersByTimeAsync(VOICE_ACK_DELAY_MS * 2)

    expect(speak).not.toHaveBeenCalled()
    expect(ack.phase()).toBe('skipped')
  })

  it('a new turn can be acknowledged again', async () => {
    const ack = gate()
    ack.arm()
    tool = 'terminal'
    await vi.advanceTimersByTimeAsync(200)
    ack.reset()
    ack.arm()
    await vi.advanceTimersByTimeAsync(200)

    expect(speak.mock.calls).toEqual([['code'], ['code']])
  })

  it('maps tools to acknowledgement kinds', () => {
    expect(
      ['web_extract', 'browser_navigate', 'terminal', 'execute_code', 'search_files', 'memory', null].map(voiceAckKind)
    ).toEqual(['web', 'web', 'code', 'code', 'code', 'default', 'default'])
  })
})
