// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  createVoiceAckGate,
  VOICE_ACK_DELAY_MS,
  VOICE_PROGRESS_EVERY_MS,
  VOICE_PROGRESS_QUIET_MS,
  VOICE_PROGRESS_TOOL_MS,
  type VoiceAckKind,
  voiceAckKind
} from './voice-acknowledgement'
import type { VoiceProgressKind } from './voice-progress'

let tool: null | string
let replyText: boolean
let speak: ReturnType<typeof vi.fn<(kind: VoiceAckKind) => Promise<unknown>>>
let speakProgress: ReturnType<typeof vi.fn<(kind: VoiceProgressKind, later: boolean) => Promise<unknown>>>
let speakSteer: ReturnType<typeof vi.fn<() => Promise<unknown>>>

function gate(timing?: Parameters<typeof createVoiceAckGate>[0]['timing']) {
  return createVoiceAckGate({
    activeTool: () => tool,
    hasReplyText: () => replyText,
    speak,
    speakProgress,
    speakSteer,
    timing
  })
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
  tool = null
  replyText = false
  speak = vi.fn(async (_kind: VoiceAckKind) => true)
  speakProgress = vi.fn(async (_kind: VoiceProgressKind, _later: boolean) => true)
  speakSteer = vi.fn(async () => true)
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

  it('a long tool run gets its progress line after 4 s, at most one per 10 s, none once text or a barge came', async () => {
    const ack = gate()
    ack.arm()
    tool = 'web_search'
    await vi.advanceTimersByTimeAsync(200)
    expect(speak).toHaveBeenCalledExactlyOnceWith('web')

    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_TOOL_MS - 400)
    expect(speakProgress).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(400)
    expect(speakProgress).toHaveBeenCalledExactlyOnceWith('search', false)

    // The next tool is long too, but the last line was under 10 s ago.
    tool = 'web_extract'
    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_EVERY_MS - 600)
    expect(speakProgress).toHaveBeenCalledOnce()
    await vi.advanceTimersByTimeAsync(700)
    expect(speakProgress).toHaveBeenLastCalledWith('read', false)

    // The user barged in: nothing more this turn.
    ack.stopWatching()
    tool = 'terminal'
    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_EVERY_MS * 2)
    expect(speakProgress).toHaveBeenCalledTimes(2)
  })

  it('short tools with the model thinking between them still get a progress line once the turn stays quiet', async () => {
    // The live e-bike run: batches of web searches of 1.5-4 s, 4-7 s of model time between them.
    const ack = gate()
    ack.arm()
    await vi.advanceTimersByTimeAsync(VOICE_ACK_DELAY_MS + 100)
    expect(speak).toHaveBeenCalledOnce()

    for (let batch = 0; batch < 3; batch++) {
      tool = 'web_search'
      await vi.advanceTimersByTimeAsync(3_000)
      tool = null
      await vi.advanceTimersByTimeAsync(2_000)
    }

    // 15 s in, no single tool ran 4 s: the quiet alone earns the line, for the newest tool.
    expect(speakProgress).toHaveBeenCalledExactlyOnceWith('search', false)
    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_QUIET_MS - 4_000)
    expect(speakProgress).toHaveBeenCalledOnce()
    await vi.advanceTimersByTimeAsync(4_200)
    expect(speakProgress).toHaveBeenCalledTimes(2)
  })

  it('words that join the running turn get "Got it." at once, and progress lines resume after the barge', async () => {
    const ack = gate()
    ack.arm()
    tool = 'web_extract'
    await vi.advanceTimersByTimeAsync(200)
    expect(speak).toHaveBeenCalledOnce()

    // The user barges in ("make sure it says whether each has a throttle"); the turn takes the words.
    ack.stopWatching()
    ack.steered()
    expect(speakSteer).toHaveBeenCalledOnce()

    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_TOOL_MS + 200)
    expect(speakProgress).toHaveBeenCalledExactlyOnceWith('read', false)
  })

  it('consecutive progress lines are never the same line, even for the same kind of tool', async () => {
    // Chained e-bike run: research ran as two long execute_code calls and both got "Running a command."
    const ack = gate()
    ack.arm()
    tool = 'execute_code'
    await vi.advanceTimersByTimeAsync(200)

    for (let line = 0; line < 3; line++) {
      await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_EVERY_MS + 100)
    }

    const lines = speakProgress.mock.calls.map(call => call.join('|'))
    expect(lines.length).toBeGreaterThanOrEqual(3)
    lines.slice(1).forEach((line, index) => expect(line).not.toBe(lines[index]))
  })

  it('words that join the turn after its reply started speaking get no line over the reply', async () => {
    // Chained e-bike run: "Got it." cut the reply after its first words ("My pick, got it.").
    const ack = gate()
    ack.arm()
    tool = 'web_search'
    await vi.advanceTimersByTimeAsync(200)
    replyText = true
    ack.stopWatching()
    ack.steered()
    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_QUIET_MS * 2)

    expect(speakSteer).not.toHaveBeenCalled()
    expect(speakProgress).not.toHaveBeenCalled()
  })

  it('a steer in a conversation that does not read replies aloud stays silent', async () => {
    const ack = gate()
    ack.arm(true)
    ack.steered()
    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_QUIET_MS * 2)

    expect(speakSteer).not.toHaveBeenCalled()
    expect(speakProgress).not.toHaveBeenCalled()
  })

  it('waits the configured delay for the acknowledgement (voice.acks)', async () => {
    const ack = gate({ ackDelayMs: 2_000 })
    ack.arm()
    await vi.advanceTimersByTimeAsync(VOICE_ACK_DELAY_MS + 100)
    expect(speak).not.toHaveBeenCalled()

    await vi.advanceTimersByTimeAsync(1_300)
    expect(speak).toHaveBeenCalledExactlyOnceWith('default')
  })

  it('takes the progress cadence from the timing override, including a function read per check', async () => {
    let cadence = { progressEveryMs: 25_000, progressQuietMs: 12_000, progressToolMs: 4_000 }
    const ack = gate(() => cadence)
    ack.arm()
    tool = 'terminal'
    await vi.advanceTimersByTimeAsync(200)
    await vi.advanceTimersByTimeAsync(VOICE_PROGRESS_TOOL_MS + 100)
    expect(speakProgress).toHaveBeenCalledOnce()

    // A narrower interval plus the same tool still running: the second line waits for the override.
    cadence = { progressEveryMs: 60_000, progressQuietMs: 12_000, progressToolMs: 4_000 }
    await vi.advanceTimersByTimeAsync(25_100)
    expect(speakProgress).toHaveBeenCalledOnce()
    expect(speakProgress).toHaveBeenCalledWith('code', false)
  })

  it('maps tools to acknowledgement kinds', () => {
    expect(
      ['web_extract', 'browser_navigate', 'terminal', 'execute_code', 'search_files', 'memory', null].map(voiceAckKind)
    ).toEqual(['web', 'web', 'code', 'code', 'code', 'default', 'default'])
  })
})
