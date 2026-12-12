// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { progressInstruction, type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'
import { voiceFinishedNote, voiceProgressNote } from './voice-progress'

// GPT-Live speaks (paraphrases) every `session.commentary.append`; `session.thinking.append` is
// context it may use later without saying it. A Hermes status note must only ever travel as
// thinking, worded as a labelled record, and the result's commentary must be the reply alone.

const handlers: VoiceLiveHandlers = {
  onClosed: () => undefined,
  onDelegation: () => undefined,
  onError: () => undefined
}

async function connected(own: Partial<VoiceLiveHandlers> = {}) {
  const sent: Record<string, unknown>[] = []
  const listeners: Record<string, (event: { data: string }) => void> = {}

  const channel = {
    addEventListener: (type: string, listener: (event: { data: string }) => void) => {
      listeners[type] = listener
    },
    readyState: 'open' as const,
    send: (raw: string) => sent.push(JSON.parse(raw))
  }

  const PeerConnection = class {
    addEventListener = () => undefined
    connectionState = 'new'
    createDataChannel = () => channel
    createOffer = async () => ({})
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\n' }
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [] }) }
  })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      api: vi.fn(async () => ({ ok: true, session: { id: 's1' }, transport: { sdp: 'answer', type: 'answer' } }))
    }
  })

  const session = new VoiceLiveSession({ ...handlers, ...own })
  await session.start([])

  const userSays = (delta: string) =>
    listeners.message({
      data: JSON.stringify({ delta, end_ms: 1, start_ms: 0, type: 'session.input_transcript.delta' })
    })

  const voiceSays = (delta: string) =>
    listeners.message({
      data: JSON.stringify({ delta, end_ms: 1, start_ms: 0, type: 'session.output_transcript.delta' })
    })

  const delegates = (id: string) =>
    listeners.message({
      data: JSON.stringify({
        delegation: { id, target: 'client', type: 'delegation' },
        type: 'session.delegation.created'
      })
    })

  return { delegates, sent, session, userSays, voiceSays }
}

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

const NOTE = voiceProgressNote({
  stepsDone: 4,
  tool: { args: { query: 'reservable restaurants downtown Austin' }, name: 'web_search' }
})

const REPLY = 'Here are three solid downtown options: La Condesa, Roaring Fork and Perry’s Steakhouse.'

const thinking = (sent: Record<string, unknown>[]) => sent.filter(frame => frame.type === 'session.thinking.append')

describe('GPT-Live status notes', () => {
  // Live, GPT-Live answered every thinking append that reached it while idle with an unprompted
  // line ("Still on it…", "That's done."). Notes wait for the user to speak.
  it('a note arriving while idle sends nothing; the newest goes out once when the user starts talking', async () => {
    const { sent, session, userSays } = await connected()

    session.think('d1', 'Status (do not read out): older note.')
    session.think('d1', NOTE!)
    expect(sent).toEqual([])

    userSays('how is')
    userSays(' it going')

    expect(thinking(sent)).toEqual([
      { content: NOTE, delegation_id: 'd1', event_id: 'think_1', type: 'session.thinking.append' }
    ])
  })

  it('the finished note is held the same way and replaces the status note it follows', async () => {
    const { sent, session, userSays } = await connected()
    const finished = voiceFinishedNote('Booked a table at La Condesa for 7 PM.')

    session.think('d1', NOTE!)
    session.think('d1', finished)
    expect(sent).toEqual([])

    userSays('so')

    expect(thinking(sent).map(frame => frame.content)).toEqual([finished])
  })

  it('the spoken progress line still goes out at once, as a thinking instruction', async () => {
    const { sent, session } = await connected()

    session.progress('d1', NOTE)

    expect(sent).toEqual([
      { content: progressInstruction(NOTE), delegation_id: 'd1', event_id: 'think_1', type: 'session.thinking.append' }
    ])
  })

  it('a progress note goes out as a silent thinking item worded as a status record, never as speech', async () => {
    const { sent, session, userSays } = await connected()

    session.think('d1', NOTE!)
    userSays('hey')
    session.progress('d1', NOTE)

    expect(sent[0]).toEqual({
      content:
        'Status (do not read out): the task is still running, nothing is finished; latest: searching the web for ' +
        '"reservable restaurants downtown Austin"; 4 steps taken so far.',
      delegation_id: 'd1',
      event_id: 'think_1',
      type: 'session.thinking.append'
    })
    expect(sent[1]).toMatchObject({ delegation_id: 'd1', type: 'session.thinking.append' })
    expect(sent.filter(frame => frame.type === 'session.commentary.append')).toEqual([])
  })

  it("the result's spoken frame carries only the reply text, whatever notes went before it", async () => {
    const { sent, session, userSays } = await connected()

    session.think('d1', NOTE!)
    userSays('any news')
    session.progress('d1', NOTE)
    session.speak('d1', REPLY)

    expect(sent.filter(frame => frame.type === 'session.commentary.append')).toEqual([
      { content: REPLY, delegation_id: 'd1', event_id: 'say_3', type: 'session.commentary.append' }
    ])
  })
})

describe('GPT-Live corrections it keeps to itself', () => {
  // Live, about half the time GPT-Live answered "Actually, swap Paris for Rome" with "Okay, checking
  // Lisbon, Madrid and Rome" and opened no delegation: the change never reached Hermes, which said
  // the Paris answer or nothing at all.
  it('an utterance with no delegation after a delegated task reaches the hook as an aside, a delegated one does not', async () => {
    vi.useFakeTimers()
    const onDelegation = vi.fn()
    const { delegates, userSays } = await connected({ onDelegation })

    userSays('Check the weekend weather')
    delegates('d1')
    await vi.advanceTimersByTimeAsync(2_000)
    expect(onDelegation.mock.calls.map(([id, , options]) => [id, options])).toEqual([['d1', { utterance: 1 }]])

    userSays('Actually, swap')
    await vi.advanceTimersByTimeAsync(800)
    userSays(' Paris for Rome.')
    await vi.advanceTimersByTimeAsync(1_000)
    expect(onDelegation).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(600)

    expect(onDelegation).toHaveBeenCalledTimes(2)
    expect(onDelegation.mock.calls[1][0]).toBe('d1')
    expect(onDelegation.mock.calls[1][2]).toEqual({
      action: 'aside',
      request: 'Actually, swap Paris for Rome.',
      utterance: 2
    })

    userSays('And add Berlin.')
    delegates('d2')
    await vi.advanceTimersByTimeAsync(2_000)
    expect(onDelegation.mock.calls.map(([id, , options]) => [id, options?.action])).toEqual([
      ['d1', undefined],
      ['d1', 'aside'],
      ['d2', undefined]
    ])
    vi.useRealTimers()
  })

  it('a correction said right after the delegation reaches the task, however soon (review repro: 800 ms)', async () => {
    vi.useFakeTimers()
    const onDelegation = vi.fn()
    const { delegates, userSays } = await connected({ onDelegation })

    userSays('Weekend weather in Lisbon, Madrid and Paris')
    await vi.advanceTimersByTimeAsync(500)
    delegates('d1')
    await vi.advanceTimersByTimeAsync(800)
    userSays(' Actually, swap Paris for Rome.')
    await vi.advanceTimersByTimeAsync(2_000)

    // The delegation was still held for the user's last words: the correction is part of its request.
    expect(onDelegation.mock.calls.map(([id, , options]) => [id, options])).toEqual([['d1', { utterance: 1 }]])
    expect(onDelegation.mock.calls[0][1].map((fragment: { text: string }) => fragment.text).join('')).toBe(
      'Weekend weather in Lisbon, Madrid and Paris Actually, swap Paris for Rome.'
    )

    // Said once the delegation is out, it is its own utterance, an aside to the task.
    userSays('And add Berlin.')
    await vi.advanceTimersByTimeAsync(2_000)
    expect(onDelegation.mock.calls[1]).toEqual([
      'd1',
      expect.any(Array),
      { action: 'aside', request: 'And add Berlin.', utterance: 2 }
    ])
    vi.useRealTimers()
  })
})

describe('GPT-Live delegating at a pause mid-request', () => {
  // hl6: GPT-Live delegated at a 0.6 s pause, so "and save it to a file called hike plan" became a
  // second request (an aside row) instead of part of the first.
  it('a delegation opened while the user may still be talking waits for the rest, which joins its request', async () => {
    vi.useFakeTimers()
    const onDelegation = vi.fn()
    const { delegates, userSays, voiceSays } = await connected({ onDelegation })

    userSays('Find three trails for the better day,')
    await vi.advanceTimersByTimeAsync(700)
    delegates('d1')
    voiceSays("I'll check that.")
    await vi.advanceTimersByTimeAsync(500)
    userSays(' and save it to a file called hike plan.')
    await vi.advanceTimersByTimeAsync(1_400)
    expect(onDelegation).not.toHaveBeenCalled()

    await vi.advanceTimersByTimeAsync(3_000)
    expect(onDelegation).toHaveBeenCalledOnce()
    const [id, context, options] = onDelegation.mock.calls[0]
    expect(id).toBe('d1')
    expect(context.map((fragment: { text: string }) => fragment.text).join('')).toBe(
      'Find three trails for the better day, and save it to a file called hike plan.'
    )
    expect(options).toEqual({ utterance: 1 })
    vi.useRealTimers()
  })

  it("the voice's acknowledgement before the delegation does not split the request (review repro)", async () => {
    vi.useFakeTimers()
    const onDelegation = vi.fn()
    const { delegates, userSays, voiceSays } = await connected({ onDelegation })

    voiceSays('Hi, what can I do for you?')
    await vi.advanceTimersByTimeAsync(2_000)
    userSays('Find three trails,')
    await vi.advanceTimersByTimeAsync(400)
    voiceSays("I'll check the forecast and trails.")
    await vi.advanceTimersByTimeAsync(300)
    delegates('d1')
    await vi.advanceTimersByTimeAsync(500)
    userSays(' and save them to hikeplan.md.')
    await vi.advanceTimersByTimeAsync(4_000)

    expect(onDelegation).toHaveBeenCalledOnce()
    const context = onDelegation.mock.calls[0][1] as { speaker: string; text: string }[]
    // Earlier conversation stays; inside the held utterance only the user's words are the request.
    expect(context.map(fragment => fragment.text).join('')).toBe(
      'Hi, what can I do for you?Find three trails, and save them to hikeplan.md.'
    )
    vi.useRealTimers()
  })

  it('a delegation after the user has gone quiet is handed over at once', async () => {
    vi.useFakeTimers()
    const onDelegation = vi.fn()
    const { delegates, userSays } = await connected({ onDelegation })

    userSays('Check the weekend weather.')
    await vi.advanceTimersByTimeAsync(1_600)
    delegates('d1')

    expect(onDelegation).toHaveBeenCalledOnce()
    vi.useRealTimers()
  })
})

describe('GPT-Live speech read out for Hermes', () => {
  it('is marked relayed from the hand-off until the user speaks or the voice is asked for its own line', async () => {
    const onTranscript = vi.fn<NonNullable<VoiceLiveHandlers['onTranscript']>>()
    const { session, userSays, voiceSays } = await connected({ onTranscript })
    const spoken = () =>
      onTranscript.mock.calls.flatMap(([fragment]) =>
        fragment.speaker === 'assistant' ? [[fragment.text, Boolean(fragment.relayed)]] : []
      )

    voiceSays('On it.')
    session.speak('d1', REPLY)
    voiceSays('Three good options downtown: La Condesa, Roaring Fork and Perry’s.')
    userSays('thanks')
    voiceSays('Happy to help!')
    session.speak('d2', REPLY)
    session.progress('d2', NOTE)
    voiceSays('Still on it.')

    expect(spoken()).toEqual([
      ['On it.', false],
      ['Three good options downtown: La Condesa, Roaring Fork and Perry’s.', true],
      ['Happy to help!', false],
      ['Still on it.', false]
    ])
  })
})
