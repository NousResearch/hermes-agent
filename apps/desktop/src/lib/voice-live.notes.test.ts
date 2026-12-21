// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useVoiceLiveConversation } from '@/app/chat/composer/hooks/use-voice-live-conversation'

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

function liveChannel() {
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
    value: { getUserMedia: async () => ({ getAudioTracks: () => [], getTracks: () => [] }) }
  })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      api: vi.fn(async () => ({ ok: true, session: { id: 's1' }, transport: { sdp: 'answer', type: 'answer' } }))
    }
  })

  // `start_ms`/`end_ms` are on the call's own clock (GPT-Live's session timeline).
  const userSays = (delta: string, startMs = 0, endMs = 1) =>
    listeners.message({
      data: JSON.stringify({ delta, end_ms: endMs, start_ms: startMs, type: 'session.input_transcript.delta' })
    })

  const voiceSays = (delta: string, startMs = 0, endMs = 1) =>
    listeners.message({
      data: JSON.stringify({ delta, end_ms: endMs, start_ms: startMs, type: 'session.output_transcript.delta' })
    })

  const delegates = (id: string) =>
    listeners.message({
      data: JSON.stringify({ delegation: { id, target: 'client', type: 'delegation' }, type: 'session.delegation.created' })
    })

  return { delegates, sent, userSays, voiceSays }
}

async function connected(own: Partial<VoiceLiveHandlers> = {}) {
  const channel = liveChannel()
  const session = new VoiceLiveSession({ ...handlers, ...own })
  await session.start([])

  return { ...channel, session }
}

afterEach(() => {
  cleanup()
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
    expect(onDelegation.mock.calls[1][2]).toEqual({ action: 'aside', request: 'Actually, swap Paris for Rome.', utterance: 2 })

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
    expect(onDelegation.mock.calls[1]).toEqual(['d1', expect.any(Array), { action: 'aside', request: 'And add Berlin.', utterance: 2 }])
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
  // The call's clock runs 300 ms behind wall time in these tests (transcripts land a beat late).
  const CALL_START = 1_800_000_000_000
  const at = (callMs: number) => vi.setSystemTime(CALL_START + callMs + 300)

  afterEach(() => {
    vi.useRealTimers()
  })

  async function reading() {
    vi.useFakeTimers({ now: CALL_START })
    const onTranscript = vi.fn<NonNullable<VoiceLiveHandlers['onTranscript']>>()
    const call = await connected({ onTranscript })
    const spoken = () =>
      onTranscript.mock.calls.flatMap(([fragment]) =>
        fragment.speaker === 'assistant' ? [[fragment.text, Boolean(fragment.relayed)]] : []
      )

    return { ...call, spoken }
  }

  it('is marked relayed from the hand-off until the user next speaks or the voice is asked for its own line', async () => {
    const { session, spoken, userSays, voiceSays } = await reading()

    at(1_000)
    voiceSays('On it.', 600, 1_000)
    at(2_000)
    session.speak('d1', REPLY)
    at(2_600)
    voiceSays('Three good options downtown: La Condesa, Roaring Fork and Perry’s.', 2_200, 2_600)
    at(3_400)
    userSays('thanks', 3_100, 3_400)
    at(4_000)
    voiceSays('Happy to help!', 3_700, 4_000)
    session.speak('d2', REPLY)
    session.progress('d2', NOTE)
    at(5_000)
    voiceSays('Still on it.', 4_700, 5_000)

    expect(spoken()).toEqual([
      ['On it.', false],
      ['Three good options downtown: La Condesa, Roaring Fork and Perry’s.', true],
      ['Happy to help!', false],
      ['Still on it.', false]
    ])
  })

  // lvf-gpt-02: the voice read Hermes' answer while the transcript of "How's it going?", said before
  // the hand-off, was still landing; the reading was then captioned as the voice's own words.
  it("a late transcript of words said before the hand-off does not make the reading the voice's own", async () => {
    const { session, spoken, userSays, voiceSays } = await reading()

    at(9_400)
    userSays(" How's", 9_000, 9_400)
    at(11_000)
    session.speak('d1', 'Lisbon will be warmest this weekend, with highs around 15 degrees.')
    at(11_300)
    userSays(' it going?', 9_400, 10_200)
    at(11_800)
    voiceSays('Lisbon will be warmest this weekend,', 11_400, 11_800)
    at(13_200)
    userSays(' Great, thanks.', 12_900, 13_200)
    at(13_700)
    voiceSays('Glad it helps!', 13_400, 13_700)

    expect(spoken()).toEqual([
      ['Lisbon will be warmest this weekend,', true],
      ['Glad it helps!', false]
    ])
  })
})

describe('GPT-Live results handed over while it is reading', () => {
  // lvf-s3-01: an append that reached GPT-Live while it was already voicing the previous one was
  // acknowledged but never said, so the Rome answer the user had asked for never played.
  afterEach(() => {
    vi.useRealTimers()
  })

  it('wait until the voice has finished its reading, then go out together, each said once', async () => {
    vi.useFakeTimers()
    const { sent, session, voiceSays } = await connected()
    const said = () => sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)

    session.speak('d1', 'Lisbon remains the warmest this weekend, reaching about 15 degrees.')
    // Handed over before the voice started on the first: it joins that reading.
    session.speak('d1', 'Rome should reach about 14 degrees.')
    await vi.advanceTimersByTimeAsync(600)
    voiceSays('Lisbon remains the warmest')
    session.speak('d1', 'Madrid will reach about 11 degrees.')
    session.speak('d1', 'Saturday is the warmer day.')
    await vi.advanceTimersByTimeAsync(400)
    voiceSays(' this weekend, and Rome about 14.')
    await vi.advanceTimersByTimeAsync(400)

    expect(said()).toEqual([
      'Lisbon remains the warmest this weekend, reaching about 15 degrees.',
      'Rome should reach about 14 degrees.'
    ])

    await vi.advanceTimersByTimeAsync(800)

    expect(said()).toEqual([
      'Lisbon remains the warmest this weekend, reaching about 15 degrees.',
      'Rome should reach about 14 degrees.',
      'Madrid will reach about 11 degrees. Saturday is the warmer day.'
    ])

    await vi.advanceTimersByTimeAsync(5_000)
    expect(said()).toHaveLength(3)
  })

  // Greptile on #168915: words over the reading (a status question) do not replace the task, so the
  // rest of the answer still goes out once the voice is quiet; a replacement drops it (tests below).
  it('text queued behind a reading still goes out after the user asks how it is going', async () => {
    vi.useFakeTimers()
    const { delegates, sent, session, userSays, voiceSays } = await connected()
    const said = () => sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)

    delegates('d1')
    session.speak('d1', 'Paris reaches 11 degrees.')
    await vi.advanceTimersByTimeAsync(300)
    voiceSays('Paris reaches')
    session.speak('d1', 'Madrid reaches 12 degrees.')
    userSays("How's it going?", 5_000, 6_000)
    await vi.advanceTimersByTimeAsync(3_000)

    expect(said()).toEqual(['Paris reaches 11 degrees.', 'Madrid reaches 12 degrees.'])
  })

  async function busyReading(onAside: () => Promise<boolean>) {
    vi.useFakeTimers()
    const { delegates, sent, userSays, voiceSays } = liveChannel()
    const said = () => sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)
    const onSubmit = vi.fn()
    let text = ''
    const hook = renderHook(({ busy }) =>
      useVoiceLiveConversation({
        busy,
        consumePendingResponse: () => { text = '' },
        enabled: true,
        onAside,
        onSubmit,
        pendingResponse: () => text
          ? { bubbles: [{ correction: 0, id: 'm1', text }], corrections: 0, id: 'm1', pending: true, text }
          : null,
        seedHistory: () => []
      }), { initialProps: { busy: false } })

    await act(async () => { await hook.result.current.start() })
    await act(async () => {
      userSays('Compare Paris and Madrid for me.', 1, 400)
      delegates('d1')
      await vi.advanceTimersByTimeAsync(2_200)
    })
    hook.rerender({ busy: true })
    await act(async () => {
      text = 'First up is Paris. Paris'
      await vi.advanceTimersByTimeAsync(1_200)
      voiceSays('First up is Paris.', 2_200, 2_400)
      text = 'First up is Paris. Paris reaches eleven degrees. Madrid'
      await vi.advanceTimersByTimeAsync(250)
      userSays('Actually, swap Paris for Rome.', 3_000, 3_500)
    })

    return { settle: () => { text = ''; hook.rerender({ busy: false }) }, append: (delta: string) => { text += delta }, onSubmit, said, userSays }
  }

  it('keeps new stream chunks held when the first of two pending corrections expires', async () => {
    const onAside = vi.fn(async () => {
      await new Promise(resolve => window.setTimeout(resolve, 6_000))

      return false
    }).mockImplementationOnce(() => new Promise<boolean>(() => {}))
    const { append, onSubmit, said, settle, userSays } = await busyReading(onAside)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000)
      userSays('Actually, swap Madrid for Lisbon.', 6_000, 6_500)
      // At +9700 the first decision expired (+9500), but the second refuses only at +10500.
      await vi.advanceTimersByTimeAsync(6_700)
      append(' reaches twelve degrees. Berlin')
      await vi.advanceTimersByTimeAsync(400)
    })
    expect(onAside).toHaveBeenCalledTimes(2)
    expect(onSubmit).toHaveBeenCalledOnce()
    expect(said()).toEqual(['First up is Paris.'])
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000) })
    expect(onSubmit).toHaveBeenCalledOnce()
    expect(said()[0]).toBe('First up is Paris.')
    settle()
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
    expect(onSubmit).toHaveBeenCalledTimes(2)
  })

  it.each([false, true])('holds the busy reply until aside refusal (intervening status: %s)', async status => {
    const onAside = vi.fn(async () => {
      await new Promise(resolve => window.setTimeout(resolve, status ? 4_000 : 800))

      return false
    })
    const { onSubmit, said, settle, userSays } = await busyReading(onAside)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_000)
      if (status) {
        userSays('How is it going?', 5_000, 5_500)
        await vi.advanceTimersByTimeAsync(3_000)
      }
    })
    expect(onAside).toHaveBeenCalledOnce()
    expect(said()).toEqual(['First up is Paris.'])
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000) })
    expect(onSubmit).toHaveBeenCalledOnce()
    expect(said()[0]).toBe('First up is Paris.')
    settle()
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
    expect(onSubmit).toHaveBeenCalledTimes(2)
  })

  it('holds a queued reading through the last correction fragment and the aside decision', async () => {
    vi.useFakeTimers()
    const { delegates, sent, session, userSays, voiceSays } = await connected({
      onDelegation: async (_id, _context, options) => {
        if (options?.action === 'aside') {
          await new Promise(resolve => window.setTimeout(resolve, 300))
          session.dropQueuedSpeech()
          session.speak('d1', 'Rome reaches 15 degrees.')
        }
      }
    })
    const said = () => sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)

    delegates('d1')
    session.speak('d1', 'Starting with Paris.')
    voiceSays('Starting with Paris.')
    session.speak('d1', 'Paris reaches 11 degrees.')
    userSays('Actually, swap Paris', 500, 1_000)
    await vi.advanceTimersByTimeAsync(1_000)
    expect(said()).toEqual(['Starting with Paris.'])
    userSays(' for Rome.', 1_100, 1_500)
    await vi.advanceTimersByTimeAsync(1_700)
    expect(said()).toEqual(['Starting with Paris.'])

    await vi.advanceTimersByTimeAsync(3_000)
    expect(said()).toEqual(['Starting with Paris.', 'Rome reaches 15 degrees.'])
  })

  it.each(['timeout', 'delegation', 'utterance', 'replacement'])('bounds a stuck aside: %s', async reason => {
    vi.useFakeTimers()
    const { delegates, sent, session, userSays, voiceSays } = await connected({
      onDelegation: (_id, _context, options) => {
        if (options?.request === 'Actually, swap Paris for Rome.') {
          return new Promise<void>(() => {})
        }
      }
    })
    const said = () => sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)

    delegates('d1')
    session.speak('d1', 'First.')
    voiceSays('First.')
    session.speak('d1', 'Old.')
    userSays('Actually, swap Paris for Rome.')
    await vi.advanceTimersByTimeAsync(1_600)
    expect(said()).toEqual(['First.'])

    if (reason === 'utterance') {
      userSays("How's it going?")
    }
    if (reason === 'delegation') {
      delegates('d2')
    } else if (reason === 'replacement') {
      // A replacement can reuse d1. Its speech must not be held by the old decision.
      session.dropQueuedSpeech()
    } else {
      await vi.advanceTimersByTimeAsync(8_000)
    }
    session.speak(reason === 'delegation' ? 'd2' : 'd1', 'Fresh.')
    await vi.advanceTimersByTimeAsync(200)
    await vi.advanceTimersByTimeAsync(3_000)
    expect(said()).toEqual(reason === 'delegation' ? ['First.', 'Old.', 'Fresh.'] : ['First.', 'Fresh.'])
  })

  it('a new delegation preserves commentary already queued for the previous answer', async () => {
    vi.useFakeTimers()
    const { delegates, sent, session, voiceSays } = await connected()

    delegates('d1')
    session.speak('d1', 'Paris reaches 11 degrees.')
    await vi.advanceTimersByTimeAsync(300)
    voiceSays('Paris reaches')
    session.speak('d1', 'Madrid reaches 12 degrees.')
    delegates('d2')
    await vi.advanceTimersByTimeAsync(3_000)

    expect(sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)).toEqual([
      'Paris reaches 11 degrees.',
      'Madrid reaches 12 degrees.'
    ])
  })

  it('a replaced request drops what is still queued for the voice', async () => {
    vi.useFakeTimers()
    const { sent, session, voiceSays } = await connected()

    session.speak('d1', 'First.')
    await vi.advanceTimersByTimeAsync(300)
    voiceSays('First.')
    session.speak('d1', 'Second.')
    session.dropQueuedSpeech()
    await vi.advanceTimersByTimeAsync(3_000)

    expect(sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)).toEqual(['First.'])
  })

  it('nothing queued goes out after the call is closed', async () => {
    vi.useFakeTimers()
    const { sent, session, voiceSays } = await connected()

    session.speak('d1', 'First.')
    await vi.advanceTimersByTimeAsync(300)
    voiceSays('First.')
    session.speak('d1', 'Second.')
    session.close()
    await vi.advanceTimersByTimeAsync(3_000)

    const closeAt = sent.findIndex(frame => frame.type === 'session.close')
    expect(closeAt).toBeGreaterThan(-1)
    expect(sent.slice(closeAt).filter(frame => frame.type === 'session.commentary.append')).toEqual([])
  })

  it("a reading the voice never started does not hold a result behind the voice's own later words", async () => {
    vi.useFakeTimers()
    const { sent, session, voiceSays } = await connected()

    session.speak('d1', 'First.')
    await vi.advanceTimersByTimeAsync(3_000)
    voiceSays('Anything else I can check?')
    session.speak('d1', 'Second.')

    expect(sent.filter(frame => frame.type === 'session.commentary.append').map(frame => frame.content)).toEqual([
      'First.',
      'Second.'
    ])
  })
})
