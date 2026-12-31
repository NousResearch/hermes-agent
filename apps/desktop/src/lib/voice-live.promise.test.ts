// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'
import { promisesWork } from './voice-live-promise'

// GPT-Live sometimes says its hand-off line ("Sure, I'll check that.") and never opens the
// delegation (live take a914m: no `session.delegation.created` for 150 s, the call sat silent).

async function connected() {
  const sent: Record<string, unknown>[] = []
  const delegations: Array<{ aside?: boolean; id: string; prompt: string; utterance?: number }> = []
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

  const handlers: VoiceLiveHandlers = {
    onClosed: () => undefined,
    onDelegation: (id, context, options) => {
      delegations.push({
        id,
        prompt: context
          .filter(fragment => fragment.speaker === 'user')
          .map(fragment => fragment.text)
          .join(''),
        utterance: options?.utterance,
        ...(options?.action === 'aside' && { aside: true })
      })
    },
    onError: () => undefined
  }

  const session = new VoiceLiveSession(handlers)
  await session.start([])

  const emit = (event: Record<string, unknown>) => listeners.message({ data: JSON.stringify(event) })
  const userSays = (delta: string) => emit({ delta, end_ms: 1, start_ms: 0, type: 'session.input_transcript.delta' })
  const voiceSays = (delta: string) => emit({ delta, end_ms: 1, start_ms: 0, type: 'session.output_transcript.delta' })

  const delegates = (id: string) =>
    emit({ delegation: { id, target: 'client', type: 'delegation' }, type: 'session.delegation.created' })

  emit({ session: { id: 's1' }, type: 'session.started' })

  return { delegates, delegations, sent, session, userSays, voiceSays }
}

afterEach(() => {
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

/** a914m's opening: a question the voice answers itself, then a request that needs Hermes. */
async function smallTalkThenRequest(call: Awaited<ReturnType<typeof connected>>) {
  call.userSays("Hey, quick question: what's the tallest mountain in Japan?")
  await vi.advanceTimersByTimeAsync(1_200)
  call.voiceSays('Mount Fuji.')
  await vi.advanceTimersByTimeAsync(3_200)
  call.userSays('Nice. Can you look up the weather at Mount Fuji right now?')
  await vi.advanceTimersByTimeAsync(1_700)
}

describe('GPT-Live: a promised hand-off it never opens', () => {
  it('hands the request to Hermes once, and its result is spoken as the session’s own', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays('Sure, ')
    call.voiceSays("I'll check that.")
    await vi.advanceTimersByTimeAsync(2_900)
    expect(call.delegations).toEqual([])

    await vi.advanceTimersByTimeAsync(200)
    expect(call.delegations).toHaveLength(1)
    expect(call.delegations[0].prompt).toContain('weather at Mount Fuji')
    expect(call.session.activeDelegationId).toBe(call.delegations[0].id)

    call.session.speak(call.delegations[0].id, 'It is about minus 12 degrees and clear at the summit.')
    const said = call.sent.filter(event => event.type === 'session.commentary.append').at(-1)
    expect(said).toMatchObject({
      content: 'It is about minus 12 degrees and clear at the summit.',
      delegation_id: null
    })

    await vi.advanceTimersByTimeAsync(30_000)
    expect(call.delegations).toHaveLength(1)
  })

  it('a delegation GPT-Live opens late, after its line, is the only hand-off', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays('Sure, checking this.')
    await vi.advanceTimersByTimeAsync(2_000)
    call.delegates('item_1')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations.map(delegation => delegation.id)).toEqual(['item_1'])
  })

  it('a delegation GPT-Live opens after the recovery is that request, answered under its id', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(3_100)
    call.delegates('item_late')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations.map(delegation => delegation.id)).toEqual(['recovered_1'])
    call.session.speak('recovered_1', 'Minus 12 and clear.')
    const said = call.sent.filter(event => event.type === 'session.commentary.append').at(-1)
    expect(said).toMatchObject({ content: 'Minus 12 and clear.', delegation_id: 'item_late' })
  })

  it('a late word of the same request keeps the promise the voice already made', async () => {
    vi.useFakeTimers()
    const call = await connected()

    call.userSays('Can you look up the weather at Mount Fuji')
    await vi.advanceTimersByTimeAsync(700)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(300)
    call.userSays(' right now?')
    await vi.advanceTimersByTimeAsync(5_000)

    expect(call.delegations).toHaveLength(1)
    expect(call.delegations[0].prompt).toContain('right now?')
  })

  it('user words before the late hand-off still make one Hermes turn', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(3_100)
    call.userSays('Thanks.')
    await vi.advanceTimersByTimeAsync(800)
    call.delegates('item_late')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations.filter(delegation => !delegation.aside).map(delegation => delegation.id)).toEqual([
      'recovered_1'
    ])
  })

  it('a new request after the recovery is its own Hermes turn', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(3_100)
    call.userSays('Search flights to Rome.')
    await vi.advanceTimersByTimeAsync(600)
    call.delegates('item_new')
    await vi.advanceTimersByTimeAsync(30_000)

    const turns = call.delegations.filter(delegation => !delegation.aside)
    expect(turns.map(delegation => delegation.id)).toEqual(['recovered_1', 'item_new'])
    expect(turns[1].prompt).toContain('Search flights to Rome.')
  })

  it('two late hand-offs for the recovered request both join it', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(3_100)
    call.delegates('item_late')
    await vi.advanceTimersByTimeAsync(1_500)
    call.delegates('item_later')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations.map(delegation => delegation.id)).toEqual(['recovered_1'])
    call.session.speak('recovered_1', 'Minus 12 and clear.')
    const said = call.sent.filter(event => event.type === 'session.commentary.append').at(-1)
    expect(said).toMatchObject({ delegation_id: 'item_later' })
  })

  it('a call hung up before the recovery is due hands nothing to Hermes', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(1_000)
    call.session.close()
    await vi.advanceTimersByTimeAsync(10_000)

    expect(call.delegations).toEqual([])
  })

  it('a question the voice answers itself is never handed to Hermes', async () => {
    vi.useFakeTimers()
    const call = await connected()

    call.userSays('How are you doing today?')
    await vi.advanceTimersByTimeAsync(1_200)
    call.voiceSays("I'm doing well, thanks for asking. How about you?")
    await vi.advanceTimersByTimeAsync(10_000)
    call.userSays('Pretty good. Tell me a fun fact about octopuses.')
    await vi.advanceTimersByTimeAsync(1_700)
    call.voiceSays('Octopuses have three hearts and blue blood.')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations).toEqual([])
  })

  it('a promise said while a task runs (a progress line) starts nothing new', async () => {
    vi.useFakeTimers()
    const call = await connected()

    call.userSays('Find me the three cheapest flights to Rome.')
    await vi.advanceTimersByTimeAsync(600)
    call.delegates('item_1')
    call.voiceSays("I'll find the cheapest flights to Rome.")
    await vi.advanceTimersByTimeAsync(10_000)
    call.userSays('Also, what time is it there?')
    await vi.advanceTimersByTimeAsync(1_700)
    call.voiceSays('Let me check.')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations.map(delegation => delegation.id)).toEqual(['item_1', 'item_1'])
  })

  it('the user speaking again after the promise cancels it: their new words decide', async () => {
    vi.useFakeTimers()
    const call = await connected()

    await smallTalkThenRequest(call)
    call.voiceSays("Sure, I'll check that.")
    await vi.advanceTimersByTimeAsync(1_000)
    call.userSays('Actually never mind.')
    await vi.advanceTimersByTimeAsync(1_700)
    call.voiceSays('No problem.')
    await vi.advanceTimersByTimeAsync(30_000)

    expect(call.delegations).toEqual([])
  })
})

// Replies GPT-Live gave (or plausibly gives) on live takes: hand-off lines vs its own answers.
const PROMISES = [
  "Sure, I'll check that.",
  'Sure, checking this.',
  'Checking the weather at Mount Fuji now.',
  "I'll grab the top three stories from Hacker News.",
  'Let me look that up.',
  "Okay, I'll look into it.",
  "I'm going to pull up your calendar.",
  'On it.',
  'One moment.',
  'Give me a sec.',
  'Sure, looking it up now.',
  "Alright, I'll find the cheapest flights to Rome.",
  "Got it, I'll search for that.",
  'Let me check the forecast for Tokyo.',
  'Hang on, checking.',
  'I’ll fetch the latest scores.',
  "Sure thing, I'll get the time in Lisbon.",
  'Yeah, let me take a look.',
  'Looking into that now.',
  "Okay, I'll run the tests.",
  "Sure, I'll compare Lisbon, Madrid and Rome.",
  'Okay, checking Rome.',
  "Sure, I'll add Berlin and compare all four.",
  "I'll save that to a file.",
  "I'll schedule that.",
  "Okay, I'll send the invite to Sam.",
  "Sure, I'll book a table for two at seven.",
  "I'll write that up as a note."
]

const ANSWERS = [
  'Mount Fuji.',
  "That's Mount Fuji, at about 3,776 meters.",
  "I'm doing well, thanks for asking. How about you?",
  'Octopuses have three hearts and blue blood.',
  'Sure, which city should I check?',
  'I can look that up if you want.',
  'Want me to check the weather there?',
  "It's going to get cold tonight in the mountains, so bring a jacket.",
  'Let me know if you need anything else.',
  'Looking good! Glad that worked out.',
  "You're welcome, anytime.",
  'Seven times eight is fifty-six.',
  "Paris is the capital of France, and it's known for the Eiffel Tower.",
  'Hey there! Nice to hear from you.',
  "Let me think... I'd say the second option is better.",
  "That's done: I'd pick the Aventon Level 3.",
  'Cancelled.',
  'Sounds like a plan.',
  "Of course. A haiku is a three-line poem with five, seven and five syllables, often about nature and the seasons, and it comes from Japan, so I'll check nothing.",
  'No problem.',
  'One moment means a short period of time.',
  "'Checking' is spelled with a c-k.",
  'Checking is what you do before you cash a check.',
  'Which one should I check first, Paris or Rome?',
  'Do you want me to look that up?'
]

// The independent review's probe of #168957 (most read as promises before): questions back,
// promises the voice kept itself, and work the voice does without Hermes.
const REVIEW_ANSWERS = [
  'Hold on, are you asking about today or tomorrow?',
  'One second, did you mean Portland, Oregon?',
  'Let me get this straight: you want Rome first?',
  'Let me check: seven times eight is fifty-six.',
  "Sure, I'll make it simpler: a black hole is very dense.",
  'Checking in on you!',
  'Just a moment ago you said Rome.',
  'Searching for words? Take your time.',
  "Sure, I'll switch to Spanish.",
  "Got it, I'll remember that.",
  "Let me think... it's 3,776 m.",
  'I can check that for you if you like?',
  'Let me make sure I have this right.',
  'Let me get that right, you said Tuesday.',
  'Let me run you through it.',
  'One minute is sixty seconds.',
  'Hold on to that thought, it is a good one.',
  "Okay, I'll keep it short.",
  'Sure, I can look into that if you want?',
  'Let me check, is that the one in Oregon?'
]

// Promises in another language are not recognised (the rule is English-only): no recovery, as before.
const UNRECOGNISED = ['Claro, lo reviso ahora.', 'Je vais vérifier ça.', 'Okay, ich schaue nach.']

describe('promisesWork', () => {
  it.each([...REVIEW_ANSWERS, ...UNRECOGNISED])('reads %j as not waiting on Hermes', reply => {
    expect(promisesWork(reply)).toBe(false)
  })

  it.each(PROMISES)('reads %j as a promise of work', reply => {
    expect(promisesWork(reply)).toBe(true)
  })

  it.each(ANSWERS)('reads %j as the voice answering itself', reply => {
    expect(promisesWork(reply)).toBe(false)
  })
})

it.each([
  ['Wie wird das Wetter morgen in Berlin?', 'Ich schaue nach.', 1],
  ['Wie wird das Wetter morgen in Berlin?', 'Soll ich für dich nachsehen?', 0],
  ['你有什么能力？', '我会写中文。', 0]
])('"%s", answered "%s" with no hand-off, goes to Hermes %i time(s)', async (request, reply, times) => {
  vi.useFakeTimers()
  const call = await connected()

  call.userSays(request)
  await vi.advanceTimersByTimeAsync(1_700)
  call.voiceSays(reply)
  await vi.advanceTimersByTimeAsync(30_000)

  expect(call.delegations.map(delegation => delegation.prompt)).toEqual(Array(times).fill(request))
})
