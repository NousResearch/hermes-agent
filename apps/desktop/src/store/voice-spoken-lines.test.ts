// @vitest-environment jsdom
// Voice Chat's spoken lines are display-only captions: kept per voice turn in renderer storage,
// bounded, back after a reload, and shown where they were said.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import { $sessionStates } from './session-states'
import {
  $voiceSpokenLines,
  createDraftSpokenLines,
  migrateVoiceSpokenLines,
  noteVoiceAside,
  recordVoiceSpokenLine,
  VOICE_CALL_TURN,
  VOICE_SPOKEN_LINES_STORAGE_KEY,
  voiceSpokenLineAnchor,
  voiceSpokenLineRecorder,
  voiceSpokenLinesFor,
  voiceTurnId,
  voiceTurnKey
} from './voice-spoken-lines'

beforeEach(() => {
  window.localStorage.clear()
  $voiceSpokenLines.set({})
  $sessionStates.set({})
})

const stored = () => JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) ?? '{}')

/** What another window of the app writes: its own copy of the store, straight to storage. */
function anotherWindowRecords(key: string, text: string) {
  window.localStorage.setItem(
    VOICE_SPOKEN_LINES_STORAGE_KEY,
    JSON.stringify({ ...stored(), [key]: { at: 5, lines: [{ at: 5, placement: 'work', text }] } })
  )
}

interface StateMessage {
  id: string
  role: 'assistant' | 'user'
  submissionId?: string
  text: string
  voiceAside?: true
}

function chatState(storedSessionId: string, messages: StateMessage[]) {
  return {
    ...createClientSessionState(storedSessionId),
    messages: messages.map(({ text, ...message }) => ({ ...message, parts: [{ text, type: 'text' as const }] }))
  }
}

afterEach(() => {
  vi.useRealTimers()
})

describe('voice spoken lines store', () => {
  it('keeps each line under its turn, in order, and brings them back after a reload', async () => {
    recordVoiceSpokenLine('turn-a', 'One moment.', 'work', { at: 1 })
    recordVoiceSpokenLine('turn-a', '  Still researching,\n looking through sources now. ', 'work', { at: 2 })
    recordVoiceSpokenLine('turn-b', 'Got it, adding that.', 'work', { at: 3 })

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), 'turn-a').map(line => line.text)).toEqual([
      'One moment.',
      'Still researching, looking through sources now.'
    ])

    // A reload: a fresh module instance reads the same storage.
    vi.resetModules()
    const reloaded = await import('./voice-spoken-lines')
    const off = reloaded.$voiceSpokenLines.listen(() => undefined)

    expect(reloaded.voiceSpokenLinesFor(reloaded.$voiceSpokenLines.get(), 'turn-b')).toEqual([
      { at: 3, placement: 'work', text: 'Got it, adding that.' }
    ])
    off()
  })

  it('is bounded: the oldest turns fall out, and a turn keeps only its newest lines', () => {
    for (let index = 0; index < 230; index += 1) {
      recordVoiceSpokenLine(`turn-${index}`, `line ${index}`, 'work', { at: index })
    }

    const turns = JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) ?? '{}')

    expect(Object.keys(turns)).toHaveLength(200)
    expect(turns['turn-0']).toBeUndefined()
    expect(turns['turn-229']).toBeDefined()

    for (let index = 0; index < 30; index += 1) {
      recordVoiceSpokenLine('long-turn', `progress ${index}`, 'work', { at: 1_000 + index })
    }

    const lines = voiceSpokenLinesFor($voiceSpokenLines.get(), 'long-turn')

    expect(lines).toHaveLength(24)
    expect(lines.at(-1)?.text).toBe('progress 29')
  })

  it('anchors a line on the prompt row identity that survives the live → stored re-key', () => {
    expect(voiceTurnId('user-1f2e', undefined)).toBe('1f2e')
    expect(voiceTurnId('1765000000-4-user', '1f2e')).toBe('1f2e')

    const working = [
      { id: 'user-old', role: 'user', text: 'earlier question' },
      { id: 'a0', role: 'assistant', text: 'earlier answer' },
      { id: 'user-1f2e', role: 'user', text: 'compare the forecasts' },
      { hidden: true, id: 'aside', role: 'user', text: 'how is it going' },
      { id: 'a1', role: 'assistant', text: '' }
    ]

    expect(voiceSpokenLineAnchor(working)).toEqual({ placement: 'work', turnId: '1f2e' })
    expect(voiceSpokenLineAnchor([...working, { id: 'a2', role: 'assistant', text: 'Lisbon is warmer.' }])).toEqual({
      placement: 'after',
      turnId: '1f2e'
    })
    // Commentary while the turn works, or a reply still streaming, is not its answer yet.
    expect(
      voiceSpokenLineAnchor([...working, { id: 'c1', interim: true, role: 'assistant', text: 'Looking at the tests.' }])
    ).toEqual({
      placement: 'work',
      turnId: '1f2e'
    })
    expect(
      voiceSpokenLineAnchor([...working, { id: 'a2', pending: true, role: 'assistant', text: 'Lisbon is' }])
    ).toEqual({
      placement: 'work',
      turnId: '1f2e'
    })
    expect(voiceSpokenLineAnchor([{ id: 'a', role: 'assistant', text: 'Hi' }])).toBeNull()
  })
})

describe('voice spoken lines across windows', () => {
  it("never drops a line another window saved, even while this window's copy is stale", () => {
    // This window's store gets a subscriber (a chat with captions), then loses it (an empty draft).
    const off = $voiceSpokenLines.listen(() => undefined)
    recordVoiceSpokenLine('chat::turn-a', 'One moment.', 'work', { at: 1 })
    off()

    anotherWindowRecords('chat::turn-b', 'Got it, adding that.')
    recordVoiceSpokenLine('chat::turn-c', 'Checking that now.', 'work', { at: 9 })

    expect(Object.keys(stored()).sort()).toEqual(['chat::turn-a', 'chat::turn-b', 'chat::turn-c'])
  })

  it('a store that gains a subscriber again shows what other windows saved meanwhile', () => {
    vi.useFakeTimers()
    $voiceSpokenLines.listen(() => undefined)()
    // nanostores unmounts a store a moment after its last subscriber leaves.
    vi.advanceTimersByTime(2_000)
    anotherWindowRecords('chat::turn-b', 'Got it, adding that.')
    const off = $voiceSpokenLines.listen(() => undefined)

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), 'chat::turn-b').map(line => line.text)).toEqual([
      'Got it, adding that.'
    ])
    off()
  })
})

describe('voice spoken lines across windows when storage is full', () => {
  it("an unsaved line and another window's line in the same turn both survive the next write", () => {
    recordVoiceSpokenLine('chat::turn-a', 'One moment.', 'work', { at: 1 })
    const setItem = vi.spyOn(window.localStorage, 'setItem').mockImplementationOnce(() => {
      throw new DOMException('full', 'QuotaExceededError')
    })
    recordVoiceSpokenLine('chat::turn-a', 'Still on it.', 'work', { at: 2 })
    setItem.mockRestore()

    // Another window adds to the same turn, then this window saves a different turn.
    window.localStorage.setItem(
      VOICE_SPOKEN_LINES_STORAGE_KEY,
      JSON.stringify({
        ...stored(),
        'chat::turn-a': {
          at: 3,
          lines: [
            { at: 1, placement: 'work', text: 'One moment.' },
            { at: 3, placement: 'after', text: 'Anything else?' }
          ]
        }
      })
    )
    recordVoiceSpokenLine('chat::turn-b', 'Checking that now.', 'work', { at: 4 })

    expect(stored()['chat::turn-a'].lines.map((line: { text: string }) => line.text)).toEqual([
      'One moment.',
      'Still on it.',
      'Anything else?'
    ])
  })
})

describe('voice spoken lines while storage stays full', () => {
  it('keeps only the newest lines per turn in memory', () => {
    const setItem = vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError')
    })

    for (let index = 0; index < 40; index += 1) {
      recordVoiceSpokenLine('chat::long', `progress ${index}`, 'work', { at: index })
    }

    const lines = voiceSpokenLinesFor($voiceSpokenLines.get(), 'chat::long')
    setItem.mockRestore()

    expect(lines).toHaveLength(24)
    expect(lines[0]?.text).toBe('progress 16')
  })
})

describe('voice spoken lines are kept per chat', () => {
  it("a branch's new line stays out of the parent that shares its prompt", () => {
    // Branching copies the prompt rows with their submission ids into the child.
    const prompt = { id: '1765-0-user', role: 'user' as const, submissionId: 'send-1', text: 'Compare the forecasts' }
    const answer = { id: 'a1', role: 'assistant' as const, text: 'Rome is warmer.' }
    $sessionStates.set({ rt1: chatState('parent', [prompt, answer]), rt2: chatState('branch', [prompt, answer]) })

    voiceSpokenLineRecorder('branch')?.('Happy to help!')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('parent', 'send-1'))).toEqual([])
    expect(
      voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('branch', 'send-1')).map(line => line.text)
    ).toEqual(['Happy to help!'])
  })

  it("a line is filed in the chat it began in, under that chat's newest prompt", () => {
    $sessionStates.set({
      rt1: chatState('first', [{ id: 'user-s1', role: 'user', text: 'first chat question' }]),
      rt2: chatState('second', [{ id: 'user-s2', role: 'user', text: 'second chat question' }])
    })

    const show = voiceSpokenLineRecorder('first')
    // The user switched to the second chat before the line was over: it still lands in the first.
    show?.('Still on it.')

    expect(Object.keys(stored())).toEqual([voiceTurnKey('first', 's1')])
    expect(voiceSpokenLineRecorder(null)).toBeNull()
  })

  it("a line said in a fresh draft is filed in the chat the draft's own submission creates", () => {
    const draft = createDraftSpokenLines()

    // "Sure, I'll get on that." is over before the first request has created the chat.
    draft.recorder()("Sure, I'll get on that.")
    const stillSaying = draft.recorder()
    expect(stored()).toEqual({})

    $sessionStates.set({ rtNew: chatState('fresh', [{ id: 'user-s1', role: 'user', text: 'fix the failing test' }]) })
    draft.adopt('fresh')
    stillSaying('Looking at the tests now.')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('fresh', 's1')).map(line => line.text)).toEqual([
      "Sure, I'll get on that.",
      'Looking at the tests now.'
    ])
  })

  it('a draft line is dropped when the user leaves the draft, even for a new chat they start next', () => {
    const draft = createDraftSpokenLines()
    const unfinished = draft.recorder()

    draft.recorder()('One moment.')
    // The user leaves the abandoned draft and sends in another fresh chat.
    draft.abandon()
    unfinished('Still on it.')
    $sessionStates.set({ rt: chatState('other', [{ id: 'user-s9', role: 'user', text: 'something else' }]) })
    draft.adopt('other')

    expect(stored()).toEqual({})
  })

  it("a line in progress across a compression rotation lands under the chat's new stored id", () => {
    $sessionStates.set({ rt1: chatState('before', [{ id: 'user-s1', role: 'user', text: 'long task' }]) })
    const show = voiceSpokenLineRecorder('before')

    // Auto-compression rotates the runtime's stored id while the line is still being said.
    $sessionStates.set({ rt1: { ...$sessionStates.get().rt1!, storedSessionId: 'after' } })
    show?.('Still on it.')

    expect(Object.keys(stored())).toEqual([voiceTurnKey('after', 's1')])
  })

  it('a line storage could not save stays on screen through later reads', () => {
    recordVoiceSpokenLine('chat::turn-a', 'One moment.', 'work', { at: 1 })
    const setItem = vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError')
    })
    recordVoiceSpokenLine('chat::turn-b', 'Got it, adding that.', 'work', { at: 2 })
    setItem.mockRestore()

    recordVoiceSpokenLine('chat::turn-c', 'Checking that now.', 'work', { at: 3 })

    expect(Object.keys($voiceSpokenLines.get()).sort()).toEqual(['chat::turn-a', 'chat::turn-b', 'chat::turn-c'])
    expect(Object.keys(stored()).sort()).toEqual(['chat::turn-a', 'chat::turn-b', 'chat::turn-c'])
  })

  it('keeps the words a user said to the voice as a "You said" line', () => {
    $sessionStates.set({ rt: chatState('chat', [{ id: 'user-s1', role: 'user', text: 'fix it' }]) })

    voiceSpokenLineRecorder('chat')?.('What have you found so far?', 'user')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('chat', 's1'))).toEqual([
      expect.objectContaining({ speaker: 'user', text: 'What have you found so far?' })
    ])
  })

  it('a compression rotation carries the lines to the new stored id', () => {
    recordVoiceSpokenLine(voiceTurnKey('old', 's1'), 'One moment.', 'work', { at: 1 })
    recordVoiceSpokenLine(voiceTurnKey('other', 's2'), 'Elsewhere.', 'work', { at: 2 })

    migrateVoiceSpokenLines('old', 'new')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('new', 's1')).map(line => line.text)).toEqual([
      'One moment.'
    ])
    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('new', 's2'))).toEqual([])
  })
})

describe('voice spoken lines are shown where they were said', () => {
  const prompt = { id: 'user-s1', role: 'user' as const, text: 'Plan a hike this weekend' }

  it('a line held back while the answer arrived still shows before that answer', () => {
    $sessionStates.set({ rt: chatState('chat', [prompt]) })

    // "You said: How far along are you?" begins while the turn works; it is filed a moment later.
    const show = voiceSpokenLineRecorder('chat')
    $sessionStates.set({
      rt: chatState('chat', [prompt, { id: 'a1', role: 'assistant', text: 'Saturday is better.' }])
    })
    show?.('How far along are you?', 'user')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('chat', 's1'))).toEqual([
      expect.objectContaining({ placement: 'work', speaker: 'user', text: 'How far along are you?' })
    ])
  })

  it('a line said after a mid-task question shows after that question, not above it', () => {
    const aside = {
      id: 'user-live-9',
      role: 'user' as const,
      text: 'How far along are you?',
      voiceAside: true as const
    }
    $sessionStates.set({ rt: chatState('chat', [prompt, aside]) })

    voiceSpokenLineRecorder('chat')?.("Still on it, I'm checking the trails.")

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('chat', 's1'))).toEqual([
      expect.objectContaining({ asides: 1, placement: 'work', text: "Still on it, I'm checking the trails." })
    ])
  })

  it('a line said after an aside was sent follows that aside, before its row has shown', () => {
    $sessionStates.set({ rt: chatState('asides', [prompt]) })

    // A live aside is a hidden steer: its row arrives once the backend stores it.
    const refused = noteVoiceAside('asides')
    refused()
    voiceSpokenLineRecorder('asides')?.('Okay.')
    noteVoiceAside('asides')
    voiceSpokenLineRecorder('asides')?.('Still on it, checking the trails.')

    const lines = voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('asides', 's1'))

    expect(lines).toEqual([
      expect.objectContaining({ placement: 'work', text: 'Okay.' }),
      expect.objectContaining({ asides: 1, placement: 'work', text: 'Still on it, checking the trails.' })
    ])
    expect(lines[0]).not.toHaveProperty('asides')
  })

  it('an aside the turn refused never holds back the lines said after the one it kept', () => {
    $sessionStates.set({ rt: chatState('two-asides', [prompt]) })

    const refusedFirst = noteVoiceAside('two-asides')
    noteVoiceAside('two-asides')
    refusedFirst()
    // Only the second aside's row arrives.
    const kept = { id: 'user-live-2', role: 'user' as const, text: 'Make it Sunday.', voiceAside: true as const }
    $sessionStates.set({ rt: chatState('two-asides', [prompt, kept]) })
    voiceSpokenLineRecorder('two-asides')?.('Okay, Sunday.')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('two-asides', 's1'))).toEqual([
      expect.objectContaining({ asides: 1, text: 'Okay, Sunday.' })
    ])
  })

  it("the voice's acknowledgement begun as the request became a prompt row belongs to that request", () => {
    const answered = [prompt, { id: 'a1', role: 'assistant' as const, text: 'Saturday is better.' }]
    $sessionStates.set({ rt: chatState('chat', answered) })

    const show = voiceSpokenLineRecorder('chat')
    $sessionStates.set({
      rt: chatState('chat', [...answered, { id: 'user-s2', role: 'user', text: 'Book a table tonight' }])
    })
    show?.("Sure, I'll find one.")

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('chat', 's1'))).toEqual([])
    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('chat', 's2'))).toEqual([
      expect.objectContaining({ placement: 'work', text: "Sure, I'll find one." })
    ])
  })

  it("a first request's acknowledgement, begun before the chat had a prompt, stays above the answer that beat it", () => {
    $sessionStates.set({ rt: chatState('first-ack', []) })

    const show = voiceSpokenLineRecorder('first-ack')
    $sessionStates.set({
      rt: chatState('first-ack', [prompt, { id: 'a1', role: 'assistant', text: 'Saturday is better.' }])
    })
    show?.("I'll compare the weekend forecasts.")

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('first-ack', 's1'))).toEqual([
      expect.objectContaining({ placement: 'work', text: "I'll compare the weekend forecasts." })
    ])
  })

  it('an acknowledgement begun before its request became a prompt row stays above the answer that beat it', () => {
    const answered = [prompt, { id: 'a1', role: 'assistant' as const, text: 'Saturday is better.' }]
    const request = { id: 'user-s2', role: 'user' as const, text: 'Just your top pick' }
    $sessionStates.set({ rt: chatState('chat', answered) })

    // "Going with just the top pick." begins with the hand-off; Hermes answers before it is filed.
    const show = voiceSpokenLineRecorder('chat')
    $sessionStates.set({
      rt: chatState('chat', [...answered, request, { id: 'a2', role: 'assistant', text: 'My top pick is Shinjuku.' }])
    })
    show?.('Going with just the top pick.')

    expect(voiceSpokenLinesFor($voiceSpokenLines.get(), voiceTurnKey('chat', 's2'))).toEqual([
      expect.objectContaining({ placement: 'work', text: 'Going with just the top pick.' })
    ])
  })
})

describe('a call the voice answered itself', () => {
  it('keeps a long call from its first exchange on, while an ordinary turn stays bounded', () => {
    const call = voiceTurnKey('talk', VOICE_CALL_TURN)

    for (let exchange = 0; exchange < 60; exchange += 1) {
      recordVoiceSpokenLine(call, `question ${exchange}`, 'work', { at: exchange * 2, speaker: 'user' })
      recordVoiceSpokenLine(call, `answer ${exchange}`, 'work', { at: exchange * 2 + 1 })
    }

    const kept = stored()[call].lines.map((line: { text: string }) => line.text)
    expect(kept).toHaveLength(120)
    expect(kept.slice(0, 2)).toEqual(['question 0', 'answer 0'])

    for (let index = 0; index < 40; index += 1) {
      recordVoiceSpokenLine('talk::s1', `progress ${index}`, 'work', { at: 1000 + index })
    }

    expect(stored()['talk::s1'].lines).toHaveLength(24)
  })
})
