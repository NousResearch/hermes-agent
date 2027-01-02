// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useVoiceLiveConversation } from '@/app/chat/composer/hooks/use-voice-live-conversation'

import { type LiveTranscriptFragment, type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'

// The ChatGPT sign-in's call speaks openai/codex's frameless bidi dialect: it rejects every
// `session.*.append` ("Invalid value: 'ses...end'") and sends `input_transcript.added` /
// `output_transcript.added` / `delegation.created` instead of the Live API's `session.*` events.
// The frames below are verbatim from a live gpt-live-1.1-codex call.

const FRAMES = {
  delegation: {
    item: {
      content: [{ text: 'Hey, can you ask Hermes to check what time it is', type: 'input_text' }],
      handoff_id: 'handoff_1',
      id: 'item_EuYPXj7G5hQwJJlx3Shdn',
      target: 'client',
      type: 'delegation'
    },
    type: 'delegation.created'
  },
  user: {
    end_ms: 7600,
    item: { id: 'item_EuYMr8GWQgqtYRXq1EvEK', text: ' Hey', type: 'input_transcript' },
    start_ms: 7400,
    type: 'input_transcript.added'
  },
  voice: {
    end_ms: 12400,
    item: { id: 'item_EuYPXAY8BYcCXBoItKO6Q', text: ' Sure,', type: 'output_transcript' },
    start_ms: 12200,
    type: 'output_transcript.added'
  }
}

function mockPeer(protocol: string | undefined) {
  const sent: Record<string, unknown>[] = []
  const listeners: Record<string, (event: { data: string }) => void> = {}

  const channel = {
    addEventListener: (type: string, listener: (event: { data: string }) => void) => {
      listeners[type] = listener
    },
    close: vi.fn(),
    readyState: 'open' as const,
    send: (raw: string) => sent.push(JSON.parse(raw))
  }

  const PeerConnection = class {
    addEventListener = () => undefined
    close = vi.fn()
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
      api: vi.fn(async () => ({
        ok: true,
        ...(protocol ? { protocol } : {}),
        session: { id: 's1' },
        transport: { sdp: 'answer', type: 'answer' }
      }))
    }
  })

  const receive = (frame: unknown) => listeners.message({ data: JSON.stringify(frame) })

  return { receive, sent }
}

async function connected(protocol: string | undefined, own: Partial<VoiceLiveHandlers> = {}) {
  const { receive, sent } = mockPeer(protocol)
  const session = new VoiceLiveSession({
    onClosed: () => undefined,
    onDelegation: () => undefined,
    onError: () => undefined,
    ...own
  })
  await session.start([])

  return { receive, sent, session }
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('GPT-Live on the ChatGPT sign-in (frameless bidi)', () => {
  it('captions both speakers from the frameless transcript events', async () => {
    const fragments: LiveTranscriptFragment[] = []
    const { receive } = await connected('frameless_bidi', { onTranscript: fragment => fragments.push(fragment) })

    receive(FRAMES.user)
    receive(FRAMES.voice)

    expect(fragments.map(({ speaker, startMs, text }) => ({ speaker, startMs, text }))).toEqual([
      { speaker: 'user', startMs: 7400, text: ' Hey' },
      { speaker: 'assistant', startMs: 12200, text: ' Sure,' }
    ])
  })

  // `repeated`: the tail is lost again on the retry. The voice asks once, then Hermes gets what was
  // heard, so a hand-off that always carries extra words can never stall every request. `settled`: the
  // same, with the retry's hand-off coming only after its words settled as an aside.
  it.each(['missing', 'late', 'repeated', 'settled'])(
    'checks for a %s transcript tail before submitting to Hermes',
    async timing => {
      vi.useFakeTimers()
      const { receive, sent } = mockPeer('frameless_bidi')
      const onSubmit = vi.fn()
      const hook = renderHook(() =>
        useVoiceLiveConversation({
          busy: false,
          consumePendingResponse: vi.fn(),
          enabled: true,
          mode: 'gpt-live',
          onSubmit,
          pendingResponse: () => null,
          seedHistory: () => []
        })
      )
      await act(async () => {
        await hook.result.current.start()
      })

      const first = 'Dime qué día es el 14 de diciembre.'
      const last = ' Usa solo la fecha, no mi agenda.'
      const say = (text: string) => receive({ ...FRAMES.user, item: { ...FRAMES.user.item, text } })
      const handoff = (id: string, text: string) =>
        receive({
          ...FRAMES.delegation,
          item: { ...FRAMES.delegation.item, id, content: [{ type: 'input_text', text }] }
        })

      await act(async () => {
        say(first)
        handoff('one', first + last)
        if (timing === 'late') {
          await vi.advanceTimersByTimeAsync(500)
          say(last)
        }
        await vi.advanceTimersByTimeAsync(2500)
      })

      if (timing !== 'late') {
        expect(onSubmit).not.toHaveBeenCalled()
        expect(sent).toContainEqual(
          expect.objectContaining({
            channel: 'speakable',
            content: [expect.objectContaining({ text: expect.stringMatching(/repeat/i) })],
            delegation_item_id: 'one'
          })
        )
        await act(async () => {
          say(timing === 'missing' ? first + last : first)
          if (timing === 'settled') {
            await vi.advanceTimersByTimeAsync(2000)
          }
          // A paraphrase must not replace or block user words.
          handoff('two', timing === 'missing' ? 'Check the day of the week.' : first + last)
          await vi.advanceTimersByTimeAsync(2500)
        })
      }

      expect(onSubmit).toHaveBeenCalledOnce()
      expect(onSubmit.mock.calls[0][0]).toBe(timing === 'repeated' || timing === 'settled' ? first : first + last)
    }
  )

  /** A call through the real session and hook: who said what, each `text` cut into `size`-character
   *  deltas spread over `ms`, and a hand-off. */
  async function call(onSubmit: (text: string, context: string) => void, onStopWord?: () => void) {
    vi.useFakeTimers()
    const { receive } = mockPeer('frameless_bidi')
    const hook = renderHook(() =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'gpt-live',
        onStopWord,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => []
      })
    )
    await act(async () => {
      await hook.result.current.start()
    })
    const from = Date.now()

    const say = (who: 'user' | 'voice', text: string, size = text.length, ms = 200) =>
      act(async () => {
        const count = Math.ceil(text.length / size)

        for (let i = 0; i < count; i++) {
          await vi.advanceTimersByTimeAsync(ms / count)
          const at = Date.now() - from
          const delta = text.slice(i * size, (i + 1) * size)
          receive({ ...FRAMES[who], end_ms: at, item: { ...FRAMES[who].item, text: delta }, start_ms: at - ms / count })
        }
      })

    const handOff = (id: string) =>
      act(async () => {
        receive({ ...FRAMES.delegation, item: { ...FRAMES.delegation.item, content: [], id } })
        await vi.advanceTimersByTimeAsync(2500)
      })

    return { handOff, say }
  }

  it('a 9-minute dictation whose request never reached Hermes goes whole with the next one', async () => {
    const onSubmit = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue(undefined)
    const { handOff, say } = await call(onSubmit)
    const dictation = Array.from(
      { length: 76 },
      (_, i) => `Sentence ${i + 1}: today was busy, and then we watched a movie together.`
    ).join(' ')
    expect(dictation.length).toBeGreaterThan(5_000)
    expect(dictation.length).toBeLessThan(5_800)

    await say('user', dictation, 2, 9 * 60_000)
    await handOff('one')
    await say('voice', ' Sorry, that did not work.')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6 * 60_000)
    })
    await say('user', ' Save that.')
    await handOff('two')

    expect(onSubmit.mock.calls).toEqual([
      [dictation, `User: ${dictation}`],
      ['Save that.', `User: ${dictation}\nVoice assistant: Sorry, that did not work.\nUser: Save that.`]
    ])
  })

  it('a short exchange sends its request and the words around it, nothing else', async () => {
    const onSubmit = vi.fn()
    const { handOff, say } = await call(onSubmit)

    await say('user', ' Find a table for Friday.', 4)
    await handOff('one')
    await say('voice', ' Which city?')
    await say('user', ' Paris.')
    await handOff('two')

    expect(onSubmit.mock.calls).toEqual([
      ['Find a table for Friday.', 'User: Find a table for Friday.'],
      ['Paris.', 'User: Find a table for Friday.\nVoice assistant: Which city?\nUser: Paris.']
    ])
  })

  it.each([
    {
      ask: 'Check my calendar.',
      old: 'Delete the old drafts, no, never mind.',
      sent: ['Check my calendar.'],
      stops: 0
    },
    { ask: 'Stop.', old: 'I just got back from the grocery store.', sent: [], stops: 1 },
    // While a task runs, the voice answers this one itself.
    { ask: "How's it going?", old: 'Nice day.', sent: [], stops: 0, task: 'Find a table for Friday.' }
  ])('words from before a long silence stay out of "$ask"', async ({ ask, old, sent, stops, task }) => {
    const onSubmit = vi.fn()
    const onStopWord = vi.fn()
    const { handOff, say } = await call(onSubmit, onStopWord)

    if (task) {
      await say('user', ` ${task}`)
      await handOff('one')
    }

    await say('user', ` ${old}`)
    await say('voice', ' Okay.')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30 * 60_000)
    })
    await say('user', ` ${ask}`)
    await handOff('two')
    // "Stop." waits for more words before it ends the call.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(onSubmit.mock.calls.map(([text]) => text)).toEqual([...(task ? [task] : []), ...sent])
    expect(onStopWord).toHaveBeenCalledTimes(stops)
  })

  it('a status question the voice answers never asks for a repeat, whatever words the hand-off adds', async () => {
    vi.useFakeTimers()
    const { receive, sent } = mockPeer('frameless_bidi')
    const onSubmit = vi.fn()
    const hook = renderHook(
      ({ busy }: { busy: boolean }) =>
        useVoiceLiveConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          mode: 'gpt-live',
          onSubmit,
          pendingResponse: () => null,
          seedHistory: () => []
        }),
      { initialProps: { busy: false } }
    )
    await act(async () => {
      await hook.result.current.start()
    })

    const ask = (id: string, said: string, handoffText: string) =>
      act(async () => {
        receive({ ...FRAMES.user, item: { ...FRAMES.user.item, text: said } })
        receive({
          ...FRAMES.delegation,
          item: { ...FRAMES.delegation.item, id, content: [{ type: 'input_text', text: handoffText }] }
        })
        await vi.advanceTimersByTimeAsync(2500)
      })

    await ask('one', 'Plan a hike for the weekend.', 'Plan a hike for the weekend.')
    expect(onSubmit).toHaveBeenCalledOnce()
    hook.rerender({ busy: true })
    await ask('two', 'How far along are you?', 'How far along are you? On the current task.')

    expect(JSON.stringify(sent)).not.toMatch(/repeat the full request/i)
    expect(onSubmit).toHaveBeenCalledOnce()
  })

  it('answers a hand-off on its delegation item, and never sends a session.*.append', async () => {
    const { receive, sent, session } = await connected('frameless_bidi')

    receive(FRAMES.user)
    receive(FRAMES.delegation)
    session.speak(FRAMES.delegation.item.id, 'It is 11:42 PM.')
    session.think(FRAMES.delegation.item.id, 'Hermes is reading the clock.')
    receive(FRAMES.user) // a held note goes out when the user talks
    session.instruct('Keep replies short.')
    session.setMuted(true)

    // The set the call accepts (its own error lists them).
    const accepted = [
      'session.context.append',
      'delegation.context.append',
      'input_audio.pause',
      'input_audio.resume',
      'session.close'
    ]
    const types = sent.map(frame => String(frame.type))
    expect(types.filter(type => !accepted.includes(type))).toEqual([])
    expect(sent).toContainEqual(
      expect.objectContaining({
        channel: 'speakable',
        content: [{ text: 'It is 11:42 PM.', type: 'input_text' }],
        delegation_item_id: FRAMES.delegation.item.id,
        type: 'delegation.context.append'
      })
    )
    expect(sent).toContainEqual(
      expect.objectContaining({
        channel: 'commentary',
        delegation_item_id: FRAMES.delegation.item.id,
        type: 'delegation.context.append'
      })
    )
    expect(sent).toContainEqual(expect.objectContaining({ channel: 'commentary', type: 'session.context.append' }))
    expect(types).toContain('input_audio.pause')
  })

  it('splits a long append at the 500-byte frame limit without cutting a character', async () => {
    const { receive, sent, session } = await connected('frameless_bidi')

    receive(FRAMES.delegation)
    const answer = 'é'.repeat(400)
    session.speak(FRAMES.delegation.item.id, answer)

    const pieces = sent
      .filter(frame => frame.type === 'delegation.context.append')
      .map(frame => (frame.content as { text: string }[])[0].text)

    expect(pieces.join('')).toBe(answer)
    expect(pieces.every(piece => new TextEncoder().encode(piece).length <= 500)).toBe(true)
  })
})

describe('GPT-Live on an API key (Live API events)', () => {
  it('keeps sending the Live API append events', async () => {
    const { receive, sent, session } = await connected(undefined)

    receive({ delegation: { id: 'item_1', target: 'client', type: 'delegation' }, type: 'session.delegation.created' })
    session.speak('item_1', 'It is 11:42 PM.')

    expect(sent).toContainEqual(
      expect.objectContaining({ content: 'It is 11:42 PM.', type: 'session.commentary.append' })
    )
  })
})
