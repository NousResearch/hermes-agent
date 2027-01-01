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
