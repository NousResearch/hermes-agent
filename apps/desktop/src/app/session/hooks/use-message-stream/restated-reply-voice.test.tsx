import type { GatewayEventName } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { feedVoiceConversationSpeech } from '@/app/chat/composer/hooks/voice-conversation-speech'
import { type ChatMessage, type ChatMessagePart, collectUnspokenTurnSpeech, textPart } from '@/lib/chat-messages'
import type { SpeechStreamSession } from '@/lib/voice-playback'

import { type GatewayFrame, renderMessageStream } from './test-harness'
import { STREAM_DELTA_FLUSH_MS } from './utils'

// A model that writes its reply, calls a housekeeping tool (memory) and then
// re-sends the same reply as its final answer. The transcript folds the copy
// (at completion, or on reload), but voice conversation feeds every growth of
// the live turn's text to speech, so the re-sent copy was read aloud again.

const SID = 'restated-reply-voice'
const REPLY = 'Sure, I will remember that for next time.'
const MORE = 'Also, your next meeting is at three.'

const toolPart = {
  type: 'tool-call',
  toolCallId: 'm',
  toolName: 'memory',
  args: {},
  result: 'ok'
} as unknown as ChatMessagePart

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

const toolRound = (id: string, name = 'memory'): GatewayFrame[] => [
  ['tool.start', { name, tool_id: id, args: {} }],
  ['tool.complete', { name, tool_id: id, result: 'ok' }]
]

const sealed = (text: string): GatewayFrame[] => [
  ['message.delta', { text }],
  ['message.interim', { text, already_streamed: true }]
]

/** Halves, so the voice feed also reads the re-send while it is still streaming. */
const streamed = (text: string): GatewayFrame[] => [
  ['message.delta', { text: text.slice(0, 12) }],
  ['message.delta', { text: text.slice(12) }]
]

/** Play a turn through the real stream hook and the real voice feed, feeding
 *  speech after every frame the way voice conversation does. Returns what was
 *  spoken before the turn completed (all of it when the frames stop mid-turn),
 *  and what was spoken in all. */
async function speakTurn(frames: GatewayFrame[]): Promise<{ live: string; spoken: string }> {
  vi.useFakeTimers()
  const stream = renderMessageStream(SID)
  const spoken: string[] = []

  const session = {
    append: (text: string) => spoken.push(text),
    finish: () => undefined,
    flush: () => undefined
  } as unknown as SpeechStreamSession

  const responseId = { current: null as string | null }
  const spokenSource = { current: '' }
  const busy = { current: true }
  const pending = () => collectUnspokenTurnSpeech(stream.state(SID).messages, null)
  let live: string | null = null

  for (const [type, payload] of [['message.start', {}], ...frames] as GatewayFrame[]) {
    busy.current = type !== 'message.complete'

    if (!busy.current) {
      live ??= spoken.join('')
    }

    await act(() => stream.handleEvent({ type: type as GatewayEventName, payload, session_id: SID }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(STREAM_DELTA_FLUSH_MS)
    })
    responseId.current ??= pending()?.id ?? null

    if (responseId.current) {
      feedVoiceConversationSpeech({ current: session }, responseId, responseId.current, pending, spokenSource, busy)
    }
  }

  return { live: live ?? spoken.join(''), spoken: spoken.join('') }
}

it.each([
  ['sealed before the tool', [...sealed(REPLY), ...toolRound('m')]],
  ['not sealed before the tool', [['message.delta', { text: REPLY }], ...toolRound('m')]]
] as [string, GatewayFrame[]][])('a reply re-sent after a tool round (%s) is spoken once', async (_label, frames) => {
  const { spoken } = await speakTurn([...frames, ...streamed(REPLY), ['message.complete', { text: REPLY }]])

  expect(spoken.trim()).toBe(REPLY)
})

it.each([
  [
    'a reply that starts with the earlier words',
    [
      ...sealed(REPLY),
      ...toolRound('m'),
      ...streamed(`${REPLY} ${MORE}`),
      ['message.complete', { text: `${REPLY} ${MORE}` }]
    ],
    MORE
  ],
  [
    'commentary repeated before another tool runs',
    [
      ...sealed(REPLY),
      ...toolRound('m'),
      ...sealed(REPLY),
      ['tool.start', { name: 'terminal', tool_id: 't', args: {} }]
    ],
    REPLY
  ]
] as [string, GatewayFrame[], string][])(
  'new words after a tool round are spoken as they arrive: %s',
  async (_label, frames, tail) => {
    const { live } = await speakTurn(frames)

    expect(live.split(REPLY).length - 1).toBe(2)
    expect(live.trim().endsWith(tail)).toBe(true)
  }
)

it('a live voice, which is handed only the text after the last tool, still gets the re-sent reply', () => {
  const parts = [textPart(MORE), toolPart, textPart(REPLY), toolPart, textPart(REPLY)]
  const messages = [{ id: 'a1', role: 'assistant', parts }] as ChatMessage[]

  expect(collectUnspokenTurnSpeech(messages, null, () => false, { answerOnly: true })?.text).toBe(REPLY)
  expect(collectUnspokenTurnSpeech(messages, null)?.text.split(REPLY).length).toBe(2)
})

it('the same answer to two questions is not a re-send', () => {
  const messages = [
    { id: 'a1', role: 'assistant', parts: [textPart(REPLY), toolPart] },
    { id: 'u2', role: 'user', parts: [textPart('And again?')] },
    { id: 'a2', role: 'assistant', parts: [textPart(REPLY)] }
  ] as ChatMessage[]

  const speech = collectUnspokenTurnSpeech(messages, null, message => message.id === 'u2')
  const both = collectUnspokenTurnSpeech([{ id: 'a0', role: 'assistant', parts: [] }, ...messages], 'a0')

  expect(speech?.text).toBe(REPLY)
  expect(both?.text.split(REPLY).length).toBe(3)
})
