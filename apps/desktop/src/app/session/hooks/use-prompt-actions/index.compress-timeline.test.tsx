import { cleanup, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { $notifications, clearNotifications } from '@/store/notifications'
import { setMessages, setSessions } from '@/store/session'
import type { SessionMessage } from '@/types/hermes'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID, sessionInfo } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

const toolCall = { id: 'call_1', type: 'function', function: { name: 'terminal', arguments: '{"command":"ls"}' } }

// The chat before /compress: a tool turn, a middle turn, then the latest turn's reply.
const before: SessionMessage[] = [
  { role: 'user', content: 'first prompt', timestamp: 1_000 },
  { role: 'assistant', content: '', tool_calls: [toolCall], timestamp: 1_001 },
  { role: 'tool', content: 'ok', tool_call_id: 'call_1', timestamp: 1_002 },
  { role: 'assistant', content: 'turn one done', timestamp: 1_003 },
  { role: 'user', content: 'middle prompt', timestamp: 1_500 },
  { role: 'assistant', content: 'middle reply', timestamp: 1_501 },
  { role: 'user', content: 'latest prompt', timestamp: 2_000 },
  { role: 'assistant', content: 'latest reply', timestamp: 2_001 }
] as SessionMessage[]

// What session.compress answers: the kept head (first prompt + its tool call), the summary, the kept
// tail. Its rows carry no durable ids, and the summary shifts every position after it.
const after: SessionMessage[] = [
  { role: 'user', content: 'first prompt', timestamp: 1_000 },
  { role: 'assistant', content: '', tool_calls: [toolCall], timestamp: 1_001 },
  { role: 'tool', content: 'ok', tool_call_id: 'call_1', timestamp: 1_002 },
  { role: 'user', content: '[CONTEXT COMPACTION] summary of the middle', timestamp: 1_600 },
  { role: 'user', content: 'latest prompt', timestamp: 2_000 },
  { role: 'assistant', content: 'latest reply', timestamp: 2_001 }
] as SessionMessage[]

// The live transcript as the window holds it: the latest reply streamed in, stamped by the client's clock.
const live = toChatMessages(before).map(message =>
  message.role === 'assistant' && message.timestamp === 2_001 ? { ...message, timestamp: 2_001.3 } : message
)

const texts = (messages: ChatMessage[]) =>
  messages.map(message =>
    message.parts.map(part => (part.type === 'text' ? part.text : part.type === 'tool-call' ? 'tool' : '')).join('+')
  )

beforeEach(() => {
  clearSingleFlightSessionResumeState()
  setSessions(() => [sessionInfo()])
})

afterEach(() => {
  cleanup()
  clearNotifications()
  setMessages([])
  vi.restoreAllMocks()
})

describe('/compress transcript', () => {
  it('keeps the previous turn after its own prompt instead of splicing it into the compressed head', async () => {
    const seeds: Record<string, unknown>[] = []

    const requestGateway = vi.fn(async (method: string) =>
      method === 'session.compress'
        ? ({ removed: 3, summary: { headline: 'Compressed: 8 → 6 messages' }, messages: after } as never)
        : ({} as never)
    )

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        onSeedState={state => seeds.push(state)}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway as never}
        seedMessages={live}
      />
    )

    await handle!.submitText('/compress')

    const final = seeds.findLast(state => Array.isArray(state.messages))?.messages as ChatMessage[]
    const rows = texts(final.filter(message => message.role !== 'system'))

    // Timeline order: the compacted turns, then the summary, then the kept tail, each once.
    expect(rows).toEqual([
      'first prompt',
      'tool+turn one done',
      'middle prompt',
      'middle reply',
      '[CONTEXT COMPACTION] summary of the middle',
      'latest prompt',
      'latest reply'
    ])
  })

  it('the progress notice cancels the running compression', async () => {
    let finish: (value: never) => void = () => {}

    const requestGateway = vi.fn(async (method: string, _params?: Record<string, unknown>, _timeoutMs?: number) =>
      method === 'session.compress' ? await new Promise<never>(resolve => (finish = resolve)) : ({} as never)
    )

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway as never} />
    )

    const sent = handle!.submitText('/compress')
    await waitFor(() => expect($notifications.get().some(item => item.action?.label === 'Cancel')).toBe(true))
    $notifications.get().find(item => item.action?.label === 'Cancel')!.action!.onClick()
    expect(requestGateway).toHaveBeenCalledWith('session.interrupt', { session_id: RUNTIME_SESSION_ID })
    finish({ status: 'noop', summary: { headline: 'Compression cancelled: 4 messages preserved', noop: true } } as never)
    await sent
    expect($notifications.get().map(item => item.message)).toEqual(['Compression cancelled: 4 messages preserved'])
  })
})
