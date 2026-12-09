import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { clearNotifications } from '@/store/notifications'
import { setCurrentUsage, setMessages, setSessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle, sessionInfo } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

describe('usePromptActions /compress message_uid deduplication', () => {
  beforeEach(() => {
    setSessions(() => [sessionInfo()])
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
    setCurrentUsage({ calls: 0, input: 0, output: 0, total: 0 })
    setMessages([])
    vi.restoreAllMocks()
  })

  it('dedupes carried tail turns across re-minted row_ids and keeps pre-compression turns before SUMMARY', async () => {
    const seeds: Record<string, unknown>[] = []

    const preCompression = toChatMessages([
      { id: 1, role: 'user', content: 'early prompt', message_uid: 'uid-u1', timestamp: 10 },
      { id: 2, role: 'assistant', content: 'early answer', message_uid: 'uid-a1', timestamp: 11 },
      { id: 3, role: 'user', content: 'recent prompt', message_uid: 'uid-u2', timestamp: 12 },
      {
        id: 4,
        role: 'assistant',
        content: '',
        message_uid: 'uid-ac2',
        timestamp: 13,
        tool_calls: [{ id: 'tc-2', type: 'function', function: { name: 'terminal', arguments: '{"command":"pwd"}' } }]
      },
      { id: 5, role: 'tool', tool_call_id: 'tc-2', tool_name: 'terminal', content: '/repo', message_uid: 'uid-t2', timestamp: 14 },
      { id: 6, role: 'assistant', content: 'recent answer', message_uid: 'uid-a2', timestamp: 15 }
    ])

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.compress') {
        return {
          removed: 2,
          summary: { headline: 'Compressed: 6 → 4 messages' },
          // Mirrors WS _history_to_messages output: summary + re-minted carried tail
          // (empty tool-call assistant row omitted; tool + final reply carry message_uid).
          messages: [
            { row_id: 20, role: 'user', text: 'compaction summary body', message_uid: 'uid-summary', timestamp: 20 },
            { row_id: 21, role: 'user', text: 'recent prompt', message_uid: 'uid-u2', timestamp: 12 },
            { role: 'tool', name: 'terminal', tool_call_id: 'tc-2', context: 'pwd', message_uid: 'uid-t2', timestamp: 14 },
            { row_id: 23, role: 'assistant', text: 'recent answer', message_uid: 'uid-a2', timestamp: 15 }
          ]
        } as never
      }

      return {} as never
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        onSeedState={s => seeds.push(s)}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
        seedMessages={preCompression}
      />
    )

    await handle!.submitText('/compress')

    const finalMessages = (seeds[seeds.length - 1]?.messages ?? []) as ChatMessage[]
    const nonSystemTexts = finalMessages
      .filter(message => message.role !== 'system')
      .map(message => chatMessageText(message).trim())

    expect(nonSystemTexts).toEqual([
      'early prompt',
      'early answer',
      'compaction summary body',
      'recent prompt',
      'recent answer'
    ])
  })
})
