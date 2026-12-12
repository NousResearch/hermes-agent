import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

afterEach(cleanup)

it.each([
  ['slash.exec', { type: 'exec', format: 'markdown' }],
  ['slash.exec', { format: 'markdown' }],
  ['command.dispatch', { type: 'plugin', format: 'markdown' }],
  ['slash.exec', { type: 'exec', format: undefined }],
  ['command.dispatch', { type: 'plugin', format: 'html' }]
])('passes only explicit Markdown reply hints from %s to the system row (%j)', async (via, fields) => {
  const output = '    indented\n\n**Status**\nNext line\n'
  const states: Record<string, unknown>[] = []
  const requestGateway = vi.fn(async (method: string) => {
    if (method === via) {
      return { output, ...fields } as never
    }

    if (method === 'slash.exec') {
      throw new Error('Try command.dispatch')
    }

    return {} as never
  })
  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      onSeedState={state => states.push(state)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
    />
  )

  await handle!.submitText('/probe-report')

  const messages = states.flatMap(state => (state.messages ?? []) as ChatMessage[])
  const row = toRuntimeMessage(messages.find(message => message.role === 'system')!)
  const optedIn = fields.format === 'markdown'
  expect(row.metadata.custom?.slashMarkdown).toEqual(optedIn ? { command: '/probe-report' } : undefined)
  expect(row.content).toEqual([textPart(optedIn ? output : `slash:/probe-report\n${output.trim()}`)])
})
