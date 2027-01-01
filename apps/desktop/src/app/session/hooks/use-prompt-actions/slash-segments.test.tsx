import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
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

const OUTPUT = '**Title:** my **tea** list'
const SEGMENTS = [{ style: 'strong', text: 'Title:' }, { text: ' my **tea** list' }]

it.each([
  ['a gateway that styles its answer', SEGMENTS, 'Title: my **tea** list'],
  ['an older gateway', undefined, OUTPUT]
])('shows the answer of %s', async (_name, segments, text) => {
  const states: Record<string, unknown>[] = []
  let handle: HarnessHandle | null = null

  await actRender(
    <Harness
      onReady={ready => (handle = ready)}
      onSeedState={state => states.push(state)}
      refreshSessions={async () => undefined}
      requestGateway={async method =>
        (method === 'slash.exec' ? { output: OUTPUT, segments, type: 'exec' } : {}) as never
      }
    />
  )
  await handle!.submitText('/usage')

  const row = states
    .flatMap(state => (state.messages ?? []) as ChatMessage[])
    .find(message => message.role === 'system')!

  const shown = toRuntimeMessage(row)

  expect(shown.content).toMatchObject([{ text: `slash:/usage\n${text}` }])
  expect(shown.metadata.custom?.slashSegments).toEqual(segments)
})
