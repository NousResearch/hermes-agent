// @vitest-environment jsdom
// The streamed reply must survive the settle fold when work trails it
// (DT-20261208-171200, REPLY-COLLAPSE). A verify-on-stop pass (or any
// post-answer call) runs after the reply has streamed and sealed: the fold's
// boundary used to swallow the reply bubble whole — it left the transcript
// while the store kept it. This drives the real Thread through that turn.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const createdAt = new Date('2026-08-01T00:00:00.000Z')

const assistantMeta = (custom: Record<string, unknown> = {}) => ({
  unstable_state: null,
  unstable_annotations: [],
  unstable_data: [],
  steps: [],
  custom
})

const verifyCall = {
  type: 'tool-call',
  toolCallId: 'verify-1',
  toolName: 'terminal',
  args: { command: 'pytest -q' },
  argsText: JSON.stringify({ command: 'pytest -q' }),
  result: { output: '1 passed', exit_code: 0 }
} as unknown as ThreadMessage['content'][number]

const REPLY = 'REPLYMARKER the final answer prose the user read while it streamed'

function Harness({ isRunning = false, messages }: { isRunning?: boolean; messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread sessionId="s1" sessionKey="work-fold-settle" />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

const userMsg = {
  id: 'u1',
  role: 'user',
  content: [{ type: 'text', text: 'ship the fix' }],
  attachments: [],
  createdAt,
  metadata: { custom: {} }
} as unknown as ThreadMessage

const replyBubble = (status: ThreadMessage['status']) =>
  ({
    id: 'a-reply',
    role: 'assistant',
    content: [{ type: 'text', text: REPLY }],
    status,
    createdAt,
    metadata: assistantMeta({ rowId: 14 })
  }) as unknown as ThreadMessage

async function settle() {
  await act(async () => {
    await new Promise<void>(resolve => window.setTimeout(resolve, 0))
  })
}

beforeEach(() => {
  window.localStorage.clear()
})

describe('a streamed reply survives a trailing verification call at settle', () => {
  it('keeps the reply in the DOM when the turn settles behind a tool call', async () => {
    const { container, rerender } = render(
      <Harness isRunning messages={[userMsg, replyBubble({ type: 'running' })]} />
    )
    await settle()
    expect(container.textContent).toContain('REPLYMARKER')

    // The reply seals; a verification call follows it while the turn runs.
    const verifying = [
      replyBubble({ type: 'complete', reason: 'stop' }),
      {
        id: 'a-verify',
        role: 'assistant',
        content: [verifyCall],
        status: { type: 'running' },
        createdAt,
        metadata: assistantMeta()
      } as unknown as ThreadMessage
    ]

    rerender(<Harness isRunning messages={[userMsg, ...verifying]} />)
    await settle()
    expect(container.textContent).toContain('REPLYMARKER')

    // The turn settles: the fold computes. The verify call folds into the
    // summary line; the reply must stay painted, not vanish into it.
    const settled = verifying.map(message =>
      message.id === 'a-verify' ? ({ ...message, status: { type: 'complete', reason: 'stop' } } as ThreadMessage) : message
    )

    rerender(<Harness messages={[userMsg, ...settled]} />)
    await settle()

    expect(container.querySelectorAll('[data-slot="aui_turn-work-summary"]')).toHaveLength(1)
    expect(container.textContent).toContain('REPLYMARKER')
  })
})
