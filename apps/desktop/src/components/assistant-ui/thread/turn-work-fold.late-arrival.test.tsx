// @vitest-environment jsdom
// Occurrence-4 shape (DT-20261208-171200): the collapse fired with NO pending
// background event — work arrived AFTER the turn had already settled and the
// reply sat painted. Model: reply settles fully, then a late tool-call bubble
// (gateway background delivery) is injected into the settled transcript; the
// fold recomputes over the grown turn. The reply must stay painted.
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

const lateCall = {
  type: 'tool-call',
  toolCallId: 'late-1',
  toolName: 'execute_code',
  args: { code: 'print("background sweep")' },
  argsText: JSON.stringify({ code: 'print("background sweep")' }),
  result: { output: 'done', exit_code: 0 }
} as unknown as ThreadMessage['content'][number]

const REPLY = 'LATEMARKER a settled reply the user already read'

function Harness({ isRunning = false, messages }: { isRunning?: boolean; messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread sessionId="s1" sessionKey="work-fold-late" />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

const userMsg = {
  id: 'u1',
  role: 'user',
  content: [{ type: 'text', text: 'status' }],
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
    metadata: assistantMeta({ rowId: 21 })
  }) as unknown as ThreadMessage

async function settle() {
  await act(async () => {
    await new Promise<void>(resolve => window.setTimeout(resolve, 0))
  })
}

beforeEach(() => {
  window.localStorage.clear()
})

describe('a settled reply survives a late-arriving work bubble', () => {
  it('keeps the reply painted when the gateway injects work after settle', async () => {
    const { container, rerender } = render(<Harness messages={[userMsg, replyBubble({ type: 'complete', reason: 'stop' })]} />)
    await settle()
    expect(container.textContent).toContain('LATEMARKER')

    // A background lane lands after the reply settled: a new tool-call bubble
    // joins the turn (the gateway delivers it to the open transcript).
    const grown = [
      replyBubble({ type: 'complete', reason: 'stop' }),
      {
        id: 'a-late',
        role: 'assistant',
        content: [lateCall],
        status: { type: 'complete', reason: 'stop' },
        createdAt,
        metadata: assistantMeta()
      } as unknown as ThreadMessage
    ]

    rerender(<Harness messages={[userMsg, ...grown]} />)
    await settle()

    // The fold recomputes across the grown turn; the earlier settled reply
    // must remain in the DOM.
    expect(container.textContent).toContain('LATEMARKER')
  })
})
