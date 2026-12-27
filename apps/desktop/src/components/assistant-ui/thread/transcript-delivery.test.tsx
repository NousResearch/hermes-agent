import { AssistantRuntimeProvider, type ThreadMessage } from '@assistant-ui/react'
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { sealAcceptedCorrection } from '@/app/session/hooks/use-prompt-actions/rewind'
import { registry } from '@/contrib/registry'
import { TRANSCRIPT_DELIVERY_AREA, type TranscriptDeliveryContribution } from '@/lib/chat-delivery'
import { type ChatMessage, textPart, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))

stubThreadEnvironment()
afterEach(cleanup)

function Transcript({ messages }: { messages: ChatMessage[] }) {
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: useRuntimeMessageRepository(messages),
    isRunning: true,
    onNew: async () => {}
  })

  return <AssistantRuntimeProvider runtime={runtime}><Thread /></AssistantRuntimeProvider>
}

it('decorates the actual rows by session and receipt, before or after the ack, without matching words', async () => {
  const stream = renderMessageStream('here')
  const initial = createClientSessionState('here', ['a', 'b'].map(id => ({ id, role: 'user', parts: [textPart('same')] })))
  stream.states.set('here', sealAcceptedCorrection(initial, 'a', 'steer', { status: 'queued', correction_id: 's1' }))
  const apply = (session_id: string, ...ids: string[]) => {
    const event = { session_id, type: 'correction.applied', payload: { correction_ids: ids } }
    act(() => stream.handleEvent(event as unknown as GatewayEvent))
  }

  apply('elsewhere', 's1')
  apply('', 's1')
  apply('here', 'r2')
  stream.states.set('here', sealAcceptedCorrection(stream.state(), 'b', 'interrupt', { status: 'redirected', correction_id: 'r2' }))
  act(() => stream.handleEvent({ session_id: 'here', type: 'btw.complete', payload: { task_id: 'b1', text: 'answer' } }))
  const view = render(<Transcript messages={stream.state().messages} />)
  expect(view.container.textContent).toContain('answer')
  const dispose = registry.register({
    id: 'test:delivery',
    source: 'plugin:test',
    area: TRANSCRIPT_DELIVERY_AREA,
    data: {
      render: ({ role, followUp, applied, pending }) => (
        <span>{role}:{followUp}:{applied ? 'applied' : pending ? 'pending' : 'unknown'}</span>
      )
    } satisfies TranscriptDeliveryContribution
  })
  try {
    expect((await view.findByText('user:steer:pending')).closest('[data-role="user"]')).not.toBeNull()
    expect(view.getByText('user:redirect:applied')).toBeTruthy()
    expect(view.getByText('system:btw:unknown').closest('[data-role="system"]')).not.toBeNull()
    apply('here', 's1', 'r2')
    view.rerender(<Transcript messages={stream.state().messages} />)
    await waitFor(() => expect(view.getByText('user:steer:applied')).toBeTruthy())
  } finally {
    dispose()
  }
})

it('restores only known user actions and explicit confirmation, never matching text', () => {
  const messages = toChatMessages([
    { role: 'user', content: 'steer: words' },
    { role: 'user', content: 'a', display_kind: 'steer' },
    { role: 'user', content: 'b', display_metadata: JSON.stringify({ follow_up: 'mixed', applied: true }) },
    { role: 'user', content: 'c', display_metadata: JSON.stringify({ follow_up: 'queue' }) },
    { role: 'user', content: 'd', display_metadata: JSON.stringify({ follow_up: 'unknown', applied: true }) }
  ])
  expect(messages.map(row => row.followUp)).toEqual([undefined, 'steer', 'mixed', 'queue', undefined])
  expect(messages.filter(row => row.applied)).toEqual([messages[2]])
})
