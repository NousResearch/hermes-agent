import { AssistantRuntimeProvider, type ThreadMessage, ThreadPrimitive } from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { sealAcceptedCorrection } from '@/app/session/hooks/use-prompt-actions/rewind'
import { FollowUpBadge } from '@/components/assistant-ui/thread/follow-up-badge'
import { I18nProvider } from '@/i18n'
import { type ChatMessage, textPart, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState, toRuntimeMessage } from '@/lib/chat-runtime'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { renderMessageStream } from './test-harness'

afterEach(cleanup)

function Transcript({ messages }: { messages: ChatMessage[] }) {
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: useRuntimeMessageRepository(messages),
    isRunning: true,
    onNew: async () => {}
  })

  return (
    <I18nProvider configClient={null} initialLocale="en">
      <AssistantRuntimeProvider runtime={runtime}>
        <ThreadPrimitive.Messages components={{ Message: FollowUpBadge }} />
      </AssistantRuntimeProvider>
    </I18nProvider>
  )
}

it('matches receipts by session and identity even when the event beats the RPC and the words repeat', async () => {
  const stream = renderMessageStream('here')
  const initial = createClientSessionState('here', ['a', 'b'].map(id => ({ id, role: 'user', parts: [textPart('same')] })))
  const accepted = sealAcceptedCorrection(initial, 'a', 'steer', { status: 'queued', correction_id: 'steer:1' })
  stream.states.set('here', accepted)
  const apply = (session_id: string, ...ids: string[]) => {
    act(() => stream.handleEvent({ session_id, type: 'correction.applied', payload: { correction_ids: ids } }))
  }

  apply('elsewhere', 'steer:1')
  apply('here', 'redirect:2')
  const state = sealAcceptedCorrection(stream.state(), 'b', 'interrupt', { status: 'redirected', correction_id: 'redirect:2' })
  expect(state.messages[0].followUp).toBe('steer')
  expect(state.messages[0].applied).toBeUndefined()
  expect(state.messages[1]).toMatchObject({ followUp: 'redirect', applied: true })
  const view = render(<Transcript messages={state.messages} />)
  expect(view.container.textContent).toContain('Steer· Pending')
  expect(view.container.textContent).toContain('Redirect· In context')
  stream.states.set('here', state)
  apply('here', 'steer:1', 'redirect:2')
  view.rerender(<Transcript messages={stream.state().messages} />)
  await waitFor(() => expect(view.container.textContent).toContain('Steer· In context'))
  expect(view.container.textContent).not.toContain('Pending')
})

it('restores follow-up badges from server metadata, never from message text', () => {
  const messages = toChatMessages([
    { role: 'user', content: 'steer: words' },
    { role: 'user', content: 'a', display_kind: 'steer' },
    { role: 'user', content: 'b', display_metadata: JSON.stringify({ follow_up: 'redirect', applied: true }) },
    { role: 'user', content: 'c', display_metadata: JSON.stringify({ follow_up: 'queue' }) }
  ])
  expect(messages.map(message => toRuntimeMessage(message).metadata.custom?.followUp)).toEqual([
    undefined, 'steer', 'redirect', 'queue'
  ])
  expect(messages[2].applied).toBe(true)
})
