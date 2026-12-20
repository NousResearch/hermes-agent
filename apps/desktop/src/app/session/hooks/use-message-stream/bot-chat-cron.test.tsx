import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { chatMessageText } from '@/lib/chat-messages'

import { renderMessageStream } from './test-harness'

afterEach(cleanup)

it('renders a replayed cron brief once as a plain assistant message on a silent turn', async () => {
  const sessionId = 'bot-chat-cron'
  const stream = renderMessageStream(sessionId)
  const brief = {
    type: 'message.start' as const,
    session_id: sessionId,
    replayed: true,
    payload: { role: 'assistant', text: 'Daily report', turn_id: 'brief-1', brief_id: 'bot:brief-1' }
  }

  await act(() => stream.handleEvent(brief))
  await act(() => stream.handleEvent(brief))
  await act(() =>
    stream.handleEvent({ type: 'message.complete', session_id: sessionId, payload: { status: 'complete' } })
  )

  expect(
    stream.state().messages.map(message => [message.role, chatMessageText(message), message.scheduledReport])
  ).toEqual([['assistant', 'Daily report', undefined]])
})
