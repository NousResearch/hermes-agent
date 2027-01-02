import type { ToolCallMessagePartProps } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { clearClarifyRequest, setClarifyRequest } from '@/store/clarify'
import { $gateway } from '@/store/gateway'
import { rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId } from '@/store/session'

import { ClarifyTool } from './index'

vi.mock('@assistant-ui/react', () => ({ useAuiState: () => true }))

beforeEach(() => void vi.useFakeTimers({ toFake: ['Date'] }))

afterEach(() => {
  cleanup()
  clearClarifyRequest()
  resetServerRequestsForTests()
  $activeSessionId.set(null)
  $gateway.set(null)
  vi.useRealTimers()
})

const QUESTIONS = [
  { choices: ['staging', 'production'], multiSelect: false, qid: 'q0', question: 'Which target?' },
  { choices: null, multiSelect: false, qid: 'q1', question: 'Anything else?' }
]

// The gateway owns the timeout: picks and keystrokes tell it someone is answering, so it does not skip the
// question. An older gateway refuses the call, which must not disturb the card.
it('reports picks and typing to the gateway, now and then, and survives a gateway that refuses', async () => {
  const request = vi.fn(async (method: string) => {
    if (method === 'clarify.activity') {
      throw new Error('unknown method: clarify.activity')
    }

    return { remaining: [], status: 'ok' }
  })

  rememberServerRequest({ fail: vi.fn(), id: 'srq-1', method: 'clarify', params: {}, respond: vi.fn() })
  $activeSessionId.set('session-1')
  $gateway.set({ request } as never)
  setClarifyRequest({
    lockedAnswers: { q0: 'staging' },
    questions: QUESTIONS,
    requestId: 'srq-1',
    sessionId: 'session-1'
  })
  const args = { questions: QUESTIONS.map(({ choices, question }) => ({ choices, question })) }

  const props: ToolCallMessagePartProps = {
    addResult: vi.fn(),
    args,
    argsText: JSON.stringify(args),
    isError: false,
    respondToApproval: vi.fn(),
    result: undefined,
    resume: vi.fn(),
    status: { type: 'running' },
    toolCallId: 'c1',
    toolName: 'clarify',
    type: 'tool-call'
  }

  render(
    <I18nProvider configClient={null} initialLocale="en">
      <ClarifyTool {...props} />
    </I18nProvider>
  )

  const reports = () => (request.mock.calls as unknown[][]).filter(call => call[0] === 'clarify.activity')
  const field = screen.getAllByRole('textbox').at(-1)!

  // Showing the card, answers replayed after a reconnect included, is nobody's activity.
  expect(reports()).toHaveLength(0)

  fireEvent.click(screen.getByRole('button', { name: /production/ }))
  expect(reports().map(call => call[1])).toEqual([{ request_id: 'srq-1', session_id: 'session-1' }])

  fireEvent.change(field, { target: { value: 'a' } })
  fireEvent.change(field, { target: { value: 'af' } })
  expect(reports()).toHaveLength(1)

  vi.setSystemTime(Date.now() + 10_000)
  fireEvent.change(field, { target: { value: 'after 5pm' } })
  expect(reports()).toHaveLength(2)

  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: /Confirm and continue/ }))
  })
  expect(
    (request.mock.calls as unknown[][])
      .filter(call => call[0] === 'clarify.lock')
      .map(call => (call[1] as { answer: string }).answer)
  ).toEqual(['production', 'after 5pm'])
})
