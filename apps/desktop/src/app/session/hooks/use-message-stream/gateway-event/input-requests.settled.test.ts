import { afterEach, describe, expect, it, vi } from 'vitest'

import { canonicalPromptParams } from '@/api/canonical-protocol'
import { clearConnectionRequest, type ConnectionRequest, setConnectionRequest } from '@/store/connection-request'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $approvalRequests, approvalKindFields, clearApprovalRequest, setApprovalRequest } from '@/store/prompts'

import { handleInputRequestEvent } from './input-requests'
import type { GatewayEventContext } from './types'

// A canonical gateway fans one approval out to every attached window; whichever window
// answers, the authority publishes `approval.settled {prompt_id}`. Every other window's
// Run/Reject bar must come down then, not stay parked on a prompt nobody can answer.
function settled(promptId: string, reason?: string, updateSessionState = vi.fn()): GatewayEventContext {
  const payload = { prompt_id: promptId, execution_generation: 3, ...(reason ? { reason } : {}) }

  return {
    deps: { flushQueuedDeltas: vi.fn(), updateSessionState } as unknown as GatewayEventContext['deps'],
    event: { payload, session_id: 's1', type: 'approval.settled' } as unknown as GatewayEventContext['event'],
    explicitSid: 's1',
    fromActiveSource: () => true,
    isActiveEvent: true,
    occurredAt: 1_700_000_000,
    payload: payload as unknown as GatewayEventContext['payload'],
    scheduleConfigRefresh: vi.fn(),
    sessionId: 's1'
  }
}

describe('canonical approval.settled', () => {
  afterEach(() => {
    clearApprovalRequest('s1')
    clearNotifications()
  })

  it('clears the bar a peer window answered and leaves other prompts alone', () => {
    setApprovalRequest({ sessionId: 's1', command: 'rm a', description: '', requestId: 'p-1', serverRequestId: 'p-1' })
    setApprovalRequest({ sessionId: 's1', command: 'rm b', description: '', requestId: 'p-2', serverRequestId: 'p-2' })

    expect(handleInputRequestEvent(settled('p-1'))).toBe(true)
    expect($approvalRequests.get()['s1']?.requestId).toBe('p-2')
    clearApprovalRequest('s1', 'p-2')
    expect($approvalRequests.get()['s1']).toBeUndefined()
    expect($notifications.get()).toHaveLength(0)
  })

  it('brings the next request to the front when one times out, and says so in the chat', () => {
    setApprovalRequest({ sessionId: 's1', command: 'a', description: '', requestId: 'p-1', serverRequestId: 'p-1' })
    setApprovalRequest({ sessionId: 's1', command: 'b', description: '', requestId: 'p-2', serverRequestId: 'p-2' })

    const update = vi.fn((_: string, change: (s: { messages: unknown[] }) => unknown) => change({ messages: [] }))

    expect(handleInputRequestEvent(settled('p-1', 'timeout', update))).toBe(true)
    expect($approvalRequests.get()['s1']?.requestId).toBe('p-2')

    const next = update.mock.results[0]?.value as { messages: { parts: { text: string }[]; role: string }[] }
    expect(next.messages.map(message => message.role)).toEqual(['system'])
    expect(next.messages[0].parts[0].text).toMatch(/timed out/i)
    expect($notifications.get()).toHaveLength(1)
  })

  it.each([
    { kind: 'schedule', optional: true, warnings: 0 },
    { kind: 'schedule', optional: undefined, warnings: 1 },
    { kind: 'schedule', optional: false, warnings: 1 },
    { kind: 'schedule', optional: 'true', warnings: 1 },
    { kind: 'schedule_edit', optional: true, warnings: 1 }
  ])('handles a background $kind timeout with optional: $optional', ({ kind, optional, warnings }) => {
    const params = canonicalPromptParams('approval', 's1', {
      approval_kind: kind,
      choices: ['once', 'deny'],
      optional,
      prompt_id: 'card'
    })
    setApprovalRequest({
      sessionId: 's1',
      command: '<cronjob_manage>',
      description: 'Schedule "Water plants"',
      requestId: 'card',
      serverRequestId: 'card',
      ...approvalKindFields(params)
    })
    expect($approvalRequests.get().s1?.requestId).toBe('card')

    let state: { messages: unknown[]; needsInput: boolean } = { messages: [], needsInput: true }
    const update = vi.fn((_: string, change: (s: typeof state) => typeof state) => {
      state = change(state)
    })

    handleInputRequestEvent({ ...settled('card', 'timeout', update), isActiveEvent: false })

    expect($approvalRequests.get().s1).toBeUndefined()
    expect(state.needsInput).toBe(false)
    expect($notifications.get()).toHaveLength(warnings)
    // For a suggestion, schedule_outcome supplies the only transcript line, naming the jobs.
    expect(state.messages).toHaveLength(warnings)
  })

  it('clears the chat’s needs-input mark with the last request, not while another one waits', () => {
    for (const id of ['p-1', 'p-2']) {
      setApprovalRequest({ sessionId: 's1', command: id, description: '', requestId: id, serverRequestId: id })
    }

    const marks: unknown[] = []

    const update = vi.fn((_: string, change: (s: object) => { needsInput?: boolean }) =>
      marks.push(change({ messages: [], needsInput: true }).needsInput)
    )

    handleInputRequestEvent(settled('p-1', 'resolved', update))
    expect(marks).toEqual([])
    setConnectionRequest({ opId: 'op-1', sessionId: 's1', settled: false } as ConnectionRequest)
    handleInputRequestEvent(settled('p-2', 'resolved', update))
    expect(marks, 'a connection card in this chat still waits').toEqual([])
    clearConnectionRequest()

    setApprovalRequest({ sessionId: 's1', command: 'c', description: '', requestId: 'p-3', serverRequestId: 'p-3' })
    handleInputRequestEvent(settled('p-3', 'resolved', update))
    expect(marks).toEqual([false])
  })
})
