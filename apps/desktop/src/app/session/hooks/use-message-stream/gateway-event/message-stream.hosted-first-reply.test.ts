// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { noteHostedFirstReply } = vi.hoisted(() => ({ noteHostedFirstReply: vi.fn(() => false) }))

vi.mock('@/store/hosted-first-reply', () => ({ noteHostedFirstReply }))
vi.mock('@/store/session-control', () => ({ refreshSupportedSessionControlAfterTurn: vi.fn(async () => undefined) }))

import type { GatewayEventName } from '@hermes/shared'

import { handleMessageStreamEvent } from './message-stream'
import type { GatewayEventContext } from './types'

function context(type: GatewayEventName): GatewayEventContext {
  return {
    deps: {
      activeGatewayProfile: 'default',
      activeSessionIdRef: { current: 's1' },
      appendAssistantDelta: vi.fn(),
      appendReasoningDelta: vi.fn(),
      compactedTurnRef: { current: new Set() },
      completeAssistantMessage: vi.fn(),
      failAssistantMessage: vi.fn(),
      finalizeInterimAssistantMessage: vi.fn(),
      flushQueuedDeltas: vi.fn(),
      dropQueuedDeltas: vi.fn(),
      hydrateFromStoredSession: vi.fn(async () => undefined),
      lastCwdInfoSessionRef: { current: null },
      nativeSubagentSessionsRef: { current: new Set() },
      queryClient: {} as GatewayEventContext['deps']['queryClient'],
      refreshHermesConfig: vi.fn(async () => undefined),
      scheduleSessionsRefresh: vi.fn(),
      sessionInterrupted: vi.fn(() => false),
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: vi.fn(),
      upsertToolCall: vi.fn()
    },
    event: { type },
    explicitSid: 's1',
    fromActiveSource: () => true,
    isActiveEvent: false,
    occurredAt: 1_700_000_100,
    payload: { text: 'completed' },
    scheduleConfigRefresh: vi.fn(),
    sessionId: 's1'
  }
}

function complete(payload: GatewayEventContext['payload']): GatewayEventContext {
  return { ...context('message.complete'), payload }
}

describe('hosted first-reply receipt hook', () => {
  beforeEach(() => noteHostedFirstReply.mockClear())

  it.each(['text', 'rendered'])('notes a successful nonempty %s reply with its admission id', field => {
    const ctx = complete({ status: 'complete', [field]: 'Hello there' })

    handleMessageStreamEvent({ ...ctx, event: { ...ctx.event, admission_id: 'adm-1' } })

    expect(noteHostedFirstReply).toHaveBeenCalledWith('adm-1')
  })

  it.each([
    ['an error', { status: 'error', error: 'boom', text: 'partial' }],
    ['a cancel', { status: 'interrupted', text: 'half an answer' }],
    ['an empty reply', { status: 'complete', text: '   ' }],
    ['no status', { text: 'Hello' }]
  ])('ignores %s', (_label, payload) => {
    handleMessageStreamEvent(complete(payload as GatewayEventContext['payload']))

    expect(noteHostedFirstReply).not.toHaveBeenCalled()
  })

  it('ignores deltas', () => {
    handleMessageStreamEvent({ ...context('message.delta'), payload: { text: 'Hi' } })

    expect(noteHostedFirstReply).not.toHaveBeenCalled()
  })
})
