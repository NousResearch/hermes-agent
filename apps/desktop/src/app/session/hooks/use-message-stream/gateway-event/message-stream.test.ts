// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { refreshSupportedSessionControlAfterTurn } = vi.hoisted(() => ({
  refreshSupportedSessionControlAfterTurn: vi.fn(async () => undefined)
}))

vi.mock('@/store/session-control', () => ({ refreshSupportedSessionControlAfterTurn }))

import type { GatewayEventName } from '@hermes/shared'

import { CanonicalDesktopProtocol } from '@/api/canonical-protocol'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $billingBlocks, clearBillingBlock } from '@/store/billing-block'
import { $notifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { clearAllPrompts, sessionApprovalRequests, setApprovalRequest } from '@/store/prompts'
import {
  $activeSessionId,
  $lastReadAtBySessionId,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unreadFinishedSessionIds,
  setSelectedStoredSessionId
} from '@/store/session'
import { $sessionStates, publishSessionState } from '@/store/session-states'
import { $unreadFinishedMarkers, noteDesktopAdmission } from '@/store/session-unread'
import { makeSessionInfo } from '@/test/session-info'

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

describe('handleMessageStreamEvent session-control integration', () => {
  beforeEach(() => {
    refreshSupportedSessionControlAfterTurn.mockClear()
  })

  it('refreshes only after message.complete, through the store seam', () => {
    expect(handleMessageStreamEvent(context('message.delta'))).toBe(true)
    expect(refreshSupportedSessionControlAfterTurn).not.toHaveBeenCalled()

    expect(handleMessageStreamEvent(context('message.complete'))).toBe(true)
    expect(refreshSupportedSessionControlAfterTurn).toHaveBeenCalledTimes(1)
    expect(refreshSupportedSessionControlAfterTurn).toHaveBeenCalledWith('s1')
  })
})

describe('unread dot for a messaging turn Desktop sent', () => {
  beforeEach(() => {
    $sessionStates.set({})
    $sessions.set([])
    $messagingSessions.set([makeSessionInfo({ id: 'tg-1', source: 'telegram' })])
    $selectedStoredSessionId.set(null)
    $unreadFinishedSessionIds.set([])
    $unreadFinishedMarkers.set({})
    $lastReadAtBySessionId.set({})
    $activeGatewayProfile.set('default')
  })

  const complete = (admission?: string, sessionId = 'tg-1', profile?: string) => {
    const ctx = context('message.complete')
    ctx.sessionId = sessionId
    ctx.event = { type: 'message.complete', admission_id: admission, profile }
    handleMessageStreamEvent(ctx)
  }

  // A receipt as the canonical client sees it, whichever surface sent the prompt.
  const admit = (admission: string, status = 'queued') =>
    new CanonicalDesktopProtocol().result(
      'prompt.submit',
      { session_id: 'tg-1', submission_id: admission },
      {
        admission_id: admission,
        ref: { session_id: 'tg-1' },
        status
      }
    )

  it('lights on the stamped completion of a turn Desktop submitted, once', () => {
    noteDesktopAdmission('desktop-turn')
    complete('desktop-turn')
    expect($unreadFinishedSessionIds.get()).toContain('tg-1')

    $unreadFinishedSessionIds.set([])
    complete('desktop-turn')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
  })

  it('stays dark for a turn from the chat itself, and keeps a queued Desktop turn eligible', () => {
    noteDesktopAdmission('first')
    noteDesktopAdmission('queued-second')
    complete('chat-turn')
    complete('first')
    $unreadFinishedSessionIds.set([])

    complete('chat-turn-2')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
    complete('queued-second')
    expect($unreadFinishedSessionIds.get()).toContain('tg-1')
  })

  it('stays dark while the conversation is on screen', () => {
    noteDesktopAdmission('desktop-turn')
    $selectedStoredSessionId.set('tg-1')
    complete('desktop-turn')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
  })

  it('notes every canonical submit, so an edit, a regenerate or a Quick Entry send lights too', () => {
    admit('regenerated')
    complete('regenerated')
    expect($unreadFinishedSessionIds.get()).toContain('tg-1')
  })

  it('does not note a deduplicated submit that starts no turn', () => {
    admit('dedup', 'terminal')
    complete('dedup')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
  })

  it('lights a completion that arrived before its receipt, once the receipt lands', () => {
    complete('fast-turn')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
    admit('fast-turn')
    expect($unreadFinishedSessionIds.get()).toContain('tg-1')
  })

  it("judges a background profile's completion by its own profile's row", () => {
    // The active profile holds a Desktop session with the same id; it must not decide beta's turn.
    $activeGatewayProfile.set('alpha')
    $sessions.set([makeSessionInfo({ id: 'shared', source: 'desktop', profile: 'alpha' })])
    $messagingSessions.set([makeSessionInfo({ id: 'shared', source: 'telegram', profile: 'beta' })])
    noteDesktopAdmission('beta-turn')
    complete('beta-turn', 'shared', 'beta')
    expect($unreadFinishedSessionIds.get()).toContain('shared')
    expect($unreadFinishedMarkers.get()).toEqual({ beta: ['shared'] })
  })

  it('does not light a held completion the user read before its receipt landed', () => {
    complete('late-receipt')
    // Opened and left again while the receipt was in flight.
    setSelectedStoredSessionId('tg-1')
    setSelectedStoredSessionId(null)
    admit('late-receipt')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
    expect($unreadFinishedMarkers.get()).toEqual({})
  })

  it('does not light a compressed conversation whose listed segment the user read before the receipt landed', () => {
    $messagingSessions.set([makeSessionInfo({ id: 'tg-tip', source: 'telegram', _lineage_root_id: 'tg-root' })])
    complete('late-compressed', 'tg-root')
    setSelectedStoredSessionId('tg-tip')
    setSelectedStoredSessionId(null)
    admit('late-compressed')
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-tip')
    expect($unreadFinishedMarkers.get()).toEqual({})
  })

  it("does not mark another profile's same-id compressed conversation read", () => {
    // Opening alpha's local `tg-tip` must not stamp beta's root: its held completion still lights.
    $sessions.set([makeSessionInfo({ id: 'tg-tip', source: 'desktop', profile: 'alpha' })])
    $messagingSessions.set([
      makeSessionInfo({ id: 'tg-tip', source: 'telegram', _lineage_root_id: 'tg-root', profile: 'beta' })
    ])
    complete('beta-late', 'tg-root', 'beta')
    $activeGatewayProfile.set('alpha')
    setSelectedStoredSessionId('tg-tip')
    setSelectedStoredSessionId(null)
    expect($lastReadAtBySessionId.get()['tg-root']).toBeUndefined()
    admit('beta-late')
    expect($unreadFinishedSessionIds.get()).toContain('tg-tip')
    expect(Object.keys($unreadFinishedMarkers.get())).toEqual(['beta'])
  })

  it('marks the listed segment of a compressed conversation', () => {
    $messagingSessions.set([makeSessionInfo({ id: 'tg-tip', source: 'telegram', _lineage_root_id: 'tg-root' })])
    noteDesktopAdmission('compressed-turn')
    complete('compressed-turn', 'tg-root')
    expect($unreadFinishedSessionIds.get()).toContain('tg-tip')
  })

  it('never lights a messaging session from a busy-to-idle settle, whatever turn it follows', () => {
    noteDesktopAdmission('desktop-turn')
    publishSessionState('rt-tg', { ...createClientSessionState('tg-1'), busy: true })
    publishSessionState('rt-tg', { ...createClientSessionState('tg-1'), busy: false })
    expect($unreadFinishedSessionIds.get()).not.toContain('tg-1')
  })
})

describe('message.complete and open approvals', () => {
  it('keeps folder and site cards open past the turn and drops command approvals', () => {
    setApprovalRequest({ command: 'rm -rf build', description: 'd', requestId: 'cmd', sessionId: 's1' })
    setApprovalRequest({
      command: '',
      description: 'Allow C:\\docs',
      kind: 'access',
      requestId: 'folder',
      sessionId: 's1',
      target: { access: 'read', path: 'C:\\docs' }
    })
    setApprovalRequest({
      command: '',
      description: 'Allow the sandbox to reach pypi.org',
      kind: 'network',
      requestId: 'site',
      sessionId: 's1',
      target: { host: 'pypi.org' }
    })

    expect(handleMessageStreamEvent(context('message.complete'))).toBe(true)
    expect(
      sessionApprovalRequests('s1')
        .get()
        .map(request => request.requestId)
    ).toEqual(['folder', 'site'])

    clearAllPrompts()
  })
})

describe('message.complete auth error surface enrichment', () => {
  it('enriches a bare older-backend auth surface for a signed-out Nous turn from its error text', () => {
    const ctx = context('message.complete')
    ctx.payload = {
      error: '⚠️ Hermes is not logged into Nous Portal.',
      error_surface: { code: 'auth_permanent', layer: 'auth', retryable: false },
      status: 'error',
      text: '⚠️ Hermes is not logged into Nous Portal.'
    }

    expect(handleMessageStreamEvent(ctx)).toBe(true)
    const failureArg = vi.mocked(ctx.deps.completeAssistantMessage).mock.calls[0]?.[3]
    expect(failureArg?.surface).toMatchObject({
      authKind: 'oauth',
      code: 'auth_permanent',
      layer: 'auth',
      provider: 'nous',
      providerLabel: 'Nous Portal'
    })
  })
})

describe('billing wall', () => {
  const event = (type: GatewayEventName, extra: Partial<GatewayEventContext['event']>, sessionId = 's1') => {
    const ctx = context(type)
    ctx.sessionId = sessionId
    ctx.event = { ...extra, type }
    ctx.payload = (
      type === 'message.complete'
        ? {
            billing: { is_nous: false, message: 'Out of credits', provider: 'openrouter', provider_label: 'OpenRouter' },
            text: 'completed'
          }
        : {}
    ) as GatewayEventContext['payload']
    handleMessageStreamEvent(ctx)
  }

  beforeEach(() => {
    $billingBlocks.set({})
    window.localStorage.clear()
    $notifications.set([])
  })

  it.each([
    ['the owner names the turn', { admission_id: 'a1' }, { admission_id: 'a2' }],
    ['only the frame is stamped', { replay_epoch: 'e1', seq: 7 }, { replay_epoch: 'e1', seq: 9 }]
  ])('stays dismissed for its failure and comes back for a new one: %s', (_name, failed, failedAgain) => {
    event('message.complete', failed)
    expect(Object.keys($billingBlocks.get())).toEqual(['s1'])

    clearBillingBlock('s1')
    event('message.complete', failed)
    expect($billingBlocks.get()).toEqual({})
    expect($notifications.get()).toEqual([])

    event('message.complete', failedAgain)
    expect(Object.keys($billingBlocks.get())).toEqual(['s1'])
  })

  it('ends when the next turn starts, not when the failed turn is sent again from its start', () => {
    event('message.complete', { admission_id: 'a1' })
    event('message.start', { admission_id: 'a1' })
    expect(Object.keys($billingBlocks.get())).toEqual(['s1'])

    event('message.start', { admission_id: 'a2' })
    expect($billingBlocks.get()).toEqual({})
  })

  it('raises no toast over the banner of a chat in front that is not the main one', () => {
    $activeSessionId.set('s2')
    event('message.complete', { admission_id: 'b1' }, 's2')
    expect(Object.keys($billingBlocks.get())).toEqual(['s2'])
    expect($notifications.get()).toEqual([])
    $activeSessionId.set(null)
  })

  it("keeps another machine's wall and toast when this one ends", () => {
    event('message.complete', { admission_id: 'a1', connectionId: 'studio', profile: 'default' }, 's1')
    event('message.complete', { admission_id: 'b1', connectionId: 'laptop', profile: 'default' }, 's2')
    expect($notifications.get()).toHaveLength(2)

    clearBillingBlock('s1')
    expect(Object.keys($billingBlocks.get())).toEqual(['s2'])
    expect($notifications.get()).toHaveLength(1)
  })
})

describe('message.complete interrupted reason', () => {
  it('never puts the wait sentinel in the reply text', () => {
    const ctx = context('message.complete')
    ctx.payload = {
      error: 'Operation interrupted: waiting for model response (1.2s elapsed).',
      status: 'interrupted'
    }

    expect(handleMessageStreamEvent(ctx)).toBe(true)
    const finalText = vi.mocked(ctx.deps.completeAssistantMessage).mock.calls[0]?.[1]
    expect(finalText).toBe('')
  })

  it('uses a reasoned system error line for an interrupted complete', () => {
    const ctx = context('message.complete')
    ctx.payload = {
      error: 'Operation interrupted: system stop (gateway shutdown).',
      status: 'interrupted'
    }

    expect(handleMessageStreamEvent(ctx)).toBe(true)
    const finalText = vi.mocked(ctx.deps.completeAssistantMessage).mock.calls[0]?.[1]
    expect(finalText).toBe('Operation interrupted: system stop (gateway shutdown).')
  })

  it('never paints a plain user-stop line as the assistant reply', () => {
    const ctx = context('message.complete')
    ctx.payload = {
      error: 'Operation interrupted: stopped by user.',
      status: 'interrupted'
    }

    expect(handleMessageStreamEvent(ctx)).toBe(true)
    const finalText = vi.mocked(ctx.deps.completeAssistantMessage).mock.calls[0]?.[1]
    expect(finalText).toBe('')
  })
})
