// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { setSessions } from '@/store/session'
import { $sessionTiles, sessionTileDelegate } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { beginModelPick, modelPickKey, settleModelPick } from '../../session/hooks/model-pick-ledger'

import { useSessionTileDelegate } from './use-session-tile-delegate'

vi.mock('@/hermes', async importActual => ({
  ...(await importActual<typeof HermesModule>()),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: '' })),
  getOlderSessionMessages: vi.fn(async () => ({ messages: [], session_id: '' })),
  getSession: vi.fn()
}))
vi.mock('@/store/confirm', () => ({ confirm: vi.fn(async () => false) }))
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn(),
  requestGatewayForProfile: vi.fn()
}))

const { requestGatewayForProfile } = await import('@/store/gateway')

const row = (over: Partial<SessionInfo>): SessionInfo =>
  ({
    ended_at: null,
    id: 'live',
    input_tokens: 0,
    is_active: false,
    last_active: 0,
    message_count: 1,
    model: null,
    output_tokens: 0,
    preview: null,
    profile: 'default',
    source: null,
    started_at: 0,
    title: null,
    ...over
  }) as SessionInfo

function renderTile(
  requestGateway: ReturnType<typeof vi.fn>,
  options: {
    runtimeIdByStoredSessionIdRef?: { current: Map<string, string> }
    sessionStateByRuntimeIdRef?: { current: Map<string, unknown> }
    updateSessionState?: ReturnType<typeof vi.fn>
  } = {}
) {
  renderHook(() =>
    useSessionTileDelegate({
      archiveSession: vi.fn(async () => undefined),
      branchLoadedSession: vi.fn(async () => false) as never,
      branchStoredSession: vi.fn(async () => undefined),
      executeSlashCommand: vi.fn(async () => undefined) as never,
      removeSession: vi.fn(async () => undefined),
      requestGateway: requestGateway as never,
      runtimeIdByStoredSessionIdRef: (options.runtimeIdByStoredSessionIdRef ?? { current: new Map() }) as never,
      sessionStateByRuntimeIdRef: (options.sessionStateByRuntimeIdRef ?? { current: new Map() }) as never,
      updateSessionState: (options.updateSessionState ?? vi.fn()) as never
    })
  )
}

describe('resumeTile revision fence', () => {
  it('does not let a delayed lower-revision tile resume overwrite a newer event route while preserving transcript', async () => {
    setSessions([row({ id: 'stored-stale-resume', profile: 'default' })])

    const newerState = {
      ...createClientSessionState('stored-stale-resume', []),
      fast: false,
      model: 'model-new',
      modelRevision: 7,
      provider: 'provider-new',
      reasoningEffort: 'high',
      reasoningEffortWire: 'high',
      revision: 7
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-stale-resume', 'runtime-stale-resume']]) }

    const states = {
      current: new Map<string, ReturnType<typeof createClientSessionState>>([['runtime-stale-resume', newerState]])
    }

    const update = vi.fn(
      (
        id: string,
        updater: (state: ReturnType<typeof createClientSessionState>) => ReturnType<typeof createClientSessionState>
      ) => {
        const next = updater(states.current.get(id) ?? createClientSessionState('stored-stale-resume', []))
        states.current.set(id, next)

        return next
      }
    )

    $sessionTiles.set([{ runtimeId: 'runtime-stale-resume', storedSessionId: 'stored-stale-resume' }] as never)
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: {
        fast: true,
        model: 'model-old',
        provider: 'provider-old',
        reasoning_effort: 'low',
        reasoning_effort_wire: 'low',
        revision: 5
      },
      messages: [{ content: 'persisted reply', role: 'assistant' }],
      resumed: 'stored-stale-resume',
      running: false,
      session_id: 'runtime-stale-resume'
    } as never)

    renderTile(vi.fn() as never, {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states as never,
      updateSessionState: update as never
    })

    await sessionTileDelegate()!.resumeTile('stored-stale-resume', { authoritativeSnapshot: true })

    expect(states.current.get('runtime-stale-resume')).toMatchObject({
      fast: false,
      model: 'model-new',
      modelRevision: 7,
      provider: 'provider-new',
      reasoningEffort: 'high',
      reasoningEffortWire: 'high',
      revision: 7
    })
    expect(states.current.get('runtime-stale-resume')?.messages).toHaveLength(1)
  })

  it('keeps an in-flight tile pick painted when a replay-gap resume answers with the pre-pick route', async () => {
    setSessions([row({ id: 'stored-pick-resume', profile: 'default' })])
    const routeA = { model: 'model-a', provider: 'provider-a' }
    const routeB = { model: 'model-b', provider: 'provider-b' }
    const composerSelection = { ...routeA, source: 'default' as const }

    // The tile's own pick of B from A@5 is still in flight (session-tile keys it by its owner route).
    const pickKey = modelPickKey('runtime-pick-resume', undefined, undefined)

    const token = beginModelPick(
      pickKey,
      { composerSelection, ...routeA, reasoningEffortWire: 'high' },
      { composerSelection, ...routeB, reasoningEffortWire: '' },
      5
    )

    const paintedB = {
      ...createClientSessionState('stored-pick-resume', []),
      ...routeB,
      modelRevision: 5,
      reasoningEffort: 'high',
      reasoningEffortWire: '',
      revision: 5
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-pick-resume', 'runtime-pick-resume']]) }

    const states = {
      current: new Map<string, ReturnType<typeof createClientSessionState>>([['runtime-pick-resume', paintedB]])
    }

    const update = vi.fn(
      (
        id: string,
        updater: (state: ReturnType<typeof createClientSessionState>) => ReturnType<typeof createClientSessionState>
      ) => {
        const next = updater(states.current.get(id) ?? createClientSessionState('stored-pick-resume', []))
        states.current.set(id, next)

        return next
      }
    )

    $sessionTiles.set([{ runtimeId: 'runtime-pick-resume', storedSessionId: 'stored-pick-resume' }] as never)
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { ...routeA, reasoning_effort: 'high', reasoning_effort_wire: 'high', revision: 5 },
      messages: [{ content: 'persisted reply', role: 'assistant' }],
      resumed: 'stored-pick-resume',
      running: false,
      session_id: 'runtime-pick-resume'
    } as never)

    renderTile(vi.fn() as never, {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states as never,
      updateSessionState: update as never
    })

    try {
      await sessionTileDelegate()!.resumeTile('stored-pick-resume', { authoritativeSnapshot: true })

      expect(states.current.get('runtime-pick-resume')).toMatchObject({ ...routeB, revision: 5 })
      expect(states.current.get('runtime-pick-resume')?.messages).toHaveLength(1)
    } finally {
      settleModelPick(pickKey, token, true)
    }
  })
})
