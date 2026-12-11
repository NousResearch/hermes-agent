// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway, SessionInfo } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import { $liveWorkRoster, $liveWorkRosterRoutes } from '@/store/live-work-roster'
import { $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'
import { $gatewayState, $sessions, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $delegatingSessionIds } from '@/store/session-dot-state'
import type * as RequestRouter from '@/store/session-request-router'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'

import { useLiveWorkRoster } from './use-live-work-roster'

const h = vi.hoisted(() => ({
  primary: true,
  request: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayProfileKey: () => 'default',
  gatewayRouteState: (connectionId: null | string, profile: string) => ({
    key: connectionId ? `${connectionId}::${profile || 'default'}` : profile || 'default',
    open: true
  }),
  isActivePrimary: () => h.primary
}))

vi.mock('@/store/session-request-router', async importOriginal => ({
  ...(await importOriginal<typeof RequestRouter>()),
  requestForSessionProfile: (owner: unknown) => h.request(owner)
}))

const { $gateway } = await import('@/store/gateway')

async function flush() {
  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
  })
}

beforeEach(() => {
  vi.useFakeTimers()
  h.primary = true
  h.request.mockReset()
  h.request.mockResolvedValue({ sessions: [] })
  _resetSessionOwnerHintsForTests({ storage: true })
  $gateway.set({ request: vi.fn() } as unknown as HermesGateway)
  $gatewayState.set('open')
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $portalProjectSessions.set({})
  $sessions.set([])
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  _resetSessionOwnerHintsForTests({ storage: true })
  $gateway.set(null)
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $portalProjectSessions.set({})
  $sessions.set([])
})

describe('useLiveWorkRoster explicit row route precedence', () => {
  it('prefers the row explicit route over a retained owner hint for another source', async () => {
    // Retained hint points `shared` at source B, while the sidebar row itself is explicitly tagged as source A.
    setSessionOwnerHint('shared', { connectionId: 'conn-b', profile: 'botB' })
    $sessions.set([
      { connection_id: 'conn-a', id: 'shared', profile: 'botA' } as SessionInfo,
      { connection_id: 'conn-b', id: 'other-b', profile: 'botB' } as SessionInfo
    ])

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string; profile?: string }

      if (route?.connectionId === 'conn-b') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'shared',
              subagents: 1,
              tasks: [{ goal: 'Source B secret label', started_at: 10, status: 'running', subagent_id: 'b1' }]
            }
          ]
        })
      }

      if (route?.connectionId === 'conn-a') {
        return Promise.resolve({ sessions: [] })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($liveWorkRosterRoutes.get()['conn-a::botA']?.has('shared')).toBe(true)
    expect($liveWorkRosterRoutes.get()['conn-b::botB']?.has('shared')).toBe(false)
    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
  })

  it('drops source B tasks immediately when an explicit row moves from B to A even with a retained B hint', async () => {
    setSessionOwnerHint('shared', { connectionId: 'conn-b', profile: 'botB' })
    $sessions.set([
      { connection_id: 'conn-b', id: 'shared', profile: 'botB' } as SessionInfo,
      { connection_id: 'conn-b', id: 'keep-b', profile: 'botB' } as SessionInfo
    ])

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string; profile?: string }

      if (route?.connectionId === 'conn-b') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'shared',
              subagents: 1,
              tasks: [{ goal: 'Source B task', started_at: 10, status: 'running', subagent_id: 'b1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($sessionSubagentSummaryById.get().shared?.tasks.map(t => t.goal)).toEqual(['Source B task'])
    const callsBefore = h.request.mock.calls.length

    // Row moves to source A while the old hint for B remains in storage.
    act(() => {
      $sessions.set([
        { connection_id: 'conn-a', id: 'shared', profile: 'botA' } as SessionInfo,
        { connection_id: 'conn-b', id: 'keep-b', profile: 'botB' } as SessionInfo
      ])
    })

    expect(h.request.mock.calls.length).toBe(callsBefore)
    expect($liveWorkRosterRoutes.get()['conn-a::botA']?.has('shared')).toBe(true)
    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
  })

  it('keeps a profile-only primary row on the primary route even when a retained hint names another connection with the same profile', async () => {
    setSessionOwnerHint('shared', { connectionId: 'conn-b', profile: 'default' })
    $sessions.set([
      { id: 'shared', profile: 'default' } as SessionInfo,
      { connection_id: 'conn-b', id: 'other-b', profile: 'default' } as SessionInfo
    ])

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string; profile?: string }

      if (route?.connectionId === 'conn-b') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'shared',
              subagents: 1,
              tasks: [{ goal: 'Remote B same-profile label', started_at: 10, status: 'running', subagent_id: 'b1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($liveWorkRosterRoutes.get().default?.has('shared')).toBe(true)
    expect($liveWorkRosterRoutes.get()['conn-b::default']?.has('shared')).toBe(false)
    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
  })

  it('includes project-only rows from $portalProjectSessions so collisions with recent rows withhold ID-only summaries', async () => {
    $sessions.set([{ connection_id: 'conn-a', id: 'shared', profile: 'botA' } as SessionInfo])
    $portalProjectSessions.set({
      [portalProjectCacheKey({ connectionId: 'conn-b', profile: 'botB' }, 'proj-1')]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['shared'],
        sessions: [{ connection_id: 'conn-b', id: 'shared', profile: 'botB' } as SessionInfo]
      }
    })

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string }

      if (route?.connectionId === 'conn-a') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'shared',
              subagents: 1,
              tasks: [{ goal: 'Source A private task', started_at: 10, status: 'running', subagent_id: 'a1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($liveWorkRosterRoutes.get()['conn-a::botA']?.has('shared')).toBe(true)
    expect($liveWorkRosterRoutes.get()['conn-b::botB']?.has('shared')).toBe(true)
    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
  })

  it('includes lineage roots in route coverage so cross-owner shared compression roots do not light an idle twin', async () => {
    $sessions.set([
      {
        _lineage_root_id: 'shared-root',
        connection_id: 'conn-a',
        id: 'tip-a',
        profile: 'botA'
      } as SessionInfo,
      {
        _lineage_root_id: 'shared-root',
        connection_id: 'conn-b',
        id: 'tip-b',
        profile: 'botB'
      } as SessionInfo
    ])

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string }

      if (route?.connectionId === 'conn-a') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'tip-a',
              subagents: 1,
              tasks: [{ goal: 'Profile A lineage task', started_at: 10, status: 'running', subagent_id: 'a1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($liveWorkRosterRoutes.get()['conn-a::botA']?.has('shared-root')).toBe(true)
    expect($liveWorkRosterRoutes.get()['conn-b::botB']?.has('shared-root')).toBe(true)
    expect($sessionSubagentSummaryById.get()['tip-b']).toBeUndefined()
    expect($sessionSubagentSummaryById.get()['shared-root']).toBeUndefined()
  })

  it('keeps a profile named ambient distinct from the non-primary ambient bucket key', async () => {
    h.primary = false
    $sessions.set([{ id: 's-amb', profile: 'ambient' } as SessionInfo])
    h.request.mockImplementation((owner: unknown) =>
      owner === 'ambient'
        ? Promise.resolve({
            sessions: [
              {
                background: 0,
                session_id: 's-amb',
                subagents: 1,
                tasks: [{ goal: 'Ambient profile task', started_at: 10, status: 'running', subagent_id: 'amb-1' }]
              }
            ]
          })
        : Promise.resolve({ sessions: [] })
    )

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($sessionSubagentSummaryById.get()['s-amb']?.tasks.map(t => t.goal)).toEqual(['Ambient profile task'])
  })

  it('ignores unhydrated project membership entries so a local project does not suppress its own recent row on a remote primary', async () => {
    h.primary = false
    $sessions.set([{ connection_id: 'local', id: 'local-row', profile: 'default' } as SessionInfo])
    $portalProjectSessions.set({
      [portalProjectCacheKey({ connectionId: 'local', profile: 'default' }, 'proj-unhydrated')]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['local-row'],
        sessions: null
      }
    })

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string }

      if (route?.connectionId === 'local') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'local-row',
              subagents: 1,
              tasks: [{ goal: 'Local recent task', started_at: 10, status: 'running', subagent_id: 'l1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($liveWorkRosterRoutes.get()['local::default']?.has('local-row')).toBe(true)
    expect($liveWorkRosterRoutes.get().default?.has('local-row')).toBeFalsy()
    expect($sessionSubagentSummaryById.get()['local-row']?.tasks.map(t => t.goal)).toEqual(['Local recent task'])
  })

  it('populates a hydrated project-only row current tip id when the roster reports a child under its pre-compression id', async () => {
    $portalProjectSessions.set({
      [portalProjectCacheKey({ connectionId: 'conn-b', profile: 'botB' }, 'proj-comp')]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['proj-tip'],
        sessions: [
          {
            _lineage_root_id: 'proj-old',
            connection_id: 'conn-b',
            id: 'proj-tip',
            profile: 'botB'
          } as SessionInfo
        ]
      }
    })

    h.request.mockImplementation((owner: unknown) => {
      const route = owner as undefined | { connectionId?: string }

      if (route?.connectionId === 'conn-b') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'proj-old',
              subagents: 1,
              tasks: [{ goal: 'Compressed project child', started_at: 10, status: 'running', subagent_id: 'p1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await flush()

    expect($sessionSubagentSummaryById.get()['proj-tip']?.tasks.map(t => t.goal)).toEqual(['Compressed project child'])
  })
})
