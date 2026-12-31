// @vitest-environment jsdom
// A profile rename keeps its sessions: every localStorage family keyed by the old profile name must move
// to the new one, or the restored tabs dial a backend that no longer exists and 404 forever (#111868).

// Loaded once at collection, outside every test's budget: vi.resetModules() keeps each module's
// transformed code, so the fresh copy a test imports only re-evaluates it. Without this the first
// test pays the cold transform of the whole graph and times out on a loaded runner.
import '@/lib/storage'
import '@/store/session'
import '@/store/session-states'
import '@/store/transcript-tail-cache'

import { beforeEach, describe, expect, it, vi } from 'vitest'

import { immediateMetricsLocks, setMetricsGate } from './desktop-metrics-test-locks'

describe('migrateTilesForProfile', () => {
  beforeEach(() => {
    window.localStorage.clear()
    window.sessionStorage.clear()
    vi.resetModules()
  })

  it.each([
    ['classic', 'hutnik-projectmanager'],
    ['redesign', '__window__']
  ])(
    '%s: moves tabs, bot tiles, cached tails, remembered ids and owner hints to the new profile name',
    async (shell, bucket) => {
      if (shell === 'classic') {
        window.localStorage.setItem('hermes.desktop.agentShell.v1', 'false')
      }

      const storage = await import('@/lib/storage')
      storage.writeJson('hermes.desktop.sessionTiles.v2', {
        webdesign_bhp: [
          { storedSessionId: 's-1', dir: 'right', ownerRoute: { connectionId: 'local', profile: 'webdesign_bhp' } }
        ],
        __bots_workspace__: [
          {
            storedSessionId: 'bot-1',
            dir: 'right',
            workspaceMode: 'bots',
            ownerRoute: { connectionId: 'local', profile: 'webdesign_bhp', targetProfile: 'webdesign_bhp' }
          },
          {
            storedSessionId: 'bot-2',
            dir: 'right',
            workspaceMode: 'bots',
            ownerRoute: { connectionId: 'local', profile: 'other' }
          }
        ]
      })
      storage.writeJson('hermes.desktop.sessionOwnerHints.v1', [
        ['s-1', { connectionId: 'local', profile: 'webdesign_bhp', targetProfile: 'webdesign_bhp' }]
      ])

      const tails = await import('@/store/transcript-tail-cache')
      tails.saveTranscriptTail('s-1', [{ id: 'm1', parts: [{ text: 'hello', type: 'text' }], role: 'user' } as never], {
        connectionId: 'local',
        profile: 'webdesign_bhp'
      })
      // Same-named profile on a remote connection: not renamed, its tail must stay put.
      tails.saveTranscriptTail(
        's-9',
        [{ id: 'm9', parts: [{ text: 'remote', type: 'text' }], role: 'user' } as never],
        {
          connectionId: 'remote-1',
          profile: 'webdesign_bhp'
        }
      )

      const sessionStore = await import('@/store/session')
      sessionStore.setRememberedSessionId('s-1', 'webdesign_bhp')

      const { migrateTilesForProfile } = await import('@/store/session-states')
      const released = Promise.withResolvers<void>()

      vi.stubGlobal('navigator', {
        locks: {
          request: (_key: string, run: () => unknown) => released.promise.then(run)
        }
      })

      try {
        const migrating = migrateTilesForProfile('webdesign_bhp', 'hutnik-projectmanager')

        expect(sessionStore.getRememberedSessionId('webdesign_bhp')).toBe('s-1')
        expect(sessionStore.getRememberedSessionId('hutnik-projectmanager')).toBeNull()
        expect(sessionStore.getSessionOwnerHints('s-1')).toEqual([
          { connectionId: 'local', profile: 'webdesign_bhp', targetProfile: 'webdesign_bhp' }
        ])
        released.resolve()
        await migrating
      } finally {
        released.resolve()
        vi.unstubAllGlobals()
      }

      type Tile = { ownerRoute?: { profile: string; targetProfile?: string }; storedSessionId: string }
      const tiles = storage.readJson<Record<string, Tile[]>>('hermes.desktop.sessionTiles.v2')
      expect(tiles?.webdesign_bhp).toBeUndefined()
      expect(tiles?.[bucket]?.map(t => [t.storedSessionId, t.ownerRoute?.profile])).toEqual([
        ['s-1', 'hutnik-projectmanager']
      ])
      expect(tiles?.__bots_workspace__?.map(t => t.ownerRoute)).toEqual([
        { connectionId: 'local', profile: 'hutnik-projectmanager', targetProfile: 'hutnik-projectmanager' },
        { connectionId: 'local', profile: 'other' }
      ])

      expect(tails.loadTranscriptTail('s-1', { connectionId: 'local', profile: 'hutnik-projectmanager' })).toHaveLength(
        1
      )
      expect(tails.loadTranscriptTail('s-1', { connectionId: 'local', profile: 'webdesign_bhp' })).toBeNull()
      expect(tails.loadTranscriptTail('s-9', { connectionId: 'remote-1', profile: 'webdesign_bhp' })).toHaveLength(1)
      expect(tails.loadTranscriptTail('s-9', { connectionId: 'remote-1', profile: 'hutnik-projectmanager' })).toBeNull()

      expect(sessionStore.getRememberedSessionId('hutnik-projectmanager')).toBe('s-1')
      expect(sessionStore.getRememberedSessionId('webdesign_bhp')).toBeNull()
      expect(sessionStore.getSessionOwnerHints('s-1')).toEqual([
        { connectionId: 'local', profile: 'hutnik-projectmanager', targetProfile: 'hutnik-projectmanager' }
      ])
    }
  )

  it('leaves owner hints of a same-named profile on another connection alone', async () => {
    const storage = await import('@/lib/storage')
    const remote = { connectionId: 'remote-1', profile: 'webdesign_bhp', targetProfile: 'webdesign_bhp' }
    storage.writeJson('hermes.desktop.sessionOwnerHints.v1', [
      ['s-1', { connectionId: 'local', profile: 'webdesign_bhp', targetProfile: 'webdesign_bhp' }],
      ['s-9', remote]
    ])

    const sessionStore = await import('@/store/session')
    const { migrateTilesForProfile } = await import('@/store/session-states')
    await migrateTilesForProfile('webdesign_bhp', 'hutnik-projectmanager')

    expect(sessionStore.getSessionOwnerHints('s-1')).toEqual([
      { connectionId: 'local', profile: 'hutnik-projectmanager', targetProfile: 'hutnik-projectmanager' }
    ])
    // The rename ran on the local backend; the remote profile still has its old name.
    expect(sessionStore.getSessionOwnerHints('s-9')).toEqual([remote])
    expect(storage.readJson<unknown[]>('hermes.desktop.sessionOwnerHints.v1')).toContainEqual(['s-9', remote])
  })

  it("a rename on another machine moves only that machine's tabs", async () => {
    const storage = await import('@/lib/storage')
    const tile = (id: string, connectionId: string) => ({
      dir: 'right',
      ownerRoute: { connectionId, profile: 'nora' },
      storedSessionId: id
    })

    storage.writeJson('hermes.desktop.sessionTiles.v2', {
      __window__: [tile('here', 'local'), tile('there', 'studio')]
    })
    storage.writeJson('hermes.desktop.lastFocusedChat', {
      id: 'there',
      owner: { connectionId: 'studio', profile: 'nora' }
    })

    const { migrateRemoteAgentTabs } = await import('@/store/session-states')
    migrateRemoteAgentTabs({ connectionId: 'studio', from: 'nora', to: 'nadia' })

    const saved = storage.readJson<Record<string, { ownerRoute: unknown }[]>>('hermes.desktop.sessionTiles.v2')
    expect(saved?.__window__.map(t => t.ownerRoute)).toEqual([
      { connectionId: 'local', profile: 'nora' },
      { connectionId: 'studio', profile: 'nadia' }
    ])
    expect(storage.readJson('hermes.desktop.lastFocusedChat')).toEqual({
      id: 'there',
      owner: { connectionId: 'studio', profile: 'nadia' }
    })
  })

  it.each(['studio', 'local'])('a rename on %s moves what this window remembers for that agent only', async machine => {
    const { $connection, getRememberedSessionId, setConnection, setRememberedSessionId } =
      await import('@/store/session')
    const { getLastFocusedChat, setLastFocusedChat } = await import('@/store/last-focused-chat')
    const { migrateRemoteAgentTabs, migrateTilesForProfile } = await import('@/store/session-states')

    const studio = (profile: string) =>
      ({ baseUrl: 'https://studio.example', connectionId: 'studio', mode: 'remote', profile }) as NonNullable<
        ReturnType<typeof $connection.get>
      >

    setConnection(studio('nora'))
    setRememberedSessionId('chat', 'nora')
    setLastFocusedChat('chat', { connection_id: 'studio', id: 'chat', profile: 'nora' })

    if (machine === 'local') {
      await migrateTilesForProfile('nora', 'nadia')
    } else {
      migrateRemoteAgentTabs({ connectionId: machine, from: 'nora', to: 'nadia' })
      setConnection(studio('nadia'))
    }

    const profile = machine === 'local' ? 'nora' : 'nadia'
    expect(getRememberedSessionId(profile)).toBe('chat')
    expect(getLastFocusedChat()).toEqual({ id: 'chat', owner: { connectionId: 'studio', profile } })
  })

  it.each(['studio', 'local'])('a rename on %s re-owns the listed chats of that agent only', async machine => {
    const { $sessions, setSessions } = await import('@/store/session')
    const { migrateRemoteAgentTabs, migrateTilesForProfile } = await import('@/store/session-states')
    setSessions(['local', 'studio'].map(id => ({ connection_id: id, id, profile: 'nora' }) as never))

    await (machine === 'local'
      ? migrateTilesForProfile('nora', 'nadia')
      : migrateRemoteAgentTabs({ connectionId: machine, from: 'nora', to: 'nadia' }))

    expect($sessions.get().map(row => row.profile)).toEqual(machine === 'local' ? ['nadia', 'nora'] : ['nora', 'nadia'])
  })

  it.each(['rename', 'delete'] as const)(
    '%s keeps frame journals scoped and revokes the old profile',
    async operation => {
      // Fresh module instances are intentional: these tests exercise persisted profile ownership.
      const metrics = await import('@/store/desktop-metrics')
      const profiles = await import('@/store/session-states')
      const { $apiRequestScope } = await import('@/api/client')
      const minute = 60_000

      // The focus change publishes its request scope before the metrics hook binds that owner.
      const bind = (requester: Parameters<typeof metrics.bindDesktopMetrics>[0], owner: string) => {
        const [connectionId, profile] = owner.split('|')

        $apiRequestScope.set({ connectionId, profile })
        metrics.bindDesktopMetrics(requester, owner)
      }

      const noon = Date.UTC(2026, 8, 27, 12)

      vi.useFakeTimers({ toFake: ['Date'] })
      immediateMetricsLocks()
      vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible')
      vi.setSystemTime(noon)

      try {
        bind(null, 'local|alpha')
        await setMetricsGate(metrics.captureDesktopMetricsGate, 'on')
        metrics.trackDesktopVisibleTime(11 * minute)
        metrics.recordLongFrames([120])
        vi.setSystemTime(noon + minute)
        metrics.tickDesktopMetrics()
        bind(null, 'remote-1|alpha')
        await setMetricsGate(metrics.captureDesktopMetricsGate, 'on')
        metrics.recordLongFrames([70, 70])
        vi.setSystemTime(noon + 2 * minute)
        metrics.tickDesktopMetrics()

        if (operation === 'rename') {
          await profiles.migrateTilesForProfile('alpha', 'renamed')
        } else {
          profiles.dropTilesForProfile('alpha', { connectionId: 'local', profile: 'alpha' })
        }

        const reports: [string, Record<string, unknown>][] = []

        const requester =
          (owner: string) =>
          async (method: string, params: Record<string, unknown> = {}) => {
            if (method === 'shared_metrics.desktop_long_frames') {
              reports.push([owner, params])
            }

            return { recorded: true } as never
          }

        vi.setSystemTime(noon + 24 * 60 * minute)
        bind(requester('local'), `local|${operation === 'rename' ? 'renamed' : 'alpha'}`)
        await setMetricsGate(metrics.captureDesktopMetricsGate, 'on')

        if (operation === 'rename') {
          await vi.waitFor(() => expect(reports).toHaveLength(1))
          expect(reports[0]).toEqual([
            'local',
            {
              day: '2026-09-27',
              visible_ms: minute,
              frames: [{ bucket: '100ms_to_250ms', count: 1 }]
            }
          ])
          bind(requester('old-name'), 'local|alpha')
          await setMetricsGate(metrics.captureDesktopMetricsGate, 'on')
        }

        bind(requester('remote'), 'remote-1|alpha')
        await setMetricsGate(metrics.captureDesktopMetricsGate, 'on')
        await vi.waitFor(() => expect(reports.some(([owner]) => owner === 'remote')).toBe(true))
        expect(reports.filter(([owner]) => owner !== 'local')).toEqual([
          [
            'remote',
            {
              day: '2026-09-27',
              visible_ms: minute,
              frames: [{ bucket: '50ms_to_100ms', count: 2 }]
            }
          ]
        ])
        expect(reports).toHaveLength(operation === 'rename' ? 2 : 1)
      } finally {
        metrics.resetDesktopMetricsForTests()
        vi.restoreAllMocks()
        vi.unstubAllGlobals()
        vi.useRealTimers()
      }
    }
  )

  it.each(['local', 'studio'])(
    'loads the open chats of an agent renamed on %s again, under its new name',
    async machine => {
      const states = await import('@/store/session-states')
      const other = machine === 'local' ? 'studio' : 'local'
      const chat = (storedSessionId: string, owner: unknown) => ({ messages: [], owner, storedSessionId }) as never
      const dropRuntimeBindings = vi.fn()

      states.setSessionTileDelegate({
        dropRuntimeBindings,
        updateSession: (id: string, update: (state: never) => never) =>
          states.$sessionStates.set({
            ...states.$sessionStates.get(),
            [id]: update(states.$sessionStates.get()[id] as never)
          })
      } as never)
      states.$sessionStates.set({
        main: chat('main', { connectionId: machine, profile: 'alpha' }),
        named: chat('named', 'alpha'),
        side: chat('side', { connectionId: machine, profile: 'alpha' }),
        twin: chat('twin', { connectionId: other, profile: 'alpha' })
      })
      states.$sessionTiles.set([
        { ownerRoute: { connectionId: machine, profile: 'alpha' }, runtimeId: 'side', storedSessionId: 'side' },
        { ownerRoute: { connectionId: other, profile: 'alpha' }, runtimeId: 'twin', storedSessionId: 'twin' }
      ])

      if (machine === 'local') {
        await states.migrateTilesForProfile('alpha', 'renamed')
      } else {
        states.migrateRemoteAgentTabs({ connectionId: machine, from: 'alpha', to: 'renamed' })
      }

      const owners = Object.fromEntries(
        Object.entries(states.$sessionStates.get()).map(([id, state]) => [id, state.owner])
      )
      expect(owners).toEqual({
        main: { connectionId: machine, profile: 'renamed' },
        // A bare name is an agent of This device.
        named: machine === 'local' ? 'renamed' : 'alpha',
        side: { connectionId: machine, profile: 'renamed' },
        twin: { connectionId: other, profile: 'alpha' }
      })
      // Unbound, so the tab loads its chat again; the same-named agent's tab on the other machine keeps running.
      expect(states.$sessionTiles.get().map(tile => tile.runtimeId)).toEqual([undefined, 'twin'])
      expect([...dropRuntimeBindings.mock.calls[0][0]].sort()).toEqual(
        machine === 'local' ? ['main', 'named', 'side'] : ['main', 'side']
      )
    }
  )

  it('does not turn a successful profile rename into a failure when telemetry storage is unavailable', async () => {
    // Keep the actual rename seam, after module loading has initialized its stores.
    const profiles = await import('@/store/session-states')
    const descriptor = Object.getOwnPropertyDescriptor(window, 'localStorage')!

    Object.defineProperty(window, 'localStorage', {
      configurable: true,
      get() {
        throw new DOMException('storage disabled', 'SecurityError')
      }
    })

    try {
      await expect(profiles.migrateTilesForProfile('alpha', 'renamed')).resolves.toBeUndefined()
    } finally {
      Object.defineProperty(window, 'localStorage', descriptor)
    }
  })
})
