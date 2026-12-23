// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { deferred } from '@/test/deferred'
import { makeSessionInfo } from '@/test/session-info'

import type { SidebarSessionsResponse } from './sessions'

vi.mock('@/lib/gateway-rpc', () => ({ isMissingRestEndpoint: () => false }))
vi.mock('@/store/transcript-tail', () => ({ pageHonorsLatestOrder: () => true, recordTranscriptTail: vi.fn() }))
vi.mock('./client', () => ({
  ambientOwnerConnectionId: vi.fn(() => 'prometheus'),
  capabilityScoped: vi.fn(),
  connectionScoped: vi.fn(() => ({})),
  getApiRequestConnection: vi.fn(() => 'prometheus'),
  getApiRequestProfile: vi.fn(() => null),
  hermesApi: vi.fn(),
  profileScoped: vi.fn(() => ({})),
  sessionMutationOwnerPin: vi.fn(() => ({})),
  sessionReadOwnerPin: vi.fn(() => ({}))
}))

const client = await import('./client')

const {
  clearLatestSessionMessagesPrefetch,
  deleteSession,
  getSession,
  getSessionMessages,
  getLatestSessionMessages,
  renameSession,
  searchSessions,
  setSessionArchived,
  setSessionPinnedRemote,
  setSessionUnreadRemote,
  listSidebarSessions,
  listAllProfileSessions,
  listSessions,
  resetSidebarBatchCapability
} = await import('./sessions')

const hermesApi = vi.mocked(client.hermesApi)

beforeEach(() => {
  vi.clearAllMocks()
  clearLatestSessionMessagesPrefetch()
  resetSidebarBatchCapability()
  vi.mocked(client.ambientOwnerConnectionId).mockReturnValue('prometheus')
  vi.mocked(client.getApiRequestConnection).mockReturnValue('prometheus')
  vi.mocked(client.getApiRequestProfile).mockReturnValue(null)
  // Session writes scope through the same helper as reads: a named owner is
  // its own scope, an unnamed one is the ambient (empty) scope.
  vi.mocked(client.capabilityScoped).mockImplementation(scope =>
    typeof scope === 'string' && scope.trim() ? { profile: scope.trim() } : {}
  )
})

describe('immutable list source ownership', () => {
  it.each([listSessions, listAllProfileSessions])('stamps a delayed list with the source it was sent to', async list => {
    const pending = deferred<{ sessions: SessionInfo[] }>()
    vi.mocked(client.getApiRequestConnection).mockReturnValue('remote-a')
    hermesApi.mockReturnValueOnce(pending.promise as never)
    const request = list()
    vi.mocked(client.getApiRequestConnection).mockReturnValue('remote-b')
    pending.resolve({ sessions: [makeSessionInfo({ id: 'same', profile: 'default' })] })

    expect((await request).sessions[0].connection_id).toBe('remote-a')
  })

  it('stamps every sidebar slice before foreground changes and preserves explicit owners', async () => {
    const pending = deferred<SidebarSessionsResponse>()
    vi.mocked(client.getApiRequestConnection).mockReturnValue('remote-a')
    hermesApi.mockReturnValueOnce(pending.promise as never)

    const request = listSidebarSessions({
      recentsProfile: 'all',
      recentsLimit: 50,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    })

    vi.mocked(client.getApiRequestConnection).mockReturnValue('remote-b')
    const served = makeSessionInfo({ id: 'same' })
    const spliced = makeSessionInfo({ id: 'same', connection_id: 'remote-c' })
    pending.resolve({
      recents: { sessions: [served, spliced] },
      cron: { sessions: [{ ...served, source: 'cron' }] },
      messaging: { sessions: [{ ...served, source: 'telegram' }] }
    })
    const result = await request
    expect(result.recents.sessions.map(row => row.connection_id)).toEqual(['remote-a', 'remote-c'])
    expect(result.cron.sessions[0].connection_id).toBe('remote-a')
    expect(result.messaging.sessions[0].connection_id).toBe('remote-a')
  })

  it('keeps connectionless primary lists on their profile-only route', async () => {
    vi.mocked(client.getApiRequestConnection).mockReturnValue(null)
    hermesApi.mockResolvedValueOnce({ sessions: [makeSessionInfo({ id: 'legacy' })] })
    expect((await listSessions()).sessions[0].connection_id).toBeUndefined()
  })
})

describe('deleteSession profile scoping', () => {
  it('scopes the DELETE to the owning profile in the URL (object owner)', async () => {
    // Regression: the sidebar "All Profiles" delete sent the profile only via
    // request.profile, not in the URL. On a remote gateway with no remoteProfile
    // alias the main-process path rewrite left the URL unscoped, so the backend
    // opened its own default state.db, missed the row, and returned
    // {ok:true, already_absent:true} — the row vanished optimistically but was
    // never deleted and came back on refresh. The URL must carry ?profile=.
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)
    // Mirrors the real capabilityScoped for an object owner (remote-stamped row).
    vi.mocked(client.capabilityScoped).mockReturnValue({ profile: 'tommy', connectionId: 'hermes-pi' })

    await deleteSession('sess-1', { connectionId: 'hermes-pi', profile: 'tommy' })

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'DELETE',
      path: expect.stringContaining('/api/sessions/sess-1?profile=tommy'),
      connectionId: 'hermes-pi',
      profile: 'tommy'
    })
  })

  it('scopes the DELETE to the owning profile in the URL (bare string owner)', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)
    // Bare-string owner: capabilityScoped resolves it to a profile scope.
    vi.mocked(client.capabilityScoped).mockReturnValue({ profile: 'tommy' })

    await deleteSession('sess-2', 'tommy')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'DELETE',
      path: expect.stringContaining('/api/sessions/sess-2?profile=tommy')
    })
  })

  it('omits the profile query when no owner is known', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await deleteSession('sess-3')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'DELETE',
      path: expect.stringContaining('/api/sessions/sess-3')
    })
    expect((hermesApi.mock.calls.filter(([request]) => request.method)[0][0] as { path: string }).path).not.toContain('profile=')
  })

  it('keeps an explicit local pin routed to the local pool', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)
    // capabilityScoped drops a 'local' connection id by design; sessionScoped
    // must re-add it so the request stays pinned to this device.
    vi.mocked(client.capabilityScoped).mockReturnValue({ profile: 'tommy' })

    await deleteSession('sess-4', { connectionId: 'local', profile: 'tommy' })

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'DELETE',
      path: expect.stringContaining('/api/sessions/sess-4?profile=tommy'),
      connectionId: 'local',
      profile: 'tommy'
    })
  })
})

describe('getSession dial priority', () => {
  it('does not dial an explicitly scoped session read foreground', async () => {
    // The scope helper tags every explicit scope foreground (#111651); the
    // cross-profile probe loop in resolveStoredSession would otherwise cold-start
    // every other profile on the reserved slot during a boot-time resume.
    hermesApi.mockResolvedValue({ id: 'sess-5' } as never)
    vi.mocked(client.capabilityScoped).mockReturnValue({ priority: 'foreground', profile: 'tommy' })

    await getSession('sess-5', { connectionId: 'local', profile: 'tommy' })

    expect(hermesApi.mock.calls[0][0]).toMatchObject({ profile: 'tommy', connectionId: 'local' })
    expect(hermesApi.mock.calls[0][0]).not.toHaveProperty('priority')
  })
})

describe('setSessionArchived profile scoping', () => {
  it('carries the owning profile in the PATCH body', async () => {
    // Same class as the unscoped DELETE: the PATCH handler reads its target DB
    // from body.profile, so archiving a foreign-profile session must send it in
    // the body, not only as request.profile (Electron routing), or on a remote
    // gateway the archive lands on the wrong state.db and silently no-ops.
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await setSessionArchived('sess-a', true, 'tommy')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      path: '/api/sessions/sess-a',
      profile: 'tommy',
      body: { archived: true, pinned: false, profile: 'tommy' }
    })
  })

  it('falls back to the ACTIVE profile in the body when no owner is given', async () => {
    // Multiplex-only: the PATCH handler resolves its state.db from
    // `body.profile` and there is no per-profile backend whose HERMES_HOME
    // could stand in. An unnamed owner therefore has to mean "the profile I am
    // looking at" — otherwise the archive lands on the shared backend's own
    // state.db and silently no-ops.
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)
    vi.mocked(client.getApiRequestProfile).mockReturnValue('beta')

    await setSessionArchived('sess-b', false)

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      profile: 'beta',
      body: { archived: false, profile: 'beta' }
    })
  })

  it('omits the profile from the body only when there is no active profile at all', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await setSessionArchived('sess-b2', false)

    const req = hermesApi.mock.calls.filter(([request]) => request.method)[0][0] as { body: Record<string, unknown> }
    expect(req).toMatchObject({ method: 'PATCH', body: { archived: false } })
    expect(req.body).not.toHaveProperty('profile')
    expect(req.body).not.toHaveProperty('pinned')
  })
})

describe('setSessionPinnedRemote / setSessionUnreadRemote profile scoping', () => {
  it('carries the owning profile in the pin PATCH body', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await setSessionPinnedRemote('sess-p', true, 'tommy')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      path: '/api/sessions/sess-p',
      profile: 'tommy',
      body: { pinned: true, profile: 'tommy' }
    })
  })

  it('carries the owning profile in the unread PATCH body', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await setSessionUnreadRemote('sess-u', true, 'tommy')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      path: '/api/sessions/sess-u',
      profile: 'tommy',
      body: { unread: true, profile: 'tommy' }
    })
  })

  it('omits the profile from the body when none is given', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await setSessionPinnedRemote('sess-p2', false)

    const req = hermesApi.mock.calls.filter(([request]) => request.method)[0][0] as { body: Record<string, unknown> }
    expect(req).toMatchObject({ method: 'PATCH', body: { pinned: false } })
    expect(req.body).not.toHaveProperty('profile')
  })

  it('falls back to the ACTIVE profile in the body when no owner is given', async () => {
    hermesApi.mockResolvedValue({ ok: true, exists: true, runtime_revision: 5, runtime_generation: 2 } as never)
    vi.mocked(client.getApiRequestProfile).mockReturnValue('beta')

    await setSessionPinnedRemote('sess-p2', false)

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      profile: 'beta',
      body: { pinned: false, profile: 'beta' }
    })
  })
})

describe('renameSession profile scoping', () => {
  it('carries the owning profile in the PATCH body and request', async () => {
    hermesApi.mockResolvedValue({ ok: true, title: 'Prep Butler', exists: true, runtime_revision: 5, runtime_generation: 2 } as never)

    await renameSession('sess-r', 'Prep Butler', 'personal')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      path: '/api/sessions/sess-r',
      profile: 'personal',
      body: { title: 'Prep Butler', profile: 'personal' }
    })
  })

  it('falls back to the active request profile when the argument is omitted', async () => {
    hermesApi.mockResolvedValue({ ok: true, title: 'Prep Butler', exists: true, runtime_revision: 5, runtime_generation: 2 } as never)
    vi.mocked(client.getApiRequestProfile).mockReturnValue('personal')

    await renameSession('sess-r2', 'Prep Butler')

    expect(hermesApi.mock.calls.filter(([request]) => request.method)[0][0]).toMatchObject({
      method: 'PATCH',
      path: '/api/sessions/sess-r2',
      profile: 'personal',
      body: { title: 'Prep Butler', profile: 'personal' }
    })
    vi.mocked(client.getApiRequestProfile).mockReturnValue(null)
  })
})

describe('listSidebarSessions remote ownership', () => {
  it('stamps active remote rows so a later resume stays on their gateway', async () => {
    hermesApi.mockResolvedValue({
      cron: { sessions: [] },
      messaging: { sessions: [] },
      recents: {
        sessions: [{ id: 'remote-session', profile: 'default', source: 'desktop', title: 'Remote chat' }]
      }
    } as never)

    const result = await listSidebarSessions({
      recentsProfile: 'default',
      recentsLimit: 40,
      recentsExclude: [],
      cronLimit: 20,
      messagingLimit: 40,
      messagingExclude: []
    })

    expect(result.recents.sessions[0]).toMatchObject({ connection_id: 'prometheus', id: 'remote-session' })
  })
})

describe('listSidebarSessions storage health', () => {
  it('passes the backend corrupt-store map through so the sidebar can say why it is empty', async () => {
    const response = {
      cron: { sessions: [] },
      errors: [{ error: 'database disk image is malformed', profile: 'default' }],
      messaging: { sessions: [] },
      recents: { sessions: [] },
      storage: { default: 'corrupt' }
    } satisfies SidebarSessionsResponse

    // SAFETY: vi cannot infer a concrete return from the generic hermesApi signature;
    // `satisfies` above checks the exact endpoint contract before it crosses the mock boundary.
    hermesApi.mockResolvedValue(response as never)

    const result = await listSidebarSessions({
      recentsProfile: 'all',
      recentsLimit: 40,
      recentsExclude: [],
      cronLimit: 20,
      messagingLimit: 40,
      messagingExclude: []
    })

    expect(result.storage).toEqual({ default: 'corrupt' })
  })
})

describe('session reads pin the owner connection (#125372)', () => {
  beforeEach(() => {
    // Ambient default: no explicit pin, no owner stamp.
    hermesApi.mockResolvedValue({ messages: [], sessions: [], total: 0 } as never)
    vi.mocked(client.capabilityScoped).mockReturnValue({})
    vi.mocked(client.sessionReadOwnerPin).mockReturnValue({})
  })

  it('pins getSession to the session owner when the ambient scope differs', async () => {
    // Regression: a session-scoped read dispatched on the WINDOW's ambient
    // connection scope. With a registered remote exposing a same-named
    // profile, the wrong backend answered 404 "Session not found" in both
    // directions. The read must carry the owner's connectionId (+ backend
    // profile when the caller named none) so Electron routes to the owner.
    vi.mocked(client.sessionReadOwnerPin).mockImplementation((id: string) =>
      id === 'remote-owned' ? { connectionId: 'dale-home-lan-9119', profile: 'default' } : {}
    )

    await getSession('remote-owned')

    expect(hermesApi.mock.calls[0][0]).toMatchObject({
      path: '/api/sessions/remote-owned?profile=default',
      connectionId: 'dale-home-lan-9119'
    })
  })

  it('keeps an explicit (connection, profile) pin authoritative in getLatestSessionMessages', async () => {
    // Explicit caller pin: the real capabilityScoped resolves it; the owner
    // lookup must not override it.
    vi.mocked(client.capabilityScoped).mockReturnValue({ profile: 'tommy', connectionId: 'other-conn' })

    await getLatestSessionMessages('sess-y', { connectionId: 'other-conn', profile: 'tommy' })

    expect(hermesApi.mock.calls[0][0]).toMatchObject({
      connectionId: 'other-conn',
      profile: 'tommy'
    })
  })
})

describe('searchSessions profile scope', () => {
  it('searches the given profile instead of the primary backend', async () => {
    // Unscoped, the primary searched its launch profile while the sidebar showed another.
    hermesApi.mockResolvedValue({ results: [] } as never)
    vi.mocked(client.profileScoped).mockImplementation(profile => (profile ? { priority: 'foreground', profile } : {}))

    await searchSessions('zebra', 'research')

    expect(hermesApi.mock.calls[0][0]).toMatchObject({
      path: '/api/sessions/search?q=zebra&profile=research',
      profile: 'research'
    })
  })
})

describe('listAllProfileSessions multi-connection windowing', () => {
  it('keeps up to limit rows per connection instead of dropping remote-only profiles behind local rows', async () => {
    hermesApi.mockResolvedValue({
      sessions: [
        ...Array.from({ length: 5 }, (_, index) => ({
          connection_id: 'local',
          id: `local-${index}`,
          last_active: 2000 - index,
          profile: 'default'
        })),
        ...Array.from({ length: 3 }, (_, index) => ({
          connection_id: 'remote-b',
          id: `remote-${index}`,
          last_active: 1000 - index,
          profile: 'agent-a'
        }))
      ],
      total: 8
    } as never)

    const result = await listAllProfileSessions(5, 1, 'exclude', 'recent', 'all')

    expect(result.sessions.filter(s => s.connection_id === 'local')).toHaveLength(5)
    expect(result.sessions.filter(s => s.connection_id === 'remote-b').map(s => s.id)).toEqual([
      'remote-0',
      'remote-1',
      'remote-2'
    ])
  })

  it('preserves uncovered_connections on every slice in listSidebarSessionsLegacy fallback', async () => {
    hermesApi.mockImplementation(async request => {
      if (request.path.startsWith('/api/profiles/sessions/sidebar')) {
        throw new Error('404: {"detail":"Not Found"}')
      }

      return {
        sessions: [{ connection_id: 'local', id: 'local-1', profile: 'default' }],
        total: 1,
        uncovered_connections: ['mini']
      } as never
    })

    // Make the client report the 404 as a missing REST endpoint for this test.
    const rpc = await import('@/lib/gateway-rpc')
    const spy = vi.spyOn(rpc, 'isMissingRestEndpoint').mockReturnValue(true)

    try {
      const sidebar = await listSidebarSessions({
        cronLimit: 20,
        messagingExclude: [],
        messagingLimit: 40,
        recentsExclude: [],
        recentsLimit: 50,
        recentsProfile: 'all'
      })

      expect(sidebar.recents.uncovered_connections).toEqual(['mini'])
      expect(sidebar.cron.uncovered_connections).toEqual(['mini'])
      expect(sidebar.messaging.uncovered_connections).toEqual(['mini'])
    } finally {
      spy.mockRestore()
      resetSidebarBatchCapability()
    }
  })

  it('preserves connection-tagged slice errors when primary and secondary both report partial failures', async () => {
    hermesApi.mockResolvedValueOnce({
      cron: { sessions: [] },
      errors: [{ connection_id: 'local', error: 'primary locked', profile: 'default' }],
      messaging: { sessions: [] },
      recents: {
        errors: [
          { connection_id: 'local', error: 'primary locked', profile: 'default' },
          { connection_id: 'mini', error: 'remote locked', profile: 'work' }
        ],
        sessions: [{ connection_id: 'mini', id: 'mini-ok', profile: 'default' }]
      }
    } as never)

    const sidebar = await listSidebarSessions({
      cronLimit: 20,
      messagingExclude: [],
      messagingLimit: 40,
      recentsExclude: [],
      recentsLimit: 50,
      recentsProfile: 'all'
    })

    expect(sidebar.recents.errors).toEqual([
      { connection_id: 'local', error: 'primary locked', profile: 'default' },
      { connection_id: 'mini', error: 'remote locked', profile: 'work' }
    ])
    // Slices without their own errors still fall back to top-level errors.
    expect(sidebar.cron.errors).toEqual([
      { connection_id: 'local', error: 'primary locked', profile: 'default' }
    ])
  })

  it('forwards inline_images=false and tool_preview_chars when requested', async () => {
    vi.mocked(client.hermesApi).mockResolvedValueOnce({ messages: [], session_id: 's1' } as never)
    await getSessionMessages('s1', undefined, {
      includeCompacted: true,
      inlineImages: false,
      limit: 1,
      order: 'latest',
      toolPreviewChars: 1
    })
    expect(client.hermesApi).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/sessions/s1/messages?limit=1&order=latest&include_compacted=true&inline_images=false&tool_preview_chars=1'
      })
    )

    vi.mocked(client.hermesApi).mockResolvedValueOnce({ messages: [], session_id: 's1' } as never)
    await getSessionMessages('s1', undefined, { limit: 1 })
    expect(client.hermesApi).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: '/api/sessions/s1/messages?limit=1'
      })
    )
  })
})
