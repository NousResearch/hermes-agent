// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  AUDIO_SPEAK_MAX_REQUEST_TIMEOUT_MS,
  AUDIO_SPEAK_MIN_REQUEST_TIMEOUT_MS,
  AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS,
  AUDIO_TRANSCRIBE_MAX_REQUEST_TIMEOUT_MS,
  AUDIO_TRANSCRIBE_MIN_REQUEST_TIMEOUT_MS,
  audioSpeakRequestTimeoutMs,
  audioTranscribeRequestTimeoutMs,
  deleteProfile,
  deleteSession,
  getAllSessionMessages,
  getCustomEndpoints,
  getGlobalModelInfo,
  getGlobalModelOptions,
  getLatestSessionMessages,
  getOlderSessionMessages,
  getProfiles,
  getSession,
  getSessionMessages,
  getStatus,
  LATEST_SESSION_MESSAGES_LIMIT,
  listAllProfileSessions,
  listSessions,
  listSidebarSessions,
  pluginSocket,
  resetSidebarBatchCapability,
  setApiRequestConnection,
  setApiRequestProfile,
  setSttLease,
  speakText,
  TOOL_OUTPUT_PREVIEW_CHARS,
  transcribeAudio,
  triggerCronJob
} from './hermes'
import { $transcriptTailBySessionId, transcriptTailState } from './store/transcript-tail'

const emptySessionsResponse = {
  limit: 0,
  offset: 0,
  sessions: [],
  total: 0
}

describe('Hermes REST helpers', () => {
  let api: ReturnType<typeof vi.fn>

  beforeEach(() => {
    resetSidebarBatchCapability()
    api = vi.fn().mockResolvedValue(emptySessionsResponse)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api }
    })
  })

  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    vi.restoreAllMocks()
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('B5 fetches pinned one-shots once only on legacy coverage', async () => {
    const pinnedRows = (slice: unknown) =>
      (slice as { pinned_oneshots?: Array<{ id: string }> }).pinned_oneshots
    const request = {
      recentsProfile: 'default', recentsLimit: 20,
      recentsExclude: ['cron', 'oneshot'], cronLimit: 20,
      messagingLimit: 20, messagingExclude: ['oneshot']
    }
    const row = (id: string, pinned: boolean, profile = 'default') => ({
      id, profile, source: 'oneshot', pinned, message_count: 1, last_active: 10
    })
    const ordinary = row('U', false)
    const pin1 = row('O1', true)
    const pin2 = row('O2', true)
    const batch = (recents: Record<string, unknown>) => ({
      recents, cron: { sessions: [] }, messaging: { sessions: [] }
    })

    // Native coverage, including a compact empty slice, requires no compatibility read.
    api.mockResolvedValueOnce(batch({ sessions: [], pinned_oneshots: [pin1, pin2] }))
    const native = await listSidebarSessions(request)
    expect(pinnedRows(native.recents)?.map(row => row.id)).toEqual(['O1', 'O2'])
    expect(api).toHaveBeenCalledTimes(1)

    api.mockReset()
    api.mockResolvedValueOnce(batch({ sessions: [], pinned_oneshots: [] }))
    expect(pinnedRows((await listSidebarSessions(request)).recents)).toEqual([])
    expect(api).toHaveBeenCalledTimes(1)

    // An old successful batch with no field gets one scoped read; ordinary unpinned rows are discarded.
    api.mockReset()
    api.mockResolvedValueOnce(batch({ sessions: [] }))
    api.mockResolvedValueOnce({ sessions: [ordinary, pin1, pin2], total: 3 })
    const legacy = await listSidebarSessions(request)
    expect(api).toHaveBeenCalledTimes(2)
    expect(api.mock.calls[1][0].path).toContain('/api/profiles/sessions?limit=1&offset=0&min_messages=1')
    expect(api.mock.calls[1][0].path).toContain('&profile=default&source=oneshot')
    expect(pinnedRows(legacy.recents)?.map(row => row.id)).toEqual(['O1', 'O2'])
    expect(pinnedRows(legacy.recents)?.some(row => row.id === 'U')).toBe(false)

    // A pooled all-profile response without coverage still uses a single fallback read.
    api.mockReset()
    api.mockResolvedValueOnce(batch({ sessions: [] }))
    api.mockResolvedValueOnce({ sessions: [pin1, row('worker-pin', true, 'worker')], total: 2 })
    const pooled = await listSidebarSessions({ ...request, recentsProfile: 'all' })
    expect(api).toHaveBeenCalledTimes(2)
    expect(pinnedRows(pooled.recents)?.map(item => item.id)).toEqual(['O1', 'worker-pin'])

    // A failed sibling must not make a healthy grant disappear or turn
    // missing rows into proof of an unpin. Never re-fetch a denied grant.
    const errors = [{ profile: 'worker', error: 'unavailable' }]
    const profiles_failed = { worker: { failed: true, retry: true, error: 'unavailable' } }
    for (const nativePage of [true, false]) {
      api.mockReset()
      if (nativePage) {
        api.mockResolvedValueOnce(batch({ sessions: [], pinned_oneshots: [pin1], errors, profiles_failed }))
      } else {
        api.mockResolvedValueOnce(batch({ sessions: [] }))
        api.mockResolvedValueOnce({ sessions: [pin1], errors, total: 1 })
      }
      const { recents } = await listSidebarSessions({ ...request, recentsProfile: 'all' })
      expect(api).toHaveBeenCalledTimes(nativePage ? 1 : 2)
      expect(pinnedRows(recents)?.map(item => item.id)).toEqual(['O1'])
      expect(recents.errors).toEqual(errors)
      expect.soft(recents.retry).toBe(true)
    }

    // A batch 404 is a capability miss: the three legacy slices plus exactly one supplement read.
    api.mockReset()
    api.mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'))
    api.mockResolvedValueOnce({ sessions: [ordinary], total: 1 })
    api.mockResolvedValueOnce({ sessions: [], total: 0 })
    api.mockResolvedValueOnce({ sessions: [], total: 0 })
    api.mockResolvedValueOnce({ sessions: [ordinary, pin1, pin2], total: 3 })
    const missingRoute = await listSidebarSessions(request)
    expect(api).toHaveBeenCalledTimes(5)
    expect(api.mock.calls[4][0].path).toContain('&profile=default&source=oneshot')
    expect(pinnedRows(missingRoute.recents)?.map(row => row.id)).toEqual(['O1', 'O2'])

    resetSidebarBatchCapability()
    setApiRequestConnection('route-a')
    api.mockReset()
    api.mockImplementationOnce(async () => {
      setApiRequestConnection('route-b')
      return batch({ sessions: [] })
    })
    const routeChanged = await listSidebarSessions(request)
    expect(api).toHaveBeenCalledTimes(1)
    expect(pinnedRows(routeChanged.recents)).toBeUndefined()
    expect(routeChanged.recents.retry).toBe(true)
    setApiRequestConnection(null)

    // An explicit failed scope and a missing owner are unverified, never successful empty coverage.
    api.mockReset()
    api.mockResolvedValueOnce(batch({ failed: true, retry: true, errors: [{ profile: 'default', error: 'locked' }] }))
    const failed = await listSidebarSessions(request)
    expect(api).toHaveBeenCalledTimes(1)
    expect(pinnedRows(failed.recents)).toBeUndefined()
    expect(failed.recents.failed).toBe(true)
    expect(failed.recents.retry).toBe(true)

    for (const bad of [null, [{ ...pin1, profile: '' }], [{ ...pin1, profile: 'foreign' }], [{ ...pin1, pinned: 'yes' }]]) {
      api.mockReset()
      api.mockResolvedValueOnce(batch({ sessions: [], pinned_oneshots: bad }))
      const malformed = await listSidebarSessions(request)
      expect(api).toHaveBeenCalledTimes(1)
      expect(pinnedRows(malformed.recents)).toBeUndefined()
      expect(malformed.recents.retry).toBe(true)
    }

    api.mockReset()
    api.mockResolvedValueOnce(batch({ sessions: [] }))
    api.mockRejectedValueOnce(new Error('unavailable'))
    const missingOwner = await listSidebarSessions(request)
    expect(pinnedRows(missingOwner.recents)).toBeUndefined()
    expect(missingOwner.recents.retry).toBe(true)
    expect(api).toHaveBeenCalledTimes(2)

    // No exclusion means no compatibility fetch, even if the old batch omits the field.
    api.mockReset()
    api.mockResolvedValueOnce(batch({ sessions: [] }))
    const included = await listSidebarSessions({ ...request, recentsExclude: ['cron'] })
    expect(api).toHaveBeenCalledTimes(1)
    expect(pinnedRows(included.recents)).toBeUndefined()
  })

  it('batches the sidebar slices into a single request with per-slice limits + excludes', async () => {
    api.mockResolvedValue({ recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } })

    await listSidebarSessions({
      recentsProfile: 'work',
      recentsLimit: 30,
      recentsExclude: ['cron', 'tool'],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: ['cron', 'desktop']
    })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path:
          '/api/profiles/sessions/sidebar?recents_profile=work&recents_limit=30&cron_limit=50' +
          '&messaging_limit=100&recents_exclude=cron%2Ctool&messaging_exclude=cron%2Cdesktop'
      })
    )
  })

  it('routes session, profile, and model reads through the active registry source', async () => {
    api.mockImplementation(async ({ path }: { path: string }) =>
      path.startsWith('/api/profiles/sessions/sidebar')
        ? { recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } }
        : emptySessionsResponse
    )
    setApiRequestConnection('personal')

    await listSessions()
    await listAllProfileSessions()
    await listSidebarSessions({
      recentsProfile: 'default',
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 20,
      messagingLimit: 20,
      messagingExclude: []
    })
    await getProfiles()
    await getGlobalModelInfo()

    for (const call of api.mock.calls) {
      expect(call[0]).toEqual(expect.objectContaining({ connectionId: 'personal' }))
    }
  })

  it('keeps an explicit This device source on REST requests', async () => {
    setApiRequestConnection('local')

    await getProfiles()

    expect(api).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local', path: '/api/profiles' }))
  })

  it('routes the batched sidebar refresh through the active backend scope', async () => {
    setApiRequestConnection('cubi')
    setApiRequestProfile('default')
    api.mockResolvedValue({ recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } })

    await listSidebarSessions({
      recentsProfile: 'default',
      recentsLimit: 20,
      recentsExclude: ['cron'],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: ['cron', 'desktop']
    })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: 'cubi',
        profile: 'default',
        path: expect.stringContaining('/api/profiles/sessions/sidebar?recents_profile=default')
      })
    )
  })

  it('routes legacy profile-session slices through the active backend scope', async () => {
    setApiRequestConnection('cubi')
    setApiRequestProfile('default')

    await listAllProfileSessions(20, 1, 'exclude', 'recent', 'default')

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: 'cubi',
        profile: 'default',
        path: expect.stringContaining('/api/profiles/sessions?')
      })
    )
  })

  it('does not stamp ambient profile onto unscoped helpers', async () => {
    setApiRequestProfile('iris')

    await getProfiles()

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/profiles'
      })
    )
    expect(api.mock.calls[0][0]).not.toHaveProperty('profile')
  })

  it('pins the profile list to an explicit (connection, profile) scope', async () => {
    setApiRequestConnection('remote-a')
    setApiRequestProfile('iris')

    await getProfiles({ connectionId: 'remote-b', profile: 'scout' })
    await getProfiles({ connectionId: 'local', profile: 'default' })

    expect(api.mock.calls.map(([request]) => request)).toEqual([
      expect.objectContaining({ connectionId: 'remote-b', profile: 'scout', path: '/api/profiles' }),
      expect.objectContaining({ connectionId: 'local', profile: 'default', path: '/api/profiles' })
    ])
  })

  it('preserves ambient and explicit-local ownership for session and profile requests', async () => {
    setApiRequestConnection('remote-a')
    api.mockResolvedValue({ ...emptySessionsResponse, exists: true, runtime_revision: 9, runtime_generation: 2 })

    await getSession('ambient-session')
    await getSessionMessages('ambient-session')
    await deleteSession('ambient-session')

    for (const call of api.mock.calls) {
      expect(call[0]).toEqual(expect.objectContaining({ connectionId: 'remote-a' }))
    }

    api.mockClear()
    const localScope = { connectionId: 'local', profile: 'worker' }

    await getSession('local-session', localScope)
    await getSessionMessages('local-session', localScope)
    await deleteSession('local-session', localScope)
    await deleteProfile('worker', localScope)

    for (const call of api.mock.calls) {
      expect(call[0]).toEqual(expect.objectContaining({ connectionId: 'local', profile: 'worker' }))
    }
  })

  it('defaults missing sidebar slices to empty session arrays', async () => {
    api.mockResolvedValue({})

    const result = await listSidebarSessions({
      recentsProfile: 'all',
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    })

    expect(result.recents.sessions).toEqual([])
    expect(result.cron.sessions).toEqual([])
    expect(result.messaging.sessions).toEqual([])
  })

  it('counts pinned rows toward a full legacy page so older sessions stay reachable', async () => {
    // #81484: pins inside the window take LIMIT slots. 3 pinned + 17 unpinned
    // against a cap of 20 IS a full page; discounting the pins read 17 < 20
    // and the load-more row never mounted.
    const row = (id: string, pinned: boolean) => ({ id, title: id, profile: 'default', pinned })

    const recents = [
      ...Array.from({ length: 3 }, (_, i) => row(`pinned-${i}`, true)),
      ...Array.from({ length: 17 }, (_, i) => row(`recent-${i}`, false))
    ]

    api.mockImplementation(({ path }: { path: string }) => {
      if (path.startsWith('/api/profiles/sessions/sidebar')) {
        return Promise.reject(new Error('404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'))
      }

      if (path.includes('source=cron') || path.includes('exclude_sources=')) {
        return Promise.resolve({ ...emptySessionsResponse, sessions: [], total: 0 })
      }

      return Promise.resolve({ ...emptySessionsResponse, sessions: recents, total: recents.length })
    })

    const result = await listSidebarSessions({
      recentsProfile: 'default',
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    })

    expect(result.recents.profiles_truncated).toEqual({ default: true })
  })

  it('falls back to the per-slice endpoint when the batched route 404s on an older backend', async () => {
    const row = (id: string) => ({ id, title: id, profile: 'default' })

    api.mockImplementation(({ path }: { path: string }) => {
      if (path.startsWith('/api/profiles/sessions/sidebar')) {
        // The exact skew failure: Electron surfaces the backend catch-all.
        return Promise.reject(
          new Error(
            'Error invoking remote method \'hermes:api\': Error: 404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'
          )
        )
      }

      if (path.includes('source=cron')) {
        return Promise.resolve({ ...emptySessionsResponse, sessions: [row('cron-1')], total: 1 })
      }

      if (path.includes('exclude_sources=cron%2Cdesktop')) {
        return Promise.resolve({ ...emptySessionsResponse, sessions: [row('msg-1')], total: 1 })
      }

      return Promise.resolve({
        ...emptySessionsResponse,
        sessions: [row('recent-1')],
        total: 7,
        profile_totals: { default: 7 }
      })
    })

    const result = await listSidebarSessions({
      recentsProfile: 'work',
      recentsLimit: 30,
      recentsExclude: ['cron', 'tool'],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: ['cron', 'desktop']
    })

    // Slices reassembled from the legacy per-slice route with the same
    // scoping: every section follows the caller's profile.
    expect(result.recents.sessions.map(s => s.id)).toEqual(['recent-1'])
    // One row back against a 30-row window: the profile is fully loaded, so
    // the legacy path must not claim there's another page.
    expect(result.recents.profiles_truncated).toEqual({ default: false })
    expect(result.cron.sessions.map(s => s.id)).toEqual(['cron-1'])
    expect(result.messaging.sessions.map(s => s.id)).toEqual(['msg-1'])

    const paths = api.mock.calls.map(call => (call[0] as { path: string }).path)
    expect(paths.filter(p => p.startsWith('/api/profiles/sessions/sidebar'))).toHaveLength(1)
    expect(paths.filter(p => p.startsWith('/api/profiles/sessions?'))).toHaveLength(3)
    expect(
      paths.filter(path => path.startsWith('/api/profiles/sessions?') && path.includes('profile=work'))
    ).toHaveLength(3)
    expect(paths.some(path => path.includes('profile=all'))).toBe(false)
    expect(paths).toContainEqual(expect.stringContaining('source=cron'))
    expect(paths).toContainEqual(expect.stringContaining('exclude_sources=cron%2Ctool'))
  })

  it('keeps per-slice errors on the legacy fallback so a cron failure does not taint recents', async () => {
    resetSidebarBatchCapability()
    const row = (id: string) => ({ id, title: id, profile: 'default' })

    api.mockImplementation(({ path }: { path: string }) => {
      if (path.startsWith('/api/profiles/sessions/sidebar')) {
        return Promise.reject(new Error('404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'))
      }

      if (path.includes('source=cron')) {
        return Promise.resolve({
          ...emptySessionsResponse,
          sessions: [],
          errors: [{ profile: 'default', error: 'disk I/O error' }]
        })
      }

      return Promise.resolve({ ...emptySessionsResponse, sessions: [row('recent-1')] })
    })

    const result = await listSidebarSessions({
      recentsProfile: 'default',
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    })

    expect(result.recents.sessions.map(s => s.id)).toEqual(['recent-1'])
    expect(result.recents.errors).toBeUndefined()
    expect(result.cron.errors).toEqual([{ profile: 'default', error: 'disk I/O error' }])
    expect(result.errors).toBeUndefined()
  })

  it('remembers endpoint-missing and skips re-probing the batched route on later refreshes', async () => {
    api.mockImplementation(({ path }: { path: string }) =>
      path.startsWith('/api/profiles/sessions/sidebar')
        ? Promise.reject(new Error('404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'))
        : Promise.resolve(emptySessionsResponse)
    )

    const req = {
      recentsProfile: 'all' as const,
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    }

    await listSidebarSessions(req)
    await listSidebarSessions(req)

    const batchedProbes = api.mock.calls.filter(call =>
      (call[0] as { path: string }).path.startsWith('/api/profiles/sessions/sidebar')
    )

    // First refresh probes once and learns; the second goes straight to the
    // per-slice route (3 calls each refresh, no repeated dead probe).
    expect(batchedProbes).toHaveLength(1)
    expect(api.mock.calls.length).toBe(1 + 3 + 3)
  })

  it('re-probes the batched route after a gateway switch resets the capability flag', async () => {
    api.mockImplementation(({ path }: { path: string }) =>
      path.startsWith('/api/profiles/sessions/sidebar')
        ? Promise.reject(new Error('404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'))
        : Promise.resolve(emptySessionsResponse)
    )

    const req = {
      recentsProfile: 'all' as const,
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    }

    await listSidebarSessions(req)
    // Soft gateway switch: the next backend may support the batched route.
    resetSidebarBatchCapability()
    api.mockResolvedValue({ recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } })

    const result = await listSidebarSessions(req)

    const batchedProbes = api.mock.calls.filter(call =>
      (call[0] as { path: string }).path.startsWith('/api/profiles/sessions/sidebar')
    )

    expect(batchedProbes).toHaveLength(2)
    expect(result.recents.sessions).toEqual([])
  })

  it('keeps the endpoint-missing verdict on the gateway that 404d, not the one picked next', async () => {
    api.mockImplementation(({ connectionId, path }: { connectionId?: string; path: string }) =>
      path.startsWith('/api/profiles/sessions/sidebar') && connectionId === 'old-gateway'
        ? Promise.reject(new Error('404: {"detail":"No such API endpoint: /api/profiles/sessions/sidebar"}'))
        : Promise.resolve(
            path.startsWith('/api/profiles/sessions/sidebar')
              ? { recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } }
              : emptySessionsResponse
          )
    )

    const req = {
      recentsProfile: 'all' as const,
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    }

    const batchedProbesOn = (connectionId: string) =>
      api.mock.calls.filter(call => {
        const arg = call[0] as { connectionId?: string; path: string }

        return arg.connectionId === connectionId && arg.path.startsWith('/api/profiles/sessions/sidebar')
      })

    setApiRequestConnection('old-gateway')
    await listSidebarSessions(req)
    // A sidebar gateway pick re-scopes requests in place; nothing resets.
    setApiRequestConnection('new-gateway')
    await listSidebarSessions(req)
    await listSidebarSessions(req)
    setApiRequestConnection('old-gateway')
    await listSidebarSessions(req)

    expect(batchedProbesOn('new-gateway')).toHaveLength(2)
    expect(batchedProbesOn('old-gateway')).toHaveLength(1)
  })

  it('does NOT fall back on transient failures — only endpoint-missing shapes trigger legacy mode', async () => {
    api.mockRejectedValue(new Error('Request timed out after 60000ms'))

    await expect(
      listSidebarSessions({
        recentsProfile: 'all',
        recentsLimit: 20,
        recentsExclude: [],
        cronLimit: 50,
        messagingLimit: 100,
        messagingExclude: []
      })
    ).rejects.toThrow('timed out')

    // One call: the batched probe. No legacy fan-out, no sticky degradation.
    expect(api).toHaveBeenCalledTimes(1)

    // And the next refresh still uses the batched route.
    api.mockResolvedValue({ recents: { sessions: [] }, cron: { sessions: [] }, messaging: { sessions: [] } })
    await listSidebarSessions({
      recentsProfile: 'all',
      recentsLimit: 20,
      recentsExclude: [],
      cronLimit: 50,
      messagingLimit: 100,
      messagingExclude: []
    })

    expect((api.mock.calls[1][0] as { path: string }).path).toMatch(/^\/api\/profiles\/sessions\/sidebar\?/)
  })

  it('waits for synchronous cron triggers as a long-running operation', async () => {
    api.mockResolvedValue({ id: 'job-1' })

    await triggerCronJob('job-1')

    const request = api.mock.calls[0]?.[0]
    expect(request).toEqual(
      expect.objectContaining({
        path: '/api/cron/jobs/job-1/trigger',
        method: 'POST'
      })
    )
    expect(request.timeoutMs).toBeGreaterThanOrEqual(60 * 60 * 1000)
  })

  it('keeps the liveness poll on the short default so a dead backend fails fast', async () => {
    api.mockResolvedValue({})
    api.mockClear()

    await getStatus()

    // /api/status must NOT carry the long startup timeout — it is the runtime
    // liveness probe and has to fail quickly when the backend drops.
    const call = api.mock.calls[0]?.[0] as { path: string; timeoutMs?: number }
    expect(call.path).toBe('/api/status')
    expect(call.timeoutMs).toBeUndefined()
  })

  it('bounds the live model metadata probe so a dead provider cannot hold the settings page', async () => {
    api.mockResolvedValue({})
    api.mockClear()

    await getGlobalModelInfo()

    // /api/model/info resolves the live context window by probing the
    // configured provider; it carries its own short budget rather than the
    // 60s startup timeout so Model Settings degrades instead of hanging
    // when the provider backend is unreachable (#63214).
    //
    // The backend bounds the same probe with _MODEL_INFO_PROBE_BUDGET_S = 5.0
    // (hermes_cli/web_routers/models.py) and then answers with its fallback.
    // The app budget must stay strictly above it, or an equal deadline rejects
    // that valid fallback before it arrives.
    const BACKEND_PROBE_BUDGET_MS = 5_000
    const call = api.mock.calls[0]?.[0] as { path: string; timeoutMs?: number }
    expect(call.path).toBe('/api/model/info')
    expect(call.timeoutMs).toBe(10_000)
    expect(call.timeoutMs).toBeGreaterThan(BACKEND_PROBE_BUDGET_MS)
  })

  // Explicit profile/connection writes (deleting a profile) carry the foreground
  // dial tag; session reads stay on the ambient default (#111651).
  it('tags cross-profile message reads for Electron routing and backend lookup', async () => {
    api.mockResolvedValue({ messages: [], session_id: 'session-1' })

    await getSessionMessages('session-1', 'xiaoxuxu')

    expect(api).toHaveBeenCalledWith({
      path: '/api/sessions/session-1/messages?profile=xiaoxuxu',
      profile: 'xiaoxuxu'
    })
  })

  it('pins session metadata and transcripts to an explicit connection scope', async () => {
    api.mockResolvedValue({ messages: [], session_id: 'session-1' })
    const scope = { connectionId: 'source-a', profile: 'backend-default' }

    await getSession('session-1', scope)
    await getSessionMessages('session-1', scope)

    expect(api).toHaveBeenNthCalledWith(1, {
      connectionId: 'source-a',
      path: '/api/sessions/session-1?profile=backend-default',
      profile: 'backend-default'
    })
    expect(api).toHaveBeenNthCalledWith(2, {
      connectionId: 'source-a',
      path: '/api/sessions/session-1/messages?profile=backend-default',
      profile: 'backend-default'
    })
  })

  it('scopes profile deletion and rejects default before Electron dispatch', async () => {
    api.mockResolvedValue({ ok: true, path: '/profiles/worker' })

    await deleteProfile('backend-worker', { connectionId: 'source-a', profile: 'backend-worker' })
    await expect(deleteProfile('worker', { connectionId: 'source-a', profile: 'default' })).rejects.toThrow(
      /default profile cannot be deleted/i
    )

    expect(api).toHaveBeenCalledOnce()
    expect(api).toHaveBeenCalledWith({
      connectionId: 'source-a',
      method: 'DELETE',
      path: '/api/profiles/backend-worker',
      priority: 'foreground',
      profile: 'backend-worker'
    })
  })

  it('hydrates the latest transcript with a small tail page (latest, compacted rows included)', async () => {
    api.mockResolvedValue({
      messages: [],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 0 },
      session_id: 'session-1'
    })

    await getLatestSessionMessages('session-1', 'xiaoxuxu')

    expect(api).toHaveBeenCalledWith({
      path: `/api/sessions/session-1/messages?profile=xiaoxuxu&limit=${LATEST_SESSION_MESSAGES_LIMIT}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`,
      profile: 'xiaoxuxu'
    })
  })

  it('records tail truncation state under the requested and resolved session ids', async () => {
    $transcriptTailBySessionId.set({})
    api.mockResolvedValue({
      messages: Array.from({ length: 120 }, (_, index) => ({ content: `m${index}`, id: index, role: 'user' })),
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 120 },
      session_id: 'resolved-1'
    })

    await getLatestSessionMessages('prefix-1')

    expect(transcriptTailState('prefix-1')).toMatchObject({ nextOffset: 120, possiblyTruncated: true })
    expect(transcriptTailState('resolved-1')).toMatchObject({ nextOffset: 120, possiblyTruncated: true })
  })

  it('requests older pages backwards from the newest message', async () => {
    api.mockResolvedValue({ messages: [], session_id: 'session-1' })

    await getOlderSessionMessages('session-1', 'xiaoxuxu', 240)

    expect(api).toHaveBeenCalledWith({
      path: `/api/sessions/session-1/messages?profile=xiaoxuxu&limit=${LATEST_SESSION_MESSAGES_LIMIT}&offset=240&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}`,
      profile: 'xiaoxuxu'
    })
  })

  it('requests older pages by before_cursor without offset when a cursor is supplied', async () => {
    api.mockResolvedValue({ messages: [], session_id: 'session-1' })

    await getOlderSessionMessages('session-1', 'xiaoxuxu', 240, LATEST_SESSION_MESSAGES_LIMIT, 'tok-240')

    expect(api).toHaveBeenCalledWith({
      path: `/api/sessions/session-1/messages?profile=xiaoxuxu&limit=${LATEST_SESSION_MESSAGES_LIMIT}&order=latest&include_compacted=true&tool_preview_chars=${TOOL_OUTPUT_PREVIEW_CHARS}&before_cursor=tok-240`,
      profile: 'xiaoxuxu'
    })
  })

  it('loads complete transcripts through bounded oldest-first pages', async () => {
    api
      .mockResolvedValueOnce({
        messages: [{ id: 1 }, { id: 2 }],
        session_id: 'session-1',
        pagination: { limit: 2, offset: 0, order: 'oldest', returned: 2 }
      })
      .mockResolvedValueOnce({
        messages: [{ id: 3 }],
        session_id: 'session-1',
        pagination: { limit: 2, offset: 2, order: 'oldest', returned: 1 }
      })

    const result = await getAllSessionMessages('session-1', 'xiaoxuxu')

    expect(result.messages).toEqual([{ id: 1 }, { id: 2 }, { id: 3 }])
    expect(api).toHaveBeenNthCalledWith(1, {
      path: '/api/sessions/session-1/messages?profile=xiaoxuxu&limit=500&offset=0&order=oldest&include_compacted=true',
      profile: 'xiaoxuxu'
    })
    expect(api).toHaveBeenNthCalledWith(2, {
      path: '/api/sessions/session-1/messages?profile=xiaoxuxu&limit=500&offset=2&order=oldest&include_compacted=true',
      profile: 'xiaoxuxu'
    })
  })

  it('stops complete transcript loads before Desktop memory becomes unbounded', async () => {
    api.mockResolvedValueOnce({
      messages: [{ id: 1, content: 'large transcript page' }],
      session_id: 'session-1',
      pagination: { limit: 1, offset: 0, order: 'oldest', returned: 1 }
    })

    await expect(getAllSessionMessages('session-1', null, { maxJsonChars: 1 })).rejects.toThrow(
      'Desktop safe-load limit'
    )
  })

  it('bounds blocking TTS synthesis timeouts by text length', () => {
    expect(audioSpeakRequestTimeoutMs('short message')).toBe(AUDIO_SPEAK_MIN_REQUEST_TIMEOUT_MS)
    expect(audioSpeakRequestTimeoutMs('x'.repeat(8_000))).toBeGreaterThan(AUDIO_SPEAK_MIN_REQUEST_TIMEOUT_MS)
    expect(audioSpeakRequestTimeoutMs('x'.repeat(8_000))).toBeLessThan(AUDIO_SPEAK_MAX_REQUEST_TIMEOUT_MS)
    expect(audioSpeakRequestTimeoutMs('x'.repeat(100_000))).toBe(AUDIO_SPEAK_MAX_REQUEST_TIMEOUT_MS)
  })

  it('routes blocking TTS synthesis through the active profile backend', async () => {
    setApiRequestProfile('rhaegal')
    api.mockResolvedValueOnce({
      data_url: 'data:audio/mpeg;base64,AA==',
      mime_type: 'audio/mpeg',
      ok: true,
      provider: 'openai'
    })

    await expect(speakText('Read this aloud')).resolves.toEqual({
      data_url: 'data:audio/mpeg;base64,AA==',
      mime_type: 'audio/mpeg',
      ok: true,
      provider: 'openai'
    })

    expect(api).toHaveBeenCalledWith({
      body: { text: 'Read this aloud' },
      method: 'POST',
      path: '/api/audio/speak',
      profile: 'rhaegal',
      timeoutMs: AUDIO_SPEAK_MIN_REQUEST_TIMEOUT_MS
    })
  })

  it('bounds blocking transcription timeouts by payload length', () => {
    expect(audioTranscribeRequestTimeoutMs('data:audio/webm;base64,AA==')).toBe(AUDIO_TRANSCRIBE_MIN_REQUEST_TIMEOUT_MS)
    expect(audioTranscribeRequestTimeoutMs('x'.repeat(3_000_000))).toBeGreaterThan(
      AUDIO_TRANSCRIBE_MIN_REQUEST_TIMEOUT_MS
    )
    expect(audioTranscribeRequestTimeoutMs('x'.repeat(3_000_000))).toBeLessThan(AUDIO_TRANSCRIBE_MAX_REQUEST_TIMEOUT_MS)
    expect(audioTranscribeRequestTimeoutMs('x'.repeat(9_000_000))).toBe(AUDIO_TRANSCRIBE_MAX_REQUEST_TIMEOUT_MS)
  })

  it('uses an extended timeout for blocking transcription', async () => {
    api.mockResolvedValueOnce({
      ok: true,
      provider: 'openai',
      text: 'transcribed text'
    })

    await expect(transcribeAudio('data:audio/webm;base64,AA==', 'audio/webm')).resolves.toEqual({
      ok: true,
      provider: 'openai',
      text: 'transcribed text'
    })

    expect(api).toHaveBeenCalledWith({
      body: { data_url: 'data:audio/webm;base64,AA==', mime_type: 'audio/webm' },
      method: 'POST',
      path: '/api/audio/transcribe',
      timeoutMs: AUDIO_TRANSCRIBE_MIN_REQUEST_TIMEOUT_MS
    })
  })

  it('routes STT lease acquire/release to the stt-lease endpoint with a warm-up budget', async () => {
    api.mockResolvedValueOnce({ ok: true })
    api.mockResolvedValueOnce({ ok: true })

    await setSttLease('desktop:voice-input:abc', true, { connectionId: null, profile: null })
    await setSttLease('desktop:voice-input:abc', false, { connectionId: null, profile: null })

    expect(api).toHaveBeenNthCalledWith(1, {
      body: { active: true, lease: 'desktop:voice-input:abc' },
      method: 'POST',
      path: '/api/audio/stt-lease',
      timeoutMs: AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS
    })
    expect(api).toHaveBeenNthCalledWith(2, {
      body: { active: false, lease: 'desktop:voice-input:abc' },
      method: 'POST',
      path: '/api/audio/stt-lease',
      timeoutMs: AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS
    })
  })

  it('sends an STT lease to its resolved owner verbatim — never the ambient selection', async () => {
    // #128668 review: the owner is resolved once per voice operation. A later
    // gateway/profile switch must not re-route it, and its untagged halves
    // must stay untagged instead of re-reading the ambient scope.
    setApiRequestConnection('gateway-b')
    setApiRequestProfile('worker_beta')
    api.mockResolvedValue({ ok: true })

    await setSttLease('desktop:voice-input:abc', true, { connectionId: 'gateway-a', profile: 'worker_alpha' })
    await setSttLease('desktop:voice-input:abc', false, { connectionId: null, profile: null })

    expect(api).toHaveBeenNthCalledWith(1, {
      body: { active: true, lease: 'desktop:voice-input:abc' },
      connectionId: 'gateway-a',
      method: 'POST',
      path: '/api/audio/stt-lease',
      priority: 'foreground',
      profile: 'worker_alpha',
      timeoutMs: AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS
    })
    expect(api).toHaveBeenNthCalledWith(2, {
      body: { active: false, lease: 'desktop:voice-input:abc' },
      method: 'POST',
      path: '/api/audio/stt-lease',
      timeoutMs: AUDIO_STT_LEASE_REQUEST_TIMEOUT_MS
    })
  })

  it('transcribes on the recording owner when one is given', async () => {
    setApiRequestConnection('gateway-b')
    setApiRequestProfile('worker_beta')
    api.mockResolvedValue({ ok: true, transcript: 'hi' })

    await transcribeAudio('data:audio/webm;base64,AAAA', 'audio/webm', { connectionId: 'gateway-a', profile: null })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'gateway-a', path: '/api/audio/transcribe' })
    )
    expect(api.mock.calls.at(-1)?.[0]).not.toHaveProperty('profile')
  })

  it('defaults model options to configured providers only', async () => {
    await getGlobalModelOptions()

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/model/options?explicit_only=1'
      })
    )
  })

  it('can opt into unconfigured providers for onboarding flows', async () => {
    await getGlobalModelOptions({ includeUnconfigured: true, refresh: true, explicitOnly: false })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/model/options?refresh=1&include_unconfigured=1'
      })
    )
  })

  it('scopes custom endpoint reads to the requested settings profile', async () => {
    await getCustomEndpoints('content-studio')

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/providers/custom-endpoints',
        profile: 'content-studio',
        priority: 'foreground'
      })
    )
  })
})

describe('pluginSocket', () => {
  let getConnection: ReturnType<typeof vi.fn>

  beforeEach(() => {
    getConnection = vi.fn().mockResolvedValue(null)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api: vi.fn(), getConnection }
    })
  })

  afterEach(() => {
    vi.restoreAllMocks()
    Reflect.deleteProperty(window, 'hermesDesktop')
    setApiRequestProfile(null)
  })

  it('scopes the connection to the active profile, like pluginRest', async () => {
    setApiRequestProfile('work')

    const dispose = pluginSocket('kanban', '/events', () => {})

    await vi.waitFor(() => expect(getConnection).toHaveBeenCalled())
    expect(getConnection).toHaveBeenCalledWith('work')

    dispose()
  })

  it('passes null when no profile is scoped (single-profile / primary)', async () => {
    const dispose = pluginSocket('kanban', '/events', () => {})

    await vi.waitFor(() => expect(getConnection).toHaveBeenCalled())
    expect(getConnection).toHaveBeenCalledWith(null)

    dispose()
  })
})
