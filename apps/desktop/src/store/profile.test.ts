import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { ProfileInfo } from '@/types/hermes'

// Keep profile.ts's side-effecting imports inert: the gateway socket layer and
// the REST query client must not run for real in a unit test.
const ensureGatewayForProfile = vi.fn(async (_profile: string) => undefined)
const ensureGatewayForAgent = vi.fn(async (_connectionId: string, _profile: string) => undefined)
const openGatewayForProfile = vi.fn(async (_profile: string) => undefined)
const openGatewayForAgent = vi.fn(async (_connectionId: null | string, _profile: string) => undefined)
const activeGatewayConnectionId = vi.fn((): null | string => null)
const $gateway = atom<unknown>({ id: 'live-socket', connectionState: 'open' })
const resetStarmapGraph = vi.fn()

vi.mock('@/store/gateway', () => ({
  $gateway,
  activeGateway: () => null,
  activeGatewayConnectionId,
  // Activation now verifies the socket's route before publishing the profile.
  activeGatewayProfileKey: () => ensureGatewayForProfile.mock.lastCall?.[0] ?? $activeGatewayProfile.get(),
  ensureGatewayForAgent,
  ensureGatewayForProfile,
  isActivePrimary: () => true,
  openGatewayForAgent,
  openGatewayForProfile
}))
vi.mock('@/hermes', () => ({
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  setApiRequestProfile: vi.fn()
}))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph }))

const {
  $activeGatewayProfile,
  $profiles,
  $profilesByConnection,
  $unfinishedDeletesByConnection,
  $unfinishedProfileDeletes,
  ensureGatewayProfile,
  invalidateProfileListFetches,
  newSessionInProfile,
  prewarmProfileBackend,
  prewarmProfilePick,
  profileLabel,
  refreshProfiles,
  selectProfile
} = await import('./profile')

const { $projectScope, ALL_PROJECTS } = await import('./project-scope')
const { $projectTree, resolveNewSessionCwd } = await import('./projects')

const { $connectionsRegistry } = await import('@/store/connection-registry-state')

const { $connection } = await import('./session')
const { invalidateProfileScopedQueries } = await import('@/lib/query-client')
const { getProfiles } = await import('@/hermes')

const profile = (name: string, isDefault = false): ProfileInfo => ({
  has_env: false,
  is_default: isDefault,
  model: null,
  name,
  path: `/tmp/hermes/${name}`,
  provider: null,
  skill_count: 0
})

const remoteConn = (over: Partial<HermesConnection> = {}): HermesConnection =>
  ({ baseUrl: 'https://hermes-roy.tail.ts.net', mode: 'remote', profile: 'vps-remote', ...over }) as HermesConnection

const localConn = (over: Partial<HermesConnection> = {}): HermesConnection =>
  ({ baseUrl: '', mode: 'local', profile: 'default', ...over }) as HermesConnection

const getConnection = vi.fn<(profile?: string | null) => Promise<HermesConnection>>()

beforeEach(() => {
  getConnection.mockReset()
  ensureGatewayForProfile.mockClear()
  openGatewayForProfile.mockClear()
  $gateway.set({ id: 'live-socket', connectionState: 'open' })
  $activeGatewayProfile.set('default')
  $connection.set(localConn())
  $profiles.set([])
  vi.stubGlobal('window', { hermesDesktop: { getConnection } })
  vi.mocked(invalidateProfileScopedQueries).mockClear()
  resetStarmapGraph.mockClear()
})

afterEach(() => {
  vi.unstubAllGlobals()
  $connection.set(null)
})

it('names an untouched default after its machine, or Hermes on a generic one', () => {
  expect(profileLabel({ name: 'default' }, 'Spark')).toBe('Spark')
  expect(profileLabel({ name: 'default' }, 'This device')).toBe('Hermes')
  expect(profileLabel({ name: 'default' }, '10.0.0.5:9119')).toBe('Hermes')
  // An explicit display name still wins over the machine name.
  expect(profileLabel({ display_name: 'Home', name: 'default' }, 'Spark')).toBe('Home')
})

describe('ensureGatewayProfile → $connection sync (#46651)', () => {
  it('refreshes $connection to the remote descriptor when activating a remote pool profile', async () => {
    // Regression: the primary window backend is local, so $connection.mode is
    // "local". Activating the remote profile must flip it to "remote" — without
    // this, image attach uses path-based image.attach against the remote
    // gateway ("image not found: C:\\…") instead of image.attach_bytes.
    getConnection.mockResolvedValue(remoteConn())

    await ensureGatewayProfile('vps-remote')

    expect(ensureGatewayForProfile).toHaveBeenCalledWith('vps-remote')
    expect(getConnection).toHaveBeenCalledWith('vps-remote')
    expect($connection.get()?.mode).toBe('remote')
    expect($connection.get()?.profile).toBe('vps-remote')
  })

  it('resyncs $connection back to local when returning to the default profile', async () => {
    $activeGatewayProfile.set('vps-remote')
    $connection.set(remoteConn())
    getConnection.mockResolvedValue(localConn())

    await ensureGatewayProfile('default')

    expect(getConnection).toHaveBeenCalledWith('default')
    expect($connection.get()?.mode).toBe('local')
  })

  it('leaves the prior connection intact when the descriptor fetch fails', async () => {
    getConnection.mockRejectedValue(new Error('backend unreachable'))

    await ensureGatewayProfile('vps-remote')

    // Best-effort: boot/reconnect resyncs later; we must not null it out here.
    expect($connection.get()?.mode).toBe('local')
  })

  it('does not churn $connection when the target is already the active profile', async () => {
    $activeGatewayProfile.set('vps-remote')
    $connection.set(remoteConn())

    await ensureGatewayProfile('vps-remote')

    expect(getConnection).not.toHaveBeenCalled()
    expect(ensureGatewayForProfile).not.toHaveBeenCalled()
    expect($connection.get()?.mode).toBe('remote')
  })

  it('reconnects when the target profile is active but its gateway socket is closed', async () => {
    $activeGatewayProfile.set('vps-remote')
    $connection.set(remoteConn())
    $gateway.set({ connectionState: 'closed' })
    getConnection.mockResolvedValue(remoteConn())

    await ensureGatewayProfile('vps-remote')

    expect(ensureGatewayForProfile).toHaveBeenCalledWith('vps-remote')
  })
})

describe('profile-scoped cache invalidation', () => {
  it('drops the memory graph cache when the active gateway profile changes', () => {
    $activeGatewayProfile.set('coder')

    expect(invalidateProfileScopedQueries).toHaveBeenCalled()
    expect(resetStarmapGraph).toHaveBeenCalledTimes(1)
  })
})

describe('prewarmProfileBackend (hover-intent pool spawn)', () => {
  it('opens the gateway (spawn + connect, no activation) for a non-active profile', () => {
    prewarmProfileBackend('warm-basic')

    expect(openGatewayForProfile).toHaveBeenCalledWith('warm-basic')
    // Pre-warm must never activate — that's the click's job.
    expect(ensureGatewayForProfile).not.toHaveBeenCalled()
  })

  it('skips the profile the gateway is already on', () => {
    $activeGatewayProfile.set('warm-active')

    prewarmProfileBackend('warm-active')

    expect(openGatewayForProfile).not.toHaveBeenCalled()
  })

  // #89756: SSH sources are connect-on-demand — a hover-warm on an SSH row
  // dialed the tunnel and spawned an isolated remote backend per bot.
  it('never dials an SSH registry source; a same-box Remote gateway still warms', () => {
    openGatewayForAgent.mockClear()
    $connectionsRegistry.set({
      version: 2,
      primary: 'shell',
      secureTokenStorage: true,
      connections: [
        { id: 'shell', kind: 'ssh', label: 'Shell', host: 'box', tokenSet: false, tokenPreview: '' },
        { id: 'gateway', kind: 'remote', label: 'Gateway', url: 'http://box:8642', tokenSet: true, tokenPreview: '…' }
      ]
    })

    prewarmProfileBackend('dax', 'shell')
    prewarmProfileBackend('dax', 'gateway')

    expect(openGatewayForAgent.mock.calls).toEqual([['gateway', 'dax']])
    expect(openGatewayForProfile).not.toHaveBeenCalled()
  })

  it('throttles repeat pre-warms for the same profile within the interval', () => {
    prewarmProfileBackend('warm-throttle-a')
    prewarmProfileBackend('warm-throttle-a')
    prewarmProfileBackend('warm-throttle-b')

    const calls = openGatewayForProfile.mock.calls.map(([name]) => name)
    expect(calls.filter(name => name === 'warm-throttle-a')).toHaveLength(1)
    expect(calls.filter(name => name === 'warm-throttle-b')).toHaveLength(1)
  })

  it('swallows spawn failures — error UX belongs to the real switch', () => {
    openGatewayForProfile.mockRejectedValueOnce(new Error('spawn failed'))

    expect(() => prewarmProfileBackend('warm-failing')).not.toThrow()
  })

  // A hover-warm on a current-source pick must dial the pair the click will:
  // the bare name resolved on the legacy door, so hovering a remote source's
  // `default` spawned This device's default instead (#100098 review).
  it('warms the same (connection, profile) a current-source pick activates', async () => {
    activeGatewayConnectionId.mockReturnValue('gateway')
    $activeGatewayProfile.set('research')
    openGatewayForAgent.mockClear()
    ensureGatewayForAgent.mockClear()

    try {
      prewarmProfilePick('default')
      selectProfile('default')
      await vi.waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalled())

      expect(openGatewayForProfile).not.toHaveBeenCalled()
      expect(openGatewayForAgent.mock.calls.map(([connection, name]) => [connection, name])).toEqual(
        ensureGatewayForAgent.mock.calls.map(([connection, name]) => [connection, name])
      )
    } finally {
      activeGatewayConnectionId.mockReturnValue(null)
    }
  })
})

describe('refreshProfiles shared rail list (#49289)', () => {
  beforeEach(() => {
    vi.mocked(getProfiles).mockReset()
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.clearAllTimers()
    vi.useRealTimers()
  })

  it('removes a deleted profile from the shared $profiles cache after Manage Profiles refreshes', async () => {
    $profiles.set([profile('default', true), profile('test1')])
    vi.mocked(getProfiles).mockResolvedValueOnce({ profiles: [profile('default', true)] })

    await refreshProfiles()

    expect($profiles.get().map(profile => profile.name)).toEqual(['default'])
  })

  it('reads the profile list over the connection it is filed under, not the ambient route', async () => {
    // The window is on a registry connection that is not the primary: an
    // unscoped read still rides the primary's route, and the primary's profile
    // names would be stored as this connection's list (sidebar rows, and a
    // dial per name).
    $connection.set(remoteConn({ connectionId: 'conn-local-ai' }))
    vi.mocked(getProfiles).mockResolvedValueOnce({ profiles: [profile('default', true)] })

    await refreshProfiles()

    expect(vi.mocked(getProfiles)).toHaveBeenCalledWith({ connectionId: 'conn-local-ai' })
    expect($profilesByConnection.get().get('conn-local-ai')?.map(row => row.name)).toEqual(['default'])
  })

  it('keeps the ambient read for a legacy connection with no registry id', async () => {
    $connection.set(remoteConn())
    vi.mocked(getProfiles).mockResolvedValueOnce({ profiles: [profile('default', true)] })

    await refreshProfiles()

    expect(vi.mocked(getProfiles)).toHaveBeenCalledWith(undefined)
  })

  it('publishes the unfinished profile deletes the backend lists beside its profiles', async () => {
    const { $unfinishedProfileDeletes, refreshProfiles } = await import('./profile')
    const gone = { message: 'Deletion of profile gone did not finish', name: 'gone', path: '/p/gone' }
    vi.mocked(getProfiles).mockResolvedValueOnce({ profiles: [profile('default', true)], unfinished_deletes: [gone] })

    await refreshProfiles()
    expect($unfinishedProfileDeletes.get()).toEqual([gone])

    vi.mocked(getProfiles).mockResolvedValueOnce({ profiles: [profile('default', true)] })
    await refreshProfiles()
    expect($unfinishedProfileDeletes.get()).toEqual([])
  })

  it('recovers from transient failures and writes the returned profile list (#70679)', async () => {
    // Global remote mode: the refresh fires while the remote HTTP proxy is still
    // routing, so the first attempts fail and a later one succeeds. The retry
    // backoff is 500ms then 1000ms (refreshProfiles retries twice on failure).
    $profiles.set([])
    vi.mocked(getProfiles)
      .mockRejectedValueOnce(new Error('backend unavailable'))
      .mockRejectedValueOnce(new Error('backend unavailable'))
      .mockResolvedValueOnce({ profiles: [profile('default', true), profile('healthops')] })

    const refresh = refreshProfiles()
    await vi.advanceTimersByTimeAsync(500)
    await vi.advanceTimersByTimeAsync(1000)
    await expect(refresh).resolves.toHaveLength(2)

    expect(vi.mocked(getProfiles)).toHaveBeenCalledTimes(3)
    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'healthops'])
  })

  it('shares one retry chain across concurrent callers (single-flight)', async () => {
    // Gateway open fires both useBackgroundSync and the activeGatewayProfile
    // effect at once; both callers must ride the same chain, not double it.
    $profiles.set([])
    vi.mocked(getProfiles)
      .mockRejectedValueOnce(new Error('backend unavailable'))
      .mockResolvedValueOnce({ profiles: [profile('default', true), profile('healthops')] })

    const first = refreshProfiles()
    const second = refreshProfiles()
    await vi.advanceTimersByTimeAsync(500)
    await expect(first).resolves.toHaveLength(2)
    await expect(second).resolves.toHaveLength(2)

    expect(vi.mocked(getProfiles)).toHaveBeenCalledTimes(2)
    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'healthops'])
  })

  it('leaves the shared $profiles cache intact when every retry fails', async () => {
    $profiles.set([profile('default', true), profile('test1')])
    vi.mocked(getProfiles).mockRejectedValue(new Error('backend unavailable'))

    const refresh = refreshProfiles()
    const rejection = expect(refresh).rejects.toThrow('backend unavailable')
    await vi.advanceTimersByTimeAsync(500)
    await vi.advanceTimersByTimeAsync(1000)
    await rejection

    expect(vi.mocked(getProfiles)).toHaveBeenCalledTimes(3)
    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'test1'])
  })

  // A no-change poll used to re-set every list on each answer: the rail, the
  // splash, the chat header and the composer all re-rendered in one 82–140ms
  // freeze at idle. Identical rows must keep every atom's identity.
  it('keeps every list atom identity when a poll answers identical rows', async () => {
    const gone = { message: 'Deletion of profile gone did not finish', name: 'gone', path: '/p/gone' }
    const rows = [profile('default', true), profile('healthops')]

    vi.mocked(getProfiles).mockResolvedValue({ profiles: rows, unfinished_deletes: [gone] })
    await refreshProfiles()

    const profiles = $profiles.get()
    const deletes = $unfinishedProfileDeletes.get()
    const byConnection = $profilesByConnection.get()
    const deletesByConnection = $unfinishedDeletesByConnection.get()

    const notifications = {
      deletes: vi.fn(),
      deletesByConnection: vi.fn(),
      profiles: vi.fn(),
      profilesByConnection: vi.fn()
    }
    const stops = [
      $profiles.listen(notifications.profiles),
      $unfinishedProfileDeletes.listen(notifications.deletes),
      $profilesByConnection.listen(notifications.profilesByConnection),
      $unfinishedDeletesByConnection.listen(notifications.deletesByConnection)
    ]

    try {
      // The server re-serializes the same rows: fresh objects, same fields.
      vi.mocked(getProfiles).mockResolvedValue({
        profiles: rows.map(row => ({ ...row })),
        unfinished_deletes: [{ ...gone }]
      })
      await refreshProfiles()
    } finally {
      for (const stop of stops) {
        stop()
      }
    }

    expect(notifications.profiles).not.toHaveBeenCalled()
    expect(notifications.deletes).not.toHaveBeenCalled()
    expect(notifications.profilesByConnection).not.toHaveBeenCalled()
    expect(notifications.deletesByConnection).not.toHaveBeenCalled()
    expect($profiles.get()).toBe(profiles)
    expect($unfinishedProfileDeletes.get()).toBe(deletes)
    expect($profilesByConnection.get()).toBe(byConnection)
    expect($unfinishedDeletesByConnection.get()).toBe(deletesByConnection)
  })

  it('still publishes a changed profile and delete list in the same poll', async () => {
    await refreshProfiles()

    const notified = vi.fn()
    const stopped = vi.fn()
    const stopProfiles = $profiles.listen(notified)
    const stopDeletes = $unfinishedProfileDeletes.listen(stopped)

    vi.mocked(getProfiles).mockResolvedValueOnce({
      profiles: [profile('default', true), profile('newcomer')],
      unfinished_deletes: [{ message: 'interrupted', name: 'old', path: '/p/old' }]
    })
    await refreshProfiles()
    stopProfiles()
    stopDeletes()

    expect(notified).toHaveBeenCalledTimes(1)
    expect(stopped).toHaveBeenCalledTimes(1)
    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'newcomer'])
    expect($unfinishedProfileDeletes.get().map(entry => entry.name)).toEqual(['old'])
  })
})

describe('stale profile-list fetches across a backend switch (#85731)', () => {
  it('a late response from the previous backend cannot clobber the new backend list', async () => {
    // The disappearing-rail mechanism: /api/profiles is in flight against
    // backend A when the user applies a different remote/Cloud connection.
    // The soft re-home fetches backend B's list, then A's late (often empty /
    // default-only) response lands LAST and collapses the rail.
    let resolveOld: (value: { profiles: ProfileInfo[] }) => void = () => undefined
    vi.mocked(getProfiles).mockImplementationOnce(() => new Promise(resolve => (resolveOld = resolve)))

    const oldFetch = refreshProfiles() // in flight against backend A

    // Connection apply → soft re-home strands in-flight fetches...
    invalidateProfileListFetches()

    // ...and the new backend's list arrives.
    vi.mocked(getProfiles).mockResolvedValueOnce({
      profiles: [profile('default', true), profile('eric'), profile('coder')]
    })
    await refreshProfiles()
    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'eric', 'coder'])

    // Backend A's stale response finally lands: it must NOT overwrite $profiles.
    resolveOld({ profiles: [profile('default', true)] })
    await oldFetch

    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'eric', 'coder'])
  })

  it('strands in-flight fetches when the active gateway profile swaps backends', async () => {
    // Sibling site of the same class: a live profile swap moves /api/profiles
    // routing to another backend mid-fetch. The $activeGatewayProfile
    // subscriber must bump the epoch exactly like the connection-apply wipe.
    let resolveOld: (value: { profiles: ProfileInfo[] }) => void = () => undefined
    vi.mocked(getProfiles).mockImplementationOnce(() => new Promise(resolve => (resolveOld = resolve)))

    const oldFetch = refreshProfiles() // in flight against the old profile's backend

    $activeGatewayProfile.set('coder') // swap → subscriber invalidates

    vi.mocked(getProfiles).mockResolvedValueOnce({
      profiles: [profile('default', true), profile('coder')]
    })
    await refreshProfiles()

    resolveOld({ profiles: [] })
    await oldFetch

    expect($profiles.get().map(profile => profile.name)).toEqual(['default', 'coder'])
  })

  it('reuses a fresh cached profile list when maxAgeMs is set, and bypasses it on direct refresh, expiry, or invalidation', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(10_000)
    vi.mocked(getProfiles).mockClear()
    vi.mocked(getProfiles).mockResolvedValue({ profiles: [profile('default', true)] })
    invalidateProfileListFetches()

    try {
      await refreshProfiles({ maxAgeMs: 60_000 })
      expect(getProfiles).toHaveBeenCalledTimes(1)

      // Within maxAgeMs: returns cached list with zero extra GET /api/profiles calls.
      vi.advanceTimersByTime(30_000)
      await refreshProfiles({ maxAgeMs: 60_000 })
      expect(getProfiles).toHaveBeenCalledTimes(1)

      // Explicit authoritative refresh (no maxAgeMs) always fetches fresh data.
      await refreshProfiles()
      expect(getProfiles).toHaveBeenCalledTimes(2)

      // After maxAgeMs elapses: fetches again.
      vi.advanceTimersByTime(60_000)
      await refreshProfiles({ maxAgeMs: 60_000 })
      expect(getProfiles).toHaveBeenCalledTimes(3)

      // Invalidation (e.g. connection swap) clears freshness immediately.
      invalidateProfileListFetches()
      await refreshProfiles({ maxAgeMs: 60_000 })
      expect(getProfiles).toHaveBeenCalledTimes(4)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe("profile switch leaves the previous profile's project (#54990)", () => {
  const enterDefaultProfileProject = () => {
    $projectTree.set([{ id: 'p_app1', label: 'app1', path: '/work/app1', repos: [] } as never])
    $projectScope.set('p_app1')
  }

  afterEach(() => {
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
  })

  it.each([
    ['selectProfile', selectProfile],
    ['newSessionInProfile', newSessionInProfile]
  ])('%s to another profile does not root the fresh draft in the old project', (_name, open) => {
    enterDefaultProfileProject()
    expect(resolveNewSessionCwd()).toBe('')

    // The gateway swap is async: the old profile's project tree is still loaded
    // when the fresh draft resolves its cwd.
    open('sinan')

    expect($projectScope.get()).toBe(ALL_PROJECTS)
    expect(resolveNewSessionCwd()).not.toBe('/work/app1')
  })

  it('keeps the entered project scope, but a new chat still starts in Home', () => {
    enterDefaultProfileProject()

    newSessionInProfile('default')

    expect($projectScope.get()).toBe('p_app1')
    expect(resolveNewSessionCwd()).toBe('')
  })
})
