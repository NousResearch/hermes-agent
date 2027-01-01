import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { hermesApiFresh } from '@/api/client'
import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import { hermesApi } from '@/hermes'
import { $gateway, activeGateway, activeGatewayConnectionId, isActivePrimary } from '@/store/gateway'
import { $sidebarShowAllSessions } from '@/store/layout'
import { $activeGatewayProfile, $profiles, setShowAllProfiles } from '@/store/profile'
import { $projectScope } from '@/store/project-scope'
import { $currentCwd, $selectedStoredSessionId, $sessions } from '@/store/session'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { deferred } from '@/test/deferred'

import {
  $activeProjectId,
  $projectsRpcAvailable,
  $projectTree,
  $projectTreeLoading,
  $startWorkSessionRequest,
  fetchProjectSessions,
  followActiveSessionCwd,
  openFolderAsProject,
  refreshProjectTree
} from './projects'

vi.mock(import('@/api/client'), async importOriginal => ({
  ...(await importOriginal()),
  hermesApiFresh: vi.fn()
}))
vi.mock('@/store/gateway', () => ({
  $gateway: atom(null),
  activeGateway: vi.fn(),
  activeGatewayConnectionId: vi.fn(),
  isActivePrimary: vi.fn(),
  ensureActiveGatewayOpen: vi.fn()
}))
vi.mock('@/i18n', () => ({ translateNow: (key: string) => key }))
vi.mock('@/hermes', () => ({
  getHermesConfig: vi.fn(),
  getProfiles: vi.fn(),
  hermesApi: vi.fn(),
  setApiRequestProfile: vi.fn(),
  STARTUP_REQUEST_TIMEOUT_MS: 1000
}))

function treeProject(): SidebarProjectTree {
  // Neither row is in the recents store; opening it must use tree provenance.
  const row = { id: 'tree-only', profile: 'default', title: 'Outside recents' }

  return {
    id: 'project',
    label: 'Project',
    path: '/project',
    sessionCount: 1,
    previewSessions: [row as never],
    repos: [
      {
        id: 'repo',
        label: 'Repo',
        path: '/project',
        sessionCount: 1,
        groups: [{ id: 'lane', label: 'main', path: '/project', sessions: [row as never] }]
      }
    ]
  }
}

// Default topology: Home is the window primary, so `local` is a secondary.
function selectConnection(connectionId: string | null, primary = connectionId !== 'local') {
  vi.mocked(activeGatewayConnectionId).mockReturnValue(connectionId)
  vi.mocked(isActivePrimary).mockReturnValue(primary)
}

function rows(project: SidebarProjectTree) {
  return [
    ...(project.previewSessions ?? []),
    ...project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions))
  ]
}

function connect(request = vi.fn()) {
  const gateway = { connectionState: 'open', request }
  vi.mocked(activeGateway).mockReturnValue(gateway as never)
  $gateway.set(gateway as never)

  return request
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(hermesApiFresh).mockImplementation(request => hermesApi(request))
  $activeProjectId.set(null)
  $selectedStoredSessionId.set(null)
  $currentCwd.set('')
  $sidebarShowAllSessions.set(false)
  $activeGatewayProfile.set('default')
  // A real all-profiles window: the hidden single-profile preference never
  // counts as the effective scope (see projects.test.ts).
  $profiles.set([{ is_default: true, name: 'default' } as never, { is_default: false, name: 'coder' } as never])
  setShowAllProfiles(false)
  $sessions.set([])
  $projectTree.set([])
  selectConnection('home')
})

describe('project overview refreshes', () => {
  const tree = (label: string) => ({
    active_id: null,
    projects: [{ ...treeProject(), label }],
    scoped_session_ids: []
  })

  function pendingTree() {
    const started = deferred()
    const reply = deferred<ReturnType<typeof tree>>()

    return {
      ...reply,
      started: started.promise,
      read: () => {
        started.resolve()

        return reply.promise
      }
    }
  }

  it('joins callers before dispatch without an extra read', async () => {
    const request = connect(vi.fn().mockResolvedValue(tree('fresh')))

    await Promise.all([refreshProjectTree(), refreshProjectTree(), refreshProjectTree()])
    expect(request).toHaveBeenCalledTimes(1)
    expect($projectTree.get()[0].label).toBe('fresh')
  })

  it.each(['profile', 'all profiles'])('coalesces changes during a %s read and drops stale rows', async view => {
    const slow = pendingTree()
    const next = pendingTree()
    const request = connect().mockImplementationOnce(slow.read).mockImplementation(next.read)

    vi.mocked(hermesApi).mockImplementation(request as never)
    setShowAllProfiles(view === 'all profiles')
    const first = refreshProjectTree()
    await slow.started
    const burst = Array.from({ length: 20 }, () => refreshProjectTree())
    slow.resolve(tree('superseded'))
    await next.started
    expect($projectTree.get()).toEqual([])
    expect($projectTreeLoading.get()).toBe(true)
    next.resolve(tree('fresh'))
    await Promise.all([first, ...burst])
    expect(request).toHaveBeenCalledTimes(2)
    expect($projectTree.get()[0].label).toBe('fresh')
    expect($projectTreeLoading.get()).toBe(false)
  })

  it('accepts the All profiles REST result after a profile socket swap on the same connection', async () => {
    const slow = pendingTree()
    const firstSocket = connect()
    const api = vi.mocked(hermesApi).mockImplementationOnce(slow.read as never)

    setShowAllProfiles(true)
    const first = refreshProjectTree()
    await slow.started
    $activeGatewayProfile.set('coder')
    const secondSocket = connect()
    slow.resolve(tree('whole connection'))
    await first

    expect(api).toHaveBeenCalledTimes(1)
    expect(firstSocket).not.toHaveBeenCalled()
    expect(secondSocket).not.toHaveBeenCalled()
    expect($projectTree.get()[0]?.label).toBe('whole connection')
    expect($projectsRpcAvailable.get()).toBe(true)
    expect($projectTreeLoading.get()).toBe(false)
  })

  it.each([true, false])('stamps a local All profiles result for the current socket (primary %s)', async primary => {
    selectConnection('local', !primary)
    connect()
    setShowAllProfiles(true)
    const slow = pendingTree()
    const api = vi.mocked(hermesApi).mockImplementationOnce(slow.read as never)
    const first = refreshProjectTree()
    await slow.started
    $activeGatewayProfile.set(primary ? 'default' : 'coder')
    selectConnection('local', primary)
    connect()
    slow.resolve(tree('whole connection'))
    await first
    expect(api).toHaveBeenCalledTimes(1)
    expect($projectTree.get()[0]?.label).toBe('whole connection')
    for (const row of rows($projectTree.get()[0])) {
      expect(row.connection_id).toBe(primary ? undefined : 'local')
    }
  })

  it.each(['paged', 'legacy', 'all profiles'])('refreshes a changed preview only when needed for %s', async view => {
    const slow = pendingTree()
    const request = connect().mockImplementationOnce(slow.read).mockResolvedValue(tree('expanded'))
    Object.assign(activeGateway()!, { projectSessionsPaging: view === 'paged' })
    setShowAllProfiles(view === 'all profiles')
    vi.mocked(hermesApi).mockImplementation(request as never)
    const first = refreshProjectTree()
    await slow.started
    $sidebarShowAllSessions.set(true)
    slow.resolve(tree('original'))
    await first
    expect(request).toHaveBeenCalledTimes(view === 'paged' ? 1 : 2)
    expect($projectTree.get()[0]?.label).toBe(view === 'paged' ? 'original' : 'expanded')
  })

  it('Open Folder joins the replacement preview without creating a duplicate or invalidating the read', async () => {
    const slow = pendingTree()
    const next = pendingTree()
    const request = connect()
      .mockImplementationOnce(slow.read)
      .mockImplementationOnce(next.read)
      .mockResolvedValue(tree('extra'))
    const opening = openFolderAsProject('/project')
    await slow.started
    $sidebarShowAllSessions.set(true)
    const refresh = refreshProjectTree()
    slow.resolve(tree('old'))
    await next.started
    next.resolve(tree('current'))
    await Promise.all([opening, refresh])
    expect(request.mock.calls.filter(([method]) => method === 'projects.tree')).toHaveLength(2)
    expect(request.mock.calls.some(([method]) => method === 'projects.create')).toBe(false)
    expect($projectTree.get()[0]?.label).toBe('current')
    expect($projectScope.get()).toBe('project')
  })

  it('Open Folder waits for a replacement socket on the same agent without scheduling another read', async () => {
    $projectScope.set('before')
    const slow = pendingTree()
    const next = pendingTree()
    connect().mockImplementationOnce(slow.read)
    const opening = openFolderAsProject('/project')
    await slow.started
    const request = connect().mockImplementationOnce(next.read)
    const refresh = refreshProjectTree()
    await next.started
    slow.resolve(tree('old socket'))
    await new Promise<void>(resolve => setTimeout(resolve, 0))
    next.resolve(tree('new socket'))
    await Promise.all([opening, refresh])
    expect(request).toHaveBeenCalledTimes(1)
    expect($projectScope.get()).toBe('project')
    expect($projectTree.get()[0]?.label).toBe('new socket')
  })

  it.each(['not started', 'finished'])('reads on a replacement socket when its refresh has %s', async state => {
    $projectScope.set('before')
    const slow = pendingTree()
    connect().mockImplementationOnce(slow.read)
    const opening = openFolderAsProject('/project')
    await slow.started
    const request = connect().mockResolvedValue(tree('fresh'))
    if (state === 'finished') {
      await refreshProjectTree()
    }
    slow.resolve(tree('old'))
    await opening
    expect(request).toHaveBeenCalledWith('projects.tree', expect.anything())
    expect($projectScope.get()).toBe('project')
  })

  it('a busy last pass cannot undo a local removal when the following read fails', async () => {
    const batch = [pendingTree(), pendingTree(), pendingTree(), pendingTree()]
    const request = connect()
    for (const step of batch) {
      request.mockImplementationOnce(step.read)
    }
    $projectTree.set(tree('before').projects)
    $activeProjectId.set('project')
    const first = refreshProjectTree()
    for (const [i, step] of batch.slice(0, 3).entries()) {
      await step.started
      if (i === 2) {
        $projectTree.set([])
        $activeProjectId.set(null)
      }
      void refreshProjectTree()
      step.resolve(tree('outdated'))
    }
    await first
    await batch[3].started
    batch[3].reject(new Error('busy'))
    await vi.waitFor(() => expect($projectTreeLoading.get()).toBe(false))
    expect($projectTree.get()).toEqual([])
    expect($activeProjectId.get()).toBeNull()
  })

  it.each(['folder', 'move', 'changed selection'])(
    'checks membership after the busy last pass for %s',
    async action => {
      const batch = [pendingTree(), pendingTree(), pendingTree(), pendingTree()]
      const queue = [...batch]
      const request = connect().mockImplementation((method: string) => {
        if (method === 'projects.tree') {
          return queue.shift()!.read()
        }

        return { projects: [], active_id: null }
      })
      $projectScope.set('before')
      $currentCwd.set('/project')
      $selectedStoredSessionId.set('current')
      const opening = action === 'folder' ? openFolderAsProject('/project') : followActiveSessionCwd('/project')
      for (const step of batch.slice(0, 3)) {
        await step.started
        void refreshProjectTree()
        step.resolve({ ...tree('outdated'), projects: [] })
      }
      await batch[3].started
      if (action === 'changed selection') {
        $selectedStoredSessionId.set('different')
      }
      batch[3].resolve(tree('fresh'))
      await opening
      expect(request.mock.calls.some(([method]) => method === 'projects.create')).toBe(false)
      expect($projectScope.get()).toBe(action === 'changed selection' ? 'before' : 'project')
    }
  )

  it('Open Folder never infers an empty project list from a failed read', async () => {
    const request = connect().mockRejectedValue(new Error('unavailable'))
    await openFolderAsProject('/project')
    expect(request).toHaveBeenCalledTimes(1)
  })

  it('continuous changes publish rows and release callers before the next background read', async () => {
    const batch = [pendingTree(), pendingTree(), pendingTree(), pendingTree()]
    const request = connect()
    for (const step of batch) {
      request.mockImplementationOnce(step.read)
    }
    const settled = vi.fn()
    const first = refreshProjectTree().then(settled)
    const waiting = []
    for (const [i, step] of batch.slice(0, 3).entries()) {
      await step.started
      waiting.push(refreshProjectTree())
      step.resolve(tree('pass ' + i))
    }
    await batch[3].started
    await new Promise<void>(resolve => setTimeout(resolve, 0))
    try {
      expect(settled).toHaveBeenCalledTimes(1)
      expect($projectTree.get()[0]?.label).toBe('pass 2')
      expect($projectTreeLoading.get()).toBe(true)
    } finally {
      batch[3].resolve(tree('final'))
      await Promise.all([first, ...waiting])
    }
    await vi.waitFor(() => expect($projectTreeLoading.get()).toBe(false))
    expect($projectTree.get()[0]?.label).toBe('final')
    expect(request).toHaveBeenCalledTimes(4)
  })

  it('recovers another stalled read when the preceding abandoned read has returned', async () => {
    vi.useFakeTimers()
    const slow = pendingTree()
    const second = pendingTree()
    const request = connect()
      .mockImplementationOnce(slow.read)
      .mockImplementationOnce(second.read)
      .mockResolvedValue(tree('last'))
    try {
      const first = refreshProjectTree()
      await slow.started
      const next = refreshProjectTree()
      await vi.advanceTimersByTimeAsync(2100)
      await second.started
      const more = refreshProjectTree()
      await vi.advanceTimersByTimeAsync(2100)
      expect(request).toHaveBeenCalledTimes(2)
      slow.resolve(tree('abandoned'))
      await vi.advanceTimersByTimeAsync(1)
      expect(request).toHaveBeenCalledTimes(3)
      await Promise.all([first, next, more])
      expect($projectTree.get()[0]?.label).toBe('last')
    } finally {
      slow.resolve(tree('cleanup'))
      second.resolve(tree('cleanup'))
      vi.useRealTimers()
    }
  })

  it('does not open a folder on a different agent after a delayed overview', async () => {
    const slow = pendingTree()
    const before = $startWorkSessionRequest.get()
    const first = connect().mockImplementationOnce(slow.read)
    const opening = openFolderAsProject('/picked-for-home')

    await slow.started
    selectConnection('other')
    const second = connect().mockResolvedValue(tree('other'))
    await refreshProjectTree()
    slow.resolve(tree('old agent'))
    await opening

    expect(first).toHaveBeenCalledTimes(1)
    expect(second).toHaveBeenCalledTimes(1)
    expect($startWorkSessionRequest.get()).toBe(before)
    expect($projectTree.get()[0]?.label).toBe('other')
  })

  it('ignores a stale profile socket even if the profile name is unchanged', async () => {
    const slow = pendingTree()
    connect().mockImplementationOnce(slow.read)

    const first = refreshProjectTree()
    await slow.started
    connect()
    slow.resolve(tree('old socket'))
    await first
    expect($projectTree.get()).toEqual([])
    expect($projectTreeLoading.get()).toBe(false)
  })

  it.each(['profile', 'all profiles'])(
    'replaces an unanswered %s read and releases the original callers',
    async view => {
      vi.useFakeTimers()
      const slow = pendingTree()

      try {
        const request = connect().mockImplementationOnce(slow.read).mockResolvedValue(tree('replacement'))
        vi.mocked(hermesApi).mockImplementation(request as never)
        setShowAllProfiles(view === 'all profiles')

        const first = refreshProjectTree()
        await slow.started
        await vi.advanceTimersByTimeAsync(3000)
        // A slow read alone does not create extra traffic.
        expect(request).toHaveBeenCalledTimes(1)
        const more = Array.from({ length: 8 }, () => refreshProjectTree())
        await vi.advanceTimersByTimeAsync(1)
        expect(request).toHaveBeenCalledTimes(2)
        await Promise.all([first, ...more])
        if (view === 'all profiles') {
          expect(hermesApiFresh).toHaveBeenCalledOnce()
        }
        expect($projectTree.get()[0].label).toBe('replacement')
        expect($projectTreeLoading.get()).toBe(false)

        if (view === 'profile') {
          slow.reject(new Error('method not found'))
        } else {
          slow.resolve(tree('abandoned'))
        }
        await vi.advanceTimersByTimeAsync(1)
        expect(request).toHaveBeenCalledTimes(2)
        expect($projectTree.get()[0].label).toBe('replacement')
        expect($projectsRpcAvailable.get()).toBe(true)
      } finally {
        slow.resolve(tree('cleanup'))
        vi.useRealTimers()
      }
    }
  )

  it('bounds retries when a second slow read is invalidated by more changes', async () => {
    vi.useFakeTimers()
    const slow = pendingTree()
    const second = pendingTree()
    const request = connect()
      .mockImplementationOnce(slow.read)
      .mockImplementationOnce(second.read)
      .mockResolvedValue(tree('last'))

    try {
      const first = refreshProjectTree()
      await slow.started
      const next = refreshProjectTree()
      await vi.advanceTimersByTimeAsync(3000)
      expect(request).toHaveBeenCalledTimes(2)
      const more = refreshProjectTree()
      await vi.advanceTimersByTimeAsync(10000)
      expect(request).toHaveBeenCalledTimes(2)
      second.resolve(tree('invalidated'))
      await Promise.all([first, next, more])
      expect(request).toHaveBeenCalledTimes(3)
      expect($projectTree.get()[0].label).toBe('last')
    } finally {
      slow.resolve(tree('cleanup'))
      second.resolve(tree('cleanup'))
      vi.useRealTimers()
    }
  })

  it('keeps the trailing read when an invalidated request fails', async () => {
    const slow = pendingTree()
    const request = connect().mockImplementationOnce(slow.read).mockResolvedValue(tree('fresh'))

    const first = refreshProjectTree()
    await slow.started
    const pending = refreshProjectTree()
    slow.reject(new Error('gateway connection closed'))
    await Promise.all([first, pending])
    expect(request).toHaveBeenCalledTimes(2)
    expect($projectTree.get()[0].label).toBe('fresh')
  })

  it('cannot join a stale Home read or let its failure disable Projects after Home → local → Home', async () => {
    const slow = pendingTree()
    const request = connect()
      .mockImplementationOnce(slow.read)
      .mockResolvedValueOnce(tree('local'))
      .mockResolvedValueOnce(tree('new Home'))

    vi.mocked(hermesApi).mockImplementation(request as never)
    setShowAllProfiles(true)
    const first = refreshProjectTree()
    await slow.started
    selectConnection('local')
    await refreshProjectTree()
    expect($projectTree.get()[0].label).toBe('local')
    selectConnection('home')
    await refreshProjectTree()
    slow.reject(new Error('method not found'))
    await first
    expect($projectsRpcAvailable.get()).toBe(true)
    expect($projectTree.get()[0].label).toBe('new Home')
    expect(request).toHaveBeenCalledTimes(3)
  })
})

describe('project session connection provenance', () => {
  it('tags tree-only overview and hydrated rows across Home → local → Home', async () => {
    for (const connectionId of ['home', 'local', 'home']) {
      const project = treeProject()
      connect(vi.fn().mockResolvedValue({ projects: [project], project, scoped_session_ids: [] }))
      selectConnection(connectionId)

      await refreshProjectTree()
      const hydrated = await fetchProjectSessions(project.id)

      expect($sessions.get()).toEqual([])
      expect(hydrated).not.toBeNull()

      for (const row of [...rows($projectTree.get()[0]), ...rows(hydrated!)]) {
        expect(sessionOwnerRouteFromRow(row)).toEqual({ connectionId, profile: row.profile })
      }

      // Stamp renderer copies, not the response object shared by transport caches.
      expect(rows(project).every(row => row.connection_id === undefined)).toBe(true)
      const before = $projectTree.get()
      await refreshProjectTree()
      expect($projectTree.get()).toBe(before)
    }
  })

  it.each(['overview', 'hydrated', 'all-profiles'])(
    'drops a late %s response when only the connection identity changes',
    async surface => {
      const pending = deferred<unknown>()
      const started = deferred<void>()

      const request = vi.fn(() => {
        started.resolve()

        return pending.promise
      })

      connect(request)
      vi.mocked(hermesApi).mockImplementation(request as never)
      setShowAllProfiles(surface === 'all-profiles')

      const result = surface === 'hydrated' ? fetchProjectSessions('project') : refreshProjectTree()
      await started.promise
      // Same profile and socket object: the registry identity itself must be guarded.
      selectConnection('local')
      pending.resolve({ projects: [treeProject()], project: treeProject(), scoped_session_ids: [] })
      const value = await result

      expect($projectTree.get()).toEqual([])

      if (surface === 'hydrated') {
        expect(value).toBeNull()
      }
    }
  )

  it('tags the all-profiles tree without replacing each row profile', async () => {
    const project = treeProject()
    project.previewSessions![0].profile = 'coder'
    vi.mocked(hermesApi).mockResolvedValue({ projects: [project], scoped_session_ids: [] })
    selectConnection('local')
    setShowAllProfiles(true)

    await refreshProjectTree()

    for (const row of rows($projectTree.get()[0])) {
      expect(sessionOwnerRouteFromRow(row)).toEqual({ connectionId: 'local', profile: 'coder' })
    }
  })

  it('leaves This device rows bare on the primary path (legacy profile door)', async () => {
    const project = treeProject()
    connect(vi.fn().mockResolvedValue({ projects: [project], project, scoped_session_ids: [] }))
    selectConnection('local', true)

    await refreshProjectTree()
    const hydrated = await fetchProjectSessions(project.id)

    for (const row of [...rows($projectTree.get()[0]), ...rows(hydrated!)]) {
      expect(row).not.toHaveProperty('connection_id')
      expect(sessionOwnerRouteFromRow(row)).toBeUndefined()
    }
  })

  it.each(['home', 'local'])('never re-owns a row that already names its connection (%s active)', async active => {
    const project = treeProject()

    for (const row of rows(project)) {
      row.connection_id = 'elsewhere'
    }

    vi.mocked(hermesApi).mockResolvedValue({ projects: [project], scoped_session_ids: [] })
    selectConnection(active)
    setShowAllProfiles(true)

    await refreshProjectTree()

    for (const row of rows($projectTree.get()[0])) {
      expect(sessionOwnerRouteFromRow(row)).toEqual({ connectionId: 'elsewhere', profile: 'default' })
    }
  })

  it('leaves legacy rows untagged when no registry identity exists', async () => {
    const project = treeProject()
    connect(vi.fn().mockResolvedValue({ projects: [project], project, scoped_session_ids: [] }))
    selectConnection(null)

    await refreshProjectTree()
    const hydrated = await fetchProjectSessions(project.id)

    for (const row of [...rows($projectTree.get()[0]), ...rows(hydrated!)]) {
      expect(row).not.toHaveProperty('connection_id')
      expect(sessionOwnerRouteFromRow(row)).toBeUndefined()
    }
  })
})
