import { beforeEach, expect, it, vi } from 'vitest'

import type * as ClientApi from './client'

vi.mock('@/lib/legacy-session-owner-backfill', () => ({ maybeBackfillLegacySessionOwners: vi.fn() }))
vi.mock('@/store/transcript-tail', () => ({ recordTranscriptTail: vi.fn() }))
vi.mock('./client', async importOriginal => ({
  ...(await importOriginal<typeof ClientApi>()),
  hermesApi: vi.fn()
}))
import { isSessionMutationSuperseded } from '../../../shared/src/session-http-mutations'

import { hermesApi, setApiRequestConnection, setApiRequestProfile, setSessionOwnerResolver } from './client'
import {
  deleteSession,
  getSessionMutationSnapshot,
  renameSession,
  setSessionArchived,
  setSessionPinnedRemote,
  setSessionUnreadRemote
} from './sessions'

beforeEach(() => {
  vi.mocked(hermesApi).mockReset()
  setApiRequestConnection('owner')
  setApiRequestProfile('work')
})

it.each([null, 'machine-a'])('keeps queued untagged unread writes on the clicked route %s', async connectionId => {
  const { markSessionUnread } = await import('@/store/session-unread-remote')
  const { makeSessionInfo } = await import('@/test/session-info')
  const row = makeSessionInfo({ id: 'queued', profile: 'work', unread: false })
  const gate = Promise.withResolvers<void>()
  setApiRequestConnection(connectionId)
  setSessionOwnerResolver(null)
  vi.mocked(hermesApi).mockImplementation(async request => {
    await gate.promise

    return (
      request.method === 'PATCH' ? { ok: true } : { exists: true, runtime_revision: 2, runtime_generation: 1 }
    ) as never
  })
  const first = markSessionUnread(row, true)
  const second = markSessionUnread(row, false)
  setApiRequestConnection('machine-b')
  gate.resolve()
  await Promise.all([first, second])
  expect(vi.mocked(hermesApi).mock.calls.map(([r]) => r.connectionId)).toEqual(Array(4).fill(connectionId))
})

it('concurrent equal sidebar edits share the missing-snapshot verdict on older standalone servers', async () => {
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      throw new Error('404: {"detail":"No such API endpoint: /api/sessions/shared-old/mutation-snapshot"}')
    }

    return { ok: true } as never
  })

  const results = await Promise.allSettled([
    renameSession('shared-old', 'same name', 'work'),
    renameSession('shared-old', 'same name', 'work')
  ])

  expect(results.map(result => result.status)).toEqual(['fulfilled', 'fulfilled'])
  expect(
    vi.mocked(hermesApi).mock.calls.filter(([request]) => !request.method || request.method === 'GET')
  ).toHaveLength(1)
})

it('a missing-route response from a write never selects an unfenced retry', async () => {
  const missing = new Error('404: {"detail":"No such API endpoint: /api/sessions/write-only"}')
  const writes: unknown[] = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_revision: 2, runtime_generation: 1 } as never
    }

    writes.push(request.body)
    throw missing
  })

  await expect(renameSession('write-only', 'same name', 'work')).rejects.toBe(missing)
  expect(writes).toHaveLength(1)
  expect(writes[0]).toMatchObject({ request_id: expect.any(String), expected_revision: 2 })
})

it('uses owner snapshots and preserves the exact delete identity after a lost reply', async () => {
  let lost = true
  const writes: unknown[] = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_revision: 12, runtime_generation: 8 } as never
    }

    writes.push(request)

    if (lost) {
      lost = false
      throw new Error('network disconnected after commit')
    }

    return { deleted_ids: ['delete-me'], revision: 13 } as never
  })
  const owner = { connectionId: 'server', profile: 'work' }
  await expect(deleteSession('delete-me', owner)).rejects.toThrow('network disconnected')
  setApiRequestConnection('unrelated')
  await deleteSession('delete-me', owner)
  expect(writes).toHaveLength(2)
  expect(writes[1]).toEqual(writes[0])
  const request = writes[0] as { path: string; connectionId: string }
  const url = new URL(request.path, 'http://localhost')
  expect(request.connectionId).toBe('server')
  expect(url.searchParams.get('expected_revision')).toBe('12')
  expect(url.searchParams.get('expected_generation')).toBe('8')
  expect(url.searchParams.get('request_id')).toBeTruthy()
})

it('all sidebar mutations use real counters and surface conflicts without a blind write', async () => {
  const calls = [
    () => renameSession('sidebar', 'name', 'work'),
    () => setSessionArchived('sidebar', true, 'work'),
    () => setSessionPinnedRemote('sidebar', false, 'work'),
    () => setSessionUnreadRemote('sidebar', true, 'work')
  ]

  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_revision: 19, runtime_generation: 4 } as never
    }

    expect(request.body).toMatchObject({
      expected_revision: 19,
      expected_generation: 4,
      request_id: expect.any(String),
      profile: 'work'
    })
    throw new Error('revision_conflict')
  })

  for (const invoke of calls) {
    await expect(invoke()).rejects.toThrow('revision_conflict')
  }
  vi.mocked(hermesApi)
    .mockReset()
    .mockResolvedValue({ exists: true } as never)
  await expect(renameSession('unknown-counter', 'name')).rejects.toThrow(/snapshot/)
  expect(hermesApi).toHaveBeenCalledTimes(1)
})

// The pin write is the one mutation whose failure nobody can show the user: the sidebar
// repaints the row and pin-sync swallows the rejection, so a fence that moved between the
// snapshot and the PATCH silently reverted the toggle and the next list page re-adopted the
// server's stale flag. It therefore re-reads the snapshot and re-fences; every other edit
// still surfaces its conflict after the single attempt above.
it('pin writes re-fence after a revision conflict; other edits still surface theirs', async () => {
  const snapshots = [
    { exists: true, runtime_revision: 12, runtime_generation: 8 },
    { exists: true, runtime_revision: 13, runtime_generation: 8 }
  ]
  const pins: unknown[] = []
  let reads = 0
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      return snapshots[Math.min(reads, snapshots.length - 1)] as never
    }
    reads += 1
    pins.push(request.body)
    if (pins.length === 1) {
      throw new Error('revision_conflict')
    }
    return { ok: true } as never
  })

  await expect(setSessionPinnedRemote('pinned-race', false, 'work')).resolves.toEqual({ ok: true })
  expect(pins).toHaveLength(2)
  expect(pins[0]).toMatchObject({ pinned: false, expected_revision: 12, expected_generation: 8 })
  expect(pins[1]).toMatchObject({ pinned: false, expected_revision: 13, expected_generation: 8 })

  // A non-pin edit keeps one attempt: snapshot, one write, the conflict.
  reads = 0
  pins.length = 0
  vi.mocked(hermesApi)
    .mockClear()
    .mockImplementation(async request => {
      if (!request.method || request.method === 'GET') {
        return snapshots[0] as never
      }
      pins.push(request.body)
      throw new Error('revision_conflict')
    })
  await expect(renameSession('conflict-surface', 'name', 'work')).rejects.toThrow('revision_conflict')
  expect(pins).toHaveLength(1)
})

// The retry gate is the payload shape, not the presence of a `pinned` key: an archive carries
// `pinned: false` too, and re-fencing it would apply a destructive edit to a row that moved.
it('an archive payload (which also carries pinned) never re-fences on a conflict', async () => {
  const writes: unknown[] = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_revision: 3, runtime_generation: 1 } as never
    }
    writes.push(request.body)
    throw new Error('revision_conflict')
  })

  await expect(setSessionArchived('archive-race', true, 'work')).rejects.toThrow('revision_conflict')
  expect(writes).toEqual([expect.objectContaining({ archived: true, pinned: false, expected_revision: 3 })])
})

// R12: an older standalone runtime has no fencing route (its SPA catch-all answers the exact
// marker below); sidebar edits there keep the base write. Any other refusal of the snapshot read
// (a profile 404, permission, timeout, an unavailable authority) is never a downgrade.
it('sidebar edits fall back to the base write only when the backend lacks the fencing route', async () => {
  const routeMissing = '404: {"detail":"No such API endpoint: /api/sessions/old/mutation-snapshot"}'
  const writes: Array<{ path: string; method?: string; body?: unknown }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      throw new Error(routeMissing)
    }
    writes.push(request as never)

    return { ok: true } as never
  })

  await renameSession('old', 'name', 'work')
  await setSessionArchived('old', true, 'work')
  await setSessionPinnedRemote('old', true, 'work')
  await setSessionUnreadRemote('old', false, 'work')
  await deleteSession('old', { connectionId: 'server', profile: 'work' })
  expect(writes.map(write => [write.method, write.body])).toEqual([
    ['PATCH', { title: 'name', profile: 'work' }],
    ['PATCH', { archived: true, pinned: false, profile: 'work' }],
    ['PATCH', { pinned: true, profile: 'work' }],
    ['PATCH', { unread: false, profile: 'work' }],
    ['DELETE', undefined]
  ])
  expect(new URL(writes[4].path, 'http://localhost').search).toBe('?profile=work')

  for (const refusal of [
    '404: {"detail":"Profile \'work\' does not exist."}',
    '403: permission_denied',
    '503: {"detail":"session_authority_unavailable"}',
    'Request timed out'
  ]) {
    writes.length = 0
    vi.mocked(hermesApi)
      .mockReset()
      .mockImplementation(async request => {
        if (!request.method || request.method === 'GET') {
          throw new Error(refusal)
        }
        writes.push(request as never)

        return { ok: true } as never
      })
    await expect(renameSession('old', 'name', 'work')).rejects.toThrow(refusal)
    expect(writes).toEqual([])
  }
})

// N21: an older headless `hermes serve` (SSH remotes) answers an unmatched GET with its own fixed
// catch-all body, formatted by Electron's httpStatusError. That is the same route verdict.
it('sidebar edits on an older headless serve fall back to the base write', async () => {
  const headless =
    '404: {"error":"Headless backend (hermes serve): web UI disabled \u2014 use `hermes dashboard` for the browser UI."}'
  const writes: Array<{ method?: string; body?: unknown }> = []
  vi.mocked(hermesApi)
    .mockReset()
    .mockImplementation(async request => {
      if (!request.method || request.method === 'GET') {
        throw new Error(headless)
      }
      writes.push(request as never)

      return { ok: true } as never
    })

  await renameSession('ssh', 'name', 'work')
  await setSessionArchived('ssh', true, 'work')
  await setSessionPinnedRemote('ssh', true, 'work')
  await setSessionUnreadRemote('ssh', false, 'work')
  await deleteSession('ssh', { connectionId: 'server', profile: 'work' })
  expect(writes.map(write => [write.method, write.body])).toEqual([
    ['PATCH', { title: 'name', profile: 'work' }],
    ['PATCH', { archived: true, pinned: false, profile: 'work' }],
    ['PATCH', { pinned: true, profile: 'work' }],
    ['PATCH', { unread: false, profile: 'work' }],
    ['DELETE', undefined]
  ])

  // FastAPI's bare 404 is no route verdict: it keeps the fenced path and writes nothing.
  writes.length = 0
  vi.mocked(hermesApi)
    .mockReset()
    .mockImplementation(async request => {
      if (!request.method || request.method === 'GET') {
        throw new Error('404: {"detail":"Not Found"}')
      }
      writes.push(request as never)

      return { ok: true } as never
    })
  await expect(renameSession('ssh', 'name', 'work')).rejects.toThrow('Not Found')
  expect(writes).toEqual([])
})

it('routes setSessionPinnedRemote and renameSession with a ProfileScope connectionId onto the owning gateway', async () => {
  const seen: Array<{ connectionId?: null | string; method?: string; path: string; profile?: null | string }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 4, runtime_revision: 1 } as never
    }

    return { ok: true, pinned: true, title: 'New' } as never
  })

  await setSessionPinnedRemote('remote-1', true, { connectionId: 'remote-b', profile: 'agent-a' })
  await renameSession('remote-1', 'New', { connectionId: 'remote-b', profile: 'agent-a' })

  expect(seen).toEqual([
    {
      connectionId: 'remote-b',
      method: undefined,
      path: '/api/sessions/remote-1/mutation-snapshot?profile=agent-a',
      profile: 'agent-a'
    },
    {
      connectionId: 'remote-b',
      method: 'PATCH',
      path: '/api/sessions/remote-1',
      profile: 'agent-a'
    },
    {
      connectionId: 'remote-b',
      method: undefined,
      path: '/api/sessions/remote-1/mutation-snapshot?profile=agent-a',
      profile: 'agent-a'
    },
    {
      connectionId: 'remote-b',
      method: 'PATCH',
      path: '/api/sessions/remote-1',
      profile: 'agent-a'
    }
  ])
})

it('pins mutation-snapshot and mutateSessionHttp to the known remote owner when caller passes only a bare profile', async () => {
  const seen: Array<{ connectionId?: null | string; method?: string; path: string; profile?: null | string }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 4, runtime_revision: 2 } as never
    }

    return { ok: true } as never
  })

  setSessionOwnerResolver(id =>
    id === 'remote-owned-1' ? { connectionId: 'remote-b', profile: 'agent-a' } : undefined
  )

  try {
    await getSessionMutationSnapshot('remote-owned-1', 'agent-a')
    await setSessionArchived('remote-owned-1', true, 'agent-a')
  } finally {
    setSessionOwnerResolver(null)
  }

  expect(seen).toEqual([
    {
      connectionId: 'remote-b',
      method: undefined,
      path: '/api/sessions/remote-owned-1/mutation-snapshot?profile=agent-a',
      profile: 'agent-a'
    },
    {
      connectionId: 'remote-b',
      method: undefined,
      path: '/api/sessions/remote-owned-1/mutation-snapshot?profile=agent-a',
      profile: 'agent-a'
    },
    {
      connectionId: 'remote-b',
      method: 'PATCH',
      path: '/api/sessions/remote-owned-1',
      profile: 'agent-a'
    }
  ])
})

it('does not redirect a bare-profile edit onto another profile owner sharing the same session id', async () => {
  const seen: Array<{ connectionId?: null | string; method?: string; path: string; profile?: null | string }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 4, runtime_revision: 2 } as never
    }

    return { ok: true } as never
  })

  // Cached owner holds `shared-id` on `remote-b` under `agent-a`, while caller explicitly edits `work`.
  setSessionOwnerResolver(id => (id === 'shared-id' ? { connectionId: 'remote-b', profile: 'agent-a' } : undefined))

  try {
    await getSessionMutationSnapshot('shared-id', 'work')
    await setSessionArchived('shared-id', true, 'work')
  } finally {
    setSessionOwnerResolver(null)
  }

  expect(seen).toEqual([
    {
      connectionId: 'owner',
      method: undefined,
      path: '/api/sessions/shared-id/mutation-snapshot?profile=work',
      profile: 'work'
    },
    {
      connectionId: 'owner',
      method: undefined,
      path: '/api/sessions/shared-id/mutation-snapshot?profile=work',
      profile: 'work'
    },
    {
      connectionId: 'owner',
      method: 'PATCH',
      path: '/api/sessions/shared-id',
      profile: 'work'
    }
  ])
})

it('uses the cached owner targetProfile on snapshot query and PATCH body when profile and targetProfile differ', async () => {
  const seen: Array<{
    body?: unknown
    connectionId?: null | string
    method?: string
    path: string
    profile?: null | string
  }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      body: request.body,
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 4, runtime_revision: 3 } as never
    }

    return { ok: true } as never
  })

  setSessionOwnerResolver(id =>
    id === 'aliased-1' ? { connectionId: 'remote-b', profile: 'office', targetProfile: 'research' } : undefined
  )

  try {
    await setSessionArchived('aliased-1', true, 'office')
  } finally {
    setSessionOwnerResolver(null)
  }

  expect(seen).toHaveLength(2)
  expect(seen[0]).toMatchObject({
    connectionId: 'remote-b',
    path: '/api/sessions/aliased-1/mutation-snapshot?profile=research',
    profile: 'research'
  })
  expect(seen[1]).toMatchObject({
    body: expect.objectContaining({ archived: true, profile: 'research' }),
    connectionId: 'remote-b',
    method: 'PATCH',
    path: '/api/sessions/aliased-1',
    profile: 'research'
  })
})

it('translates bare profile to targetProfile even when the owning connection is already ambient', async () => {
  const seen: Array<{
    body?: unknown
    connectionId?: null | string
    method?: string
    path: string
    profile?: null | string
  }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      body: request.body,
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 5, runtime_revision: 4 } as never
    }

    return { ok: true } as never
  })

  // Ambient connection in this suite is 'owner'; owner is also on 'owner'
  // with desktop profile 'office' mapped to backend targetProfile 'research'.
  setSessionOwnerResolver(id =>
    id === 'ambient-aliased-1' ? { connectionId: 'owner', profile: 'office', targetProfile: 'research' } : undefined
  )

  try {
    await setSessionArchived('ambient-aliased-1', true, 'office')
  } finally {
    setSessionOwnerResolver(null)
  }

  expect(seen).toHaveLength(2)
  expect(seen[0]).toMatchObject({
    path: '/api/sessions/ambient-aliased-1/mutation-snapshot?profile=research',
    profile: 'research'
  })
  expect(seen[1]).toMatchObject({
    body: expect.objectContaining({ archived: true, profile: 'research' }),
    method: 'PATCH',
    path: '/api/sessions/ambient-aliased-1',
    profile: 'research'
  })
})

it('still pins a known local owner when the ambient connection is unknown (untagged remote primary)', async () => {
  const seen: Array<{ connectionId?: null | string; method?: string; path: string; profile?: null | string }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 6, runtime_revision: 5 } as never
    }

    return { ok: true } as never
  })

  setApiRequestConnection(null)
  setSessionOwnerResolver(id => (id === 'local-row-1' ? { connectionId: 'local', profile: 'laptop' } : undefined))

  try {
    await setSessionArchived('local-row-1', true, 'laptop')
  } finally {
    setSessionOwnerResolver(null)
  }

  expect(seen).toEqual([
    {
      connectionId: 'local',
      method: undefined,
      path: '/api/sessions/local-row-1/mutation-snapshot?profile=laptop',
      profile: 'laptop'
    },
    {
      connectionId: 'local',
      method: 'PATCH',
      path: '/api/sessions/local-row-1',
      profile: 'laptop'
    }
  ])
})

it('keeps a pinnedRoute primary pin write on connectionId null despite ambient connection and matching owner hint', async () => {
  const seen: Array<{
    body?: unknown
    connectionId?: null | string
    method?: string
    path: string
    profile?: null | string
  }> = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    seen.push({
      body: request.body,
      connectionId: request.connectionId,
      method: request.method,
      path: request.path,
      profile: request.profile
    })

    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_generation: 7, runtime_revision: 1 } as never
    }

    return { ok: true } as never
  })

  setApiRequestConnection('owner')
  setSessionOwnerResolver(id =>
    id === 'primary-1' ? { connectionId: 'remote-b', profile: 'default', targetProfile: 'remote-work' } : undefined
  )

  try {
    await setSessionPinnedRemote('primary-1', true, { connectionId: null, pinnedRoute: true, profile: 'default' })
  } finally {
    setSessionOwnerResolver(null)
  }

  expect(seen).toEqual([
    {
      body: undefined,
      connectionId: null,
      method: undefined,
      path: '/api/sessions/primary-1/mutation-snapshot?profile=default',
      profile: 'default'
    },
    {
      body: expect.objectContaining({ pinned: true, profile: 'default' }),
      connectionId: null,
      method: 'PATCH',
      path: '/api/sessions/primary-1',
      profile: 'default'
    }
  ])
})

// A pin followed by an unpin uses a different mutation key, so both can be out at once. The newer
// unpin commits first, the older pin gets a stale-precondition refusal, and pin-sync passes a
// `shouldRetry` gate that sees its intent is no longer current: the retry must end there instead
// of re-reading the fence and re-sending `pinned: true` over the unpin.
it('a pin whose newer unpin superseded it never re-fences its stale value', async () => {
  const writes: unknown[] = []
  vi.mocked(hermesApi).mockImplementation(async request => {
    if (!request.method || request.method === 'GET') {
      return { exists: true, runtime_revision: 12, runtime_generation: 8 } as never
    }

    writes.push(request.body)
    throw new Error('409: {"detail":"revision_conflict"}')
  })

  const error = await setSessionPinnedRemote('race', true, 'work', { shouldRetry: () => false }).catch(
    (cause: unknown) => cause
  )

  expect(isSessionMutationSuperseded(error)).toBe(true)
  // One snapshot, one write: the stale `pinned: true` was never replayed.
  expect(writes).toEqual([expect.objectContaining({ pinned: true, expected_revision: 12 })])
})
