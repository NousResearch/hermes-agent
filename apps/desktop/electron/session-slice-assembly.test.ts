import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  applyRemoteProfileSessionOutcomes,
  composeUnifiedSessionResponse,
  fetchPrimaryProfileSessions,
  ownerSessionScope
} from './profile-session-routing'
import { mergeRegistrySessionRows } from './registry-session-merge'
import {
  assembleSidebarSessionSlices,
  deriveProfilesTruncated,
  withProfileTruncatedFlag
} from './session-slice-assembly'

const flagsOf = (result: object): unknown => ('profiles_truncated' in result ? result.profiles_truncated : undefined)

// HADESK-1174: the batched sidebar's Load more reads recents.profiles_truncated, so a
// splice that dropped it left every owner profile with no Load more at all.
test('sidebar assembly preserves spliced truncation metadata and derives it when absent', () => {
  const failed = [{ profile: 'work', error: 'database is locked' }]
  const explicit = assembleSidebarSessionSlices(
    {
      sessions: [{ id: 'd1', profile: 'default' }],
      total: 400,
      profile_totals: { default: 400 },
      profiles_truncated: { default: true },
      profiles_usage: { default: { sessions: 400, tokens: 12 } },
      profiles_failed: { work: { failed: true, retry: true, error: 'database is locked' } },
      storage: { default: 'corrupt' },
      errors: failed
    },
    { sessions: [{ id: 'c1', profile: 'default' }], storage: { work: 'corrupt' } },
    { sessions: [], total: 3, profile_totals: { default: 3 } }
  )

  assert.deepEqual(explicit.recents.profiles_truncated, { default: true })
  assert.deepEqual(explicit.messaging.profile_totals, { default: 3 })
  assert.deepEqual(explicit.recents.profiles_usage, { default: { sessions: 400, tokens: 12 } })
  assert.deepEqual(explicit.recents.profiles_failed, {
    work: { failed: true, retry: true, error: 'database is locked' }
  })
  assert.deepEqual(explicit.recents.errors, failed)
  assert.deepEqual(explicit.storage, { default: 'corrupt', work: 'corrupt' })

  // A slice without flags: the rows kept against the profile's declared total.
  const rows = Array.from({ length: 50 }, (_, index) => ({ id: `s${index}`, profile: 'default' }))
  const workRows = Array.from({ length: 3 }, (_, index) => ({ id: `w${index}`, profile: 'work' }))
  const derived = assembleSidebarSessionSlices(
    { sessions: [...rows, ...workRows], total: 403, profile_totals: { default: 400, work: 3 } },
    { sessions: [] },
    { sessions: [] }
  )
  assert.deepEqual(derived.recents.profiles_truncated, { default: true, work: false })

  // Explicit flags are authoritative even when the totals would say otherwise.
  const stated = assembleSidebarSessionSlices(
    { sessions: rows, total: 400, profile_totals: { default: 400 }, profiles_truncated: { default: false } },
    { sessions: [] },
    { sessions: [] }
  )
  assert.deepEqual(stated.recents.profiles_truncated, { default: false })
})

test('a single-profile sidebar slice stamps its own Load more flag from its rows and total', () => {
  const rows = Array.from({ length: 50 }, (_, index) => ({ id: `s${index}`, profile: 'default' }))
  const deep = withProfileTruncatedFlag({ sessions: rows, total: 400, profile_totals: {} }, 'default')
  assert.deepEqual(deep.profiles_truncated, { default: true })
  assert.deepEqual(
    withProfileTruncatedFlag({ sessions: rows.slice(0, 3), total: 3, profile_totals: { default: 3 } }, 'default')
      .profiles_truncated,
    { default: false }
  )

  // The backend's own flags win; a slice with no total stays unflagged rather than guessing.
  const explicit = { sessions: [], total: 9, profiles_truncated: { default: false } }
  assert.equal(withProfileTruncatedFlag(explicit, 'default'), explicit)
  assert.equal(withProfileTruncatedFlag({ sessions: [] }, 'default').profiles_truncated, undefined)

  // The assembled sidebar carries the stamped flag to the renderer.
  assert.deepEqual(assembleSidebarSessionSlices(deep, { sessions: [] }, { sessions: [] }).recents.profiles_truncated, {
    default: true
  })
})

test('sidebar Load more flags count only the owner scope once a registry gateway is spliced in', async () => {
  const ownerRows = (count: number, total: number) => {
    const rows = Array.from({ length: count }, (_, index) => ({
      id: `owner-${index}`,
      profile: 'default',
      connection_id: 'local',
      last_active: 1000 - index
    }))

    return { rows, profileTotals: { default: total } }
  }

  const composeWith = async (ownerCount: number, ownerTotal: number) => {
    const { rows, profileTotals } = ownerRows(ownerCount, ownerTotal)
    const merged = [...rows]
    // Captured before the registry splice, as the Electron splice does.
    const ownerProfileTotals = { ...profileTotals }
    const registryRows = Array.from({ length: 50 }, (_, index) => ({
      id: `ssh-${index}`,
      profile: 'default',
      last_active: 900 - index
    }))

    await mergeRegistrySessionRows(
      [{ connectionId: 'ssh-box', kind: 'remote', backends: [{ descriptor: 'ssh-box', profileLabel: null }] }],
      new URLSearchParams({ limit: '50', offset: '0' }),
      async () => ({ sessions: registryRows, total: 200, profile_totals: { default: 200 } }),
      merged,
      profileTotals,
      {},
      new Set()
    )

    assert.equal(profileTotals.default, Math.max(ownerTotal, 200))

    return composeUnifiedSessionResponse({}, merged, 0, 50, profileTotals.default, profileTotals, [], {
      perConnectionWindow: true,
      ownerProfileTotals,
      ownerConnectionId: 'local'
    })
  }

  // The owner's own store has more rows than this window: Load more is needed.
  const deep = await composeWith(50, 400)
  assert.deepEqual(flagsOf(deep), { default: true })
  assert.equal(deep.sessions.length, 100)

  // A 200-chat ssh-box/default must not pretend local/default has another page.
  const whole = await composeWith(3, 3)
  assert.deepEqual(flagsOf(whole), { default: false })
  assert.equal(whole.profile_totals.default, 200)
})

test('owner truncation derivation ignores rows stamped by another registry connection', () => {
  const owner = [{ id: 'a', profile: 'default' }]
  const secondary = Array.from({ length: 50 }, (_, index) => ({
    id: `b${index}`,
    profile: 'default',
    connection_id: 'ssh-box'
  }))

  assert.deepEqual(deriveProfilesTruncated([...owner, ...secondary], { default: 1 }), { default: false })
  assert.deepEqual(deriveProfilesTruncated([...owner, ...secondary], { default: 1 }, { ownerConnectionId: 'local' }), {
    default: false
  })
  assert.deepEqual(deriveProfilesTruncated([...owner, ...secondary], { default: 2 }), { default: true })
  assert.deepEqual(deriveProfilesTruncated(owner, { default: 400 }), { default: true })
  assert.deepEqual(deriveProfilesTruncated(owner, {}), {})
})

test('a complete SSH alias cannot hide more local history under the same profile', () => {
  const merged: unknown[] = [
    { id: 'a', profile: 'prod' },
    { id: 'b', profile: 'prod' }
  ]
  const totals = { prod: 100 }
  const outcomes = [
    { profile: 'work-box', list: { sessions: [{ id: 'remote', profile: 'prod' }], total: 1 }, error: null }
  ]
  applyRemoteProfileSessionOutcomes(outcomes, merged, totals, 100)
  merged.reverse()
  const owner = ownerSessionScope(totals, outcomes, null, 'local')
  const result = composeUnifiedSessionResponse({}, merged, 0, 2, 101, totals, [], {
    perConnectionWindow: true,
    ownerConnectionId: owner.ownerConnectionId,
    ownerProfileTotals: owner.profileTotals
  })
  assert.deepEqual(flagsOf(result), { prod: true })
})

test('an untagged SSH override cannot fill a pinned gateway’s last missing row', () => {
  const merged: unknown[] = [{ id: 'box', profile: 'prod', connection_id: 'box' }]
  const outcomes = [{ profile: 'work', list: { sessions: [{ id: 'ssh', profile: 'prod' }], total: 1 }, error: null }]
  applyRemoteProfileSessionOutcomes(outcomes, merged, {}, 0)
  const owner = ownerSessionScope({ work: 1 }, outcomes, 'box', 'local', new Map([['box', { prod: 2 }]]))
  const result = composeUnifiedSessionResponse({}, merged, 0, 1, 3, { prod: 2, work: 1 }, [], {
    perConnectionWindow: true,
    requireOwnerTag: true,
    ownerConnectionId: owner.ownerConnectionId,
    ownerProfileTotals: owner.profileTotals
  })
  assert.deepEqual(flagsOf(result), { prod: true })
})

test('only the window owner scope contributes Load more totals', () => {
  const primary = { default: 5 }
  const aliased = [{ profile: 'work-box', list: { sessions: [{ id: 'w1', profile: 'prod' }], total: 3 }, error: null }]

  // Unpinned, or pinned to the gateway the primary aggregate read: the primary scope owns it.
  assert.partialDeepStrictEqual(ownerSessionScope(primary, [], null, 'local'), {
    ownerConnectionId: 'local',
    profileTotals: primary
  })
  assert.partialDeepStrictEqual(ownerSessionScope(primary, [], 'local', 'local'), {
    ownerConnectionId: 'local',
    profileTotals: primary
  })

  // An SSH override served under an alias is keyed by the profile its rows carry.
  assert.deepEqual(ownerSessionScope({ 'work-box': 3 }, aliased, null, 'local').profileTotals, { prod: 3 })

  // Pinned to another gateway: its own reported totals and connection id own the window.
  assert.partialDeepStrictEqual(
    ownerSessionScope(primary, [], 'ssh-box', 'local', new Map([['ssh-box', { default: 200 }]])),
    { ownerConnectionId: 'ssh-box', profileTotals: { default: 200 } }
  )
  assert.deepEqual(ownerSessionScope(primary, [], 'ssh-box', 'local', new Map()).profileTotals, {})
})

test('an empty primary scope never leaks a spliced gateway’s truncation', async () => {
  const merged: unknown[] = []
  const profileTotals: Record<string, number> = {}
  const registryTotals = new Map<string, Record<string, number>>()
  const sshRows = Array.from({ length: 50 }, (_, index) => ({ id: `ssh-${index}`, profile: 'default' }))

  await mergeRegistrySessionRows(
    [{ connectionId: 'ssh-box', kind: 'remote', backends: [{ descriptor: 'ssh-box', profileLabel: null }] }],
    new URLSearchParams('limit=50'),
    async () => ({ sessions: sshRows, total: 200, profile_totals: { default: 200 } }),
    merged,
    profileTotals,
    {},
    new Set(),
    registryTotals
  )

  const owner = ownerSessionScope({}, [], undefined, undefined, registryTotals)
  assert.equal(owner.ownerConnectionId, null)
  assert.deepEqual(owner.profileTotals, {})

  const result = composeUnifiedSessionResponse({}, merged, 0, 50, profileTotals.default, profileTotals, [], {
    perConnectionWindow: true,
    ownerProfileTotals: owner.profileTotals,
    ownerConnectionId: owner.ownerConnectionId
  })

  // Evaluated but empty: `{}` is an answer, not a reason to derive from spliced totals.
  assert.deepEqual(flagsOf(result), {})
  assert.equal(result.sessions.length, 50)
  assert.deepEqual(
    assembleSidebarSessionSlices(result, { sessions: [] }, { sessions: [] }).recents.profiles_truncated,
    {}
  )
  // Even an explicit `{}` stays authoritative next to a 200-chat gateway's profile totals.
  assert.deepEqual(
    assembleSidebarSessionSlices(
      { sessions: [], total: 0, profile_totals: { default: 200 }, profiles_truncated: {} },
      { sessions: [] },
      { sessions: [] }
    ).recents.profiles_truncated,
    {}
  )
})

test('a window pinned to a registry gateway paginates on that gateway’s own totals', async () => {
  const localRows = Array.from({ length: 50 }, (_, index) => ({
    id: `local-${index}`,
    profile: 'default',
    connection_id: 'local',
    last_active: 1000 - index
  }))

  const composePinned = async (sshCount: number, sshTotal: number) => {
    const merged = [...localRows]
    const profileTotals = { default: 400 }
    const registryTotals = new Map<string, Record<string, number>>()
    const sshRows = Array.from({ length: sshCount }, (_, index) => ({
      id: `ssh-${index}`,
      profile: 'default',
      last_active: 900 - index
    }))

    await mergeRegistrySessionRows(
      [{ connectionId: 'ssh-box', kind: 'remote', backends: [{ descriptor: 'ssh-box', profileLabel: null }] }],
      new URLSearchParams('limit=50'),
      async () => ({ sessions: sshRows, total: sshTotal, profile_totals: { default: sshTotal } }),
      merged,
      profileTotals,
      {},
      new Set(),
      registryTotals
    )

    const owner = ownerSessionScope({ default: 400 }, [], 'ssh-box', 'local', registryTotals)

    assert.deepEqual(owner.profileTotals, { default: sshTotal })

    return composeUnifiedSessionResponse({}, merged, 0, 50, profileTotals.default, profileTotals, [], {
      perConnectionWindow: true,
      ownerProfileTotals: owner.profileTotals,
      ownerConnectionId: owner.ownerConnectionId
    })
  }

  const deep = await composePinned(50, 200)
  assert.deepEqual(flagsOf(deep), { default: true })

  // ssh-box's own store is complete even though local/default has 400 chats.
  const whole = await composePinned(3, 3)
  assert.deepEqual(flagsOf(whole), { default: false })
})

test('an aliased remote override keys its Load more total by the profile its rows carry', () => {
  const rows = Array.from({ length: 50 }, (_, index) => ({ id: `p${index}`, profile: 'prod' }))
  const outcomes = [{ profile: 'work-box', list: { sessions: rows, total: 50 }, error: null }]
  const merged: unknown[] = []
  const profileTotals: Record<string, number> = {}

  applyRemoteProfileSessionOutcomes(outcomes, merged, profileTotals, 0)
  assert.deepEqual(profileTotals, { 'work-box': 50 })

  const owner = ownerSessionScope(profileTotals, outcomes, null, 'local')
  assert.deepEqual(owner.profileTotals, { prod: 50 })

  const result = composeUnifiedSessionResponse({}, merged, 0, 50, 50, profileTotals, [], {
    perConnectionWindow: true,
    ownerProfileTotals: owner.profileTotals,
    ownerConnectionId: owner.ownerConnectionId
  })
  assert.deepEqual(flagsOf(result), { prod: false })
})

test('a single-profile sidebar read past the backend cap pages instead of sending an invalid limit', async () => {
  const calls: Array<[number, number]> = []
  const rows = Array.from({ length: 700 }, (_, index) => ({
    id: `s${index}`,
    profile: 'default',
    last_active: 1000 - index
  }))

  const result = await fetchPrimaryProfileSessions(
    new URLSearchParams({ profile: 'default', limit: '550', offset: '0' }),
    async (_profile, path) => {
      const params = new URL(path, 'http://x').searchParams
      const limit = Number(params.get('limit'))
      const offset = Number(params.get('offset'))
      calls.push([limit, offset])

      if (limit > 500) {
        throw new Error(`backend rejects limit ${limit}`) // FastAPI Query(20, ge=0, le=500)
      }

      return {
        sessions: rows.slice(offset, offset + limit),
        total: rows.length,
        profile_totals: { default: rows.length },
        limit,
        offset
      }
    }
  )

  assert.deepEqual(calls, [
    [500, 0],
    [50, 500]
  ])
  assert.equal(result.sessions.length, 550)
  assert.equal(result.limit, 550)
  assert.equal(result.offset, 0)
  assert.equal(result.profile_totals.default, 700)

  // A read within the cap keeps its single request — the 99% case pays nothing.
  const single: string[] = []
  await fetchPrimaryProfileSessions(
    new URLSearchParams({ profile: 'default', limit: '500', offset: '0' }),
    async (_p, path) => {
      single.push(path)

      return { sessions: rows.slice(0, 500), total: rows.length, profile_totals: { default: rows.length } }
    }
  )
  assert.deepEqual(single, ['/api/profiles/sessions?profile=default&limit=500&offset=0'])

  // The backend caps only `limit`: a shallow page keeps its own offset in one request.
  const shallow: Array<[number, number]> = []
  await fetchPrimaryProfileSessions(
    new URLSearchParams({ profile: 'default', limit: '50', offset: '500' }),
    async (_p, path) => {
      const params = new URL(path, 'http://x').searchParams
      const limit = Number(params.get('limit'))
      const offset = Number(params.get('offset'))
      shallow.push([limit, offset])

      return {
        sessions: rows.slice(offset, offset + limit),
        total: rows.length,
        profile_totals: { default: rows.length }
      }
    }
  )
  assert.deepEqual(shallow, [[50, 500]])

  // A deep page reads from its requested offset, not from 0.
  const offsetCalls: Array<[number, number]> = []
  const offsetResult = await fetchPrimaryProfileSessions(
    new URLSearchParams({ profile: 'default', limit: '600', offset: '50' }),
    async (_p, path) => {
      const params = new URL(path, 'http://x').searchParams
      const limit = Number(params.get('limit'))
      const offset = Number(params.get('offset'))
      offsetCalls.push([limit, offset])

      return {
        sessions: rows.slice(offset, offset + limit),
        total: rows.length,
        profile_totals: { default: rows.length }
      }
    }
  )
  assert.deepEqual(offsetCalls, [
    [500, 50],
    [100, 50 + 500]
  ])
  assert.equal(offsetCalls.length, 2)
  assert.equal(offsetResult.sessions.length, 600)
  assert.equal(offsetResult.offset, 50)
  const firstOffsetRow = offsetResult.sessions[0]
  assert.ok(firstOffsetRow && typeof firstOffsetRow === 'object' && 'id' in firstOffsetRow)
  assert.equal(firstOffsetRow.id, 's50')
})

// #169998: two machines with an agent of one name were counted as one, so neither card knew what was left.
test('the merged sidebar keeps the counts of same-named agents on two machines apart', () => {
  const { agentTotals } = ownerSessionScope({ default: 5 }, [], null, null, new Map([['studio', { default: 70 }]]))
  const list = composeUnifiedSessionResponse({}, [], 0, 50, 75, { default: 75 }, [], { agentTotals })
  const sidebar = assembleSidebarSessionSlices(list, { sessions: [] }, list)

  for (const slice of [sidebar.recents, sidebar.messaging]) {
    assert.deepEqual('agent_totals' in slice && slice.agent_totals, { '': { default: 5 }, studio: { default: 70 } })
  }
})
