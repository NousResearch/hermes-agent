import assert from 'node:assert/strict'

import { test } from 'vitest'

import { buildSidebarSessionSliceParams } from './profile-session-routing'
import { mergeRegistrySessionRows, primaryRowsPerConnection } from './registry-session-merge'

const chats = ['a', 'b', 'c'].map(id => ({ id, profile: 'retirement' }))

const sidebar = buildSidebarSessionSliceParams(new URLSearchParams({ recents_profile: 'all' })).recents
const flat = new URLSearchParams({ profile: 'all' })

const merge = async (
  merged: unknown[],
  profileTotals: Record<string, number>,
  read: URLSearchParams,
  primary: unknown,
  backendId = 'host'
) =>
  mergeRegistrySessionRows(
    [{ backendId, backends: [{ descriptor: 'r', profileLabel: null }], connectionId: 'office', kind: 'remote' }],
    new URLSearchParams({ limit: '20', offset: '0' }),
    async () => ({ profile_totals: { retirement: 3 }, sessions: chats.map(row => ({ ...row })), total: 3 }),
    merged,
    profileTotals,
    { primaryBackendId: 'host' },
    undefined,
    undefined,
    await primaryRowsPerConnection(read, merged, async () => primary)
  )

const ids = (rows: unknown[], connection?: string) =>
  rows.flatMap(row => {
    const session = row as { connection_id?: string; id: string }

    return session.connection_id === connection ? [session.id] : []
  })

// #166267: "This device" and a saved remote connection reach one machine. The remote's rows were
// dropped as copies of the local ones, so its agents listed no history.
test('the sidebar lists a machine under each connection that reaches it, and counts its chats once', async () => {
  const merged: unknown[] = chats.map(row => ({ ...row }))
  const profileTotals = { retirement: 3 }

  assert.equal(await merge(merged, profileTotals, sidebar, { mode: 'local' }), 0)
  assert.deepEqual(ids(merged), ['a', 'b', 'c'])
  assert.deepEqual(ids(merged, 'office'), ['a', 'b', 'c'])
  assert.equal(profileTotals.retirement, 3)
})

test('a chat stays one row in a flat list, on its own connection, and when its connection is unknown', async () => {
  for (const [read, primary] of [
    [flat, { mode: 'local' }],
    [sidebar, { connectionId: 'office', mode: 'remote' }],
    [sidebar, { mode: 'remote' }]
  ] as const) {
    const merged: unknown[] = chats.map(row => ({ ...row }))

    await merge(merged, { retirement: 3 }, read, primary)
    assert.equal(merged.length, 3)
  }
})

// Transferring an agent copies its chats to a machine with its own install id. Two rows for one chat
// leave both without Pin, Archive and Delete in the sidebar.
test('a chat transferred to another machine stays one row in the sidebar', async () => {
  for (const backendId of ['cloud', '']) {
    const merged: unknown[] = chats.map(row => ({ ...row }))

    await merge(merged, { retirement: 3 }, sidebar, { mode: 'local' }, backendId)
    assert.deepEqual(ids(merged), ['a', 'b', 'c'])
    assert.equal(merged.length, 3)
  }
})
