import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  composeUnifiedSessionResponse,
  mergePerConnectionSessionWindow,
  tagPrimarySessionRows
} from './profile-session-routing'

test('per-connection windowing keeps remote-only profile unpinned chats when local fills the global limit', () => {
  const localRows = Array.from({ length: 50 }, (_, index) => ({
    id: `local-${index}`,
    profile: 'default',
    last_active: 2000 - index
  }))
  const remoteUnpinned = Array.from({ length: 10 }, (_, index) => ({
    id: `remote-unpinned-${index}`,
    connection_id: 'remote-b',
    profile: 'agent-a',
    last_active: 1500 - index
  }))
  const remotePinned = [
    {
      id: 'remote-pinned-1',
      connection_id: 'remote-b',
      profile: 'agent-a',
      last_active: 1000,
      pinned: true
    }
  ]
  const merged = [...localRows, ...remoteUnpinned, ...remotePinned]

  const result = composeUnifiedSessionResponse(
    { sessions: localRows, total: 50, profile_totals: { default: 50 } },
    merged,
    0,
    50,
    61,
    { default: 50, 'agent-a': 11 },
    [],
    { perConnectionWindow: true }
  ) as { sessions: Array<{ id: string; connection_id?: string; profile?: string }> }

  const remoteAgentRows = result.sessions.filter(
    row => row.connection_id === 'remote-b' && row.profile === 'agent-a'
  )

  assert.equal(
    result.sessions.filter(row => !row.connection_id).length,
    50,
    'local keeps its full 50-row window'
  )
  assert.equal(
    remoteAgentRows.length,
    11,
    'remote-only profile keeps all 10 unpinned chats + 1 pinned chat instead of starving behind local'
  )
})

test('mergePerConnectionSessionWindow caps each connection independently and preserves pinned backfill', () => {
  const rows = [
    ...Array.from({ length: 5 }, (_, index) => ({
      id: `local-${index}`,
      connection_id: 'local',
      profile: 'default',
      last_active: 2000 - index,
      pinned: index === 4
    })),
    ...Array.from({ length: 5 }, (_, index) => ({
      id: `remote-${index}`,
      connection_id: 'remote-b',
      profile: 'agent-a',
      last_active: 1500 - index,
      pinned: index === 4
    }))
  ]

  const result = mergePerConnectionSessionWindow(rows, 3) as Array<{ id: string; connection_id: string }>

  assert.deepEqual(
    result.filter(row => row.connection_id === 'local').map(row => row.id),
    ['local-0', 'local-1', 'local-2', 'local-4']
  )
  assert.deepEqual(
    result.filter(row => row.connection_id === 'remote-b').map(row => row.id),
    ['remote-0', 'remote-1', 'remote-2', 'remote-4']
  )
})

test('tagPrimarySessionRows stamps primary connection_id onto primary aggregate errors when pinned to a remote gateway', () => {
  const payload = {
    errors: [{ error: 'database is locked', profile: 'laptop' }],
    sessions: [{ id: 'local-1', profile: 'laptop' }]
  }

  tagPrimarySessionRows(payload, 'local', 'office')

  assert.equal((payload.sessions[0] as { connection_id?: string }).connection_id, 'local')
  assert.equal((payload.errors[0] as { connection_id?: string }).connection_id, 'local')
})
