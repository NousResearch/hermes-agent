import assert from 'node:assert/strict'

import { test } from 'vitest'

import { buildAgentRoster } from './connection-registry'

test('roster: an agent only one connection lists joins its backend\'s other agents (#169316)', () => {
  const lan = { id: 'lan', kind: 'ssh' as const, label: 'LAN', host: 'box' }
  const web = { id: 'web', kind: 'remote' as const, label: 'Web', url: 'https://box.example' }
  const grok = { display_name: 'Grok' }

  // `grok` was created after the ssh inventory was cached.
  const roster = buildAgentRoster(
    [
      { connection: web, profiles: ['default', 'grok'], profileMetadata: { grok }, installId: 'aaa' },
      { connection: lan, profiles: ['default'], installId: 'aaa' }
    ],
    { primaryConnectionId: 'local' }
  )

  assert.deepEqual(
    roster.map(agent => [agent.connectionId, agent.profile, agent.handle]),
    [
      ['lan', 'default', 'default'],
      ['lan', 'grok', 'grok']
    ]
  )
  assert.deepEqual(roster[1].profileMetadata, grok)
})
