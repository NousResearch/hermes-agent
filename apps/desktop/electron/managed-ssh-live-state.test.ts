import assert from 'node:assert/strict'

import { test } from 'vitest'

import { managedSshUpdateBlockers } from './managed-ssh-live-state'

test('reports the live blocker per SSH connection, and only for that connection', () => {
  const blockers = managedSshUpdateBlockers(
    [
      { id: 'mac', kind: 'ssh' },
      { id: 'linux', kind: 'ssh' },
      { id: 'slate', kind: 'ssh' },
      { id: 'homelab', kind: 'remote' },
      { id: 'local', kind: 'local' }
    ],
    [
      ['conn:mac::default', { gateway: {}, registryConnectionId: 'mac', remotePlatform: 'Darwin' }],
      ['conn:mac::work', { gateway: {}, registryConnectionId: 'mac', remotePlatform: 'Linux' }],
      ['conn:linux::default', { registryConnectionId: 'linux', remotePlatform: 'Linux' }],
      ['conn:slate::default', { registryConnectionId: 'slate', remotePlatform: 'Darwin' }],
      ['conn:homelab::default', { gateway: {}, registryConnectionId: 'homelab', remotePlatform: 'Darwin' }],
      ['conn:local::default', { registryConnectionId: 'local', remotePlatform: 'Darwin' }]
    ]
  )

  assert.equal(blockers.mac?.reason, 'remote-gateway-attached')
  assert.match(blockers.mac?.message || '', /gateway running on the remote \(default, work\)/)
  assert.equal(blockers.slate?.reason, 'darwin-drain-unsupported')
  assert.equal(blockers.linux, undefined)
  assert.equal(blockers.homelab, undefined, 'a URL remote is not a Desktop-managed SSH update')
  assert.equal(blockers.local, undefined)
})
