import assert from 'node:assert/strict'

import { test } from 'vitest'

import { backendScopePrefix, LOCAL_CONNECTION_ID, resolveRegistryLocalRoute } from './connection-registry'

// A Cloud primary on another profile with a remote override saved for `default`: the Nous auth host
// (the local gateway minting the Cloud pass) must still be this machine, never delegated to the
// primary's route, which is the Cloud boot waiting on that very pass.
test('the Nous auth host is this machine even under a remote override or a remote primary', () => {
  const forced = { delegate: false, poolKey: `${backendScopePrefix(LOCAL_CONNECTION_ID)}default` }

  assert.deepEqual(resolveRegistryLocalRoute('default', { authHost: true, profileRemoteOverride: true }), forced)
  assert.deepEqual(resolveRegistryLocalRoute('default', { authHost: true, globalRemote: true }), forced)
  // With no override and a local route it stays the ordinary delegate.
  assert.deepEqual(resolveRegistryLocalRoute('default', { authHost: true }), { delegate: true, poolKey: 'default' })
})
