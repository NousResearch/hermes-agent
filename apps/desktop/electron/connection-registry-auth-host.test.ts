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

// The Cloud Nous sign-in (its provider reads, start and polls) must land on the same login the pass
// mint reads: with a remote override for `default`, an ordinary `local`/`default` call follows the
// override, so the sign-in asks for the auth host and gets this machine's default.
test("the Cloud sign-in's requests reach the auth host the pass mint reads, not a remote override", async () => {
  const { nousAuthHostRequest } = await import('./nous-auth-host')
  const route = (request: object, connectionId: string) =>
    resolveRegistryLocalRoute('default', {
      authHost: nousAuthHostRequest(request, connectionId),
      profileRemoteOverride: true
    })

  const forced = { delegate: false, poolKey: `${backendScopePrefix(LOCAL_CONNECTION_ID)}default` }
  const signIn = {
    authHost: true,
    connectionId: LOCAL_CONNECTION_ID,
    path: '/api/providers/oauth/nous/start',
    profile: 'default'
  }

  assert.deepEqual(route(signIn, LOCAL_CONNECTION_ID), forced)
  // Everything else under the override keeps following it.
  assert.deepEqual(route({ ...signIn, authHost: undefined }, LOCAL_CONNECTION_ID), {
    delegate: true,
    poolKey: 'default'
  })
  assert.equal(nousAuthHostRequest({ ...signIn, profile: 'work' }, LOCAL_CONNECTION_ID), false)
  assert.equal(nousAuthHostRequest(signIn, 'night-owl'), false)
})
