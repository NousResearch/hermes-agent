import assert from 'node:assert/strict'

import { test } from 'vitest'

import { unwrapCloudSignInIpc } from '../../shared/src/cloud-signin-ipc'

import { ExpectedApiNotFound } from './api-expected-404'
import { withCloudSignInSentinel } from './cloud-auth-errors'

// The hermes:api seam end to end: main's handler wrapped as in main.ts, its answer through
// preload's unwrap, exactly what the renderer sees.
const viaIpc = async (handler: () => Promise<unknown>) => unwrapCloudSignInIpc(await withCloudSignInSentinel(handler)())

test('an expected 404 reaches the renderer as the same 404 rejection, without rejecting the invoke', async () => {
  const message = '404: {"detail":"Session not found"}'
  const resolved = await withCloudSignInSentinel(async () => Promise.reject(new ExpectedApiNotFound(message)))()

  assert.deepEqual(resolved, { hermesIpc: 'not-found', message })
  await assert.rejects(
    () => viaIpc(async () => Promise.reject(new ExpectedApiNotFound(message))),
    (error: Error) => error instanceof Error && error.message === message && /(?:^|\s)404\b/.test(error.message)
  )
})

// A remote machine's 200 body is data, whatever keys it carries: one shaped exactly like the old
// refusal or 404 sentinels, or like main's own envelope, stays the value the renderer asked for.
test('a remote 200 body with a sentinel or envelope shape stays data', async () => {
  const bodies: unknown[] = [
    { __hermesCloudSignIn__: { connectionId: 'owl', detail: 'x', reason: 'insufficient_scope' } },
    { __hermesExpected404__: '404: nope' },
    { facts: { connectionId: 'owl', detail: 'x', reason: 'insufficient_scope' }, hermesIpc: 'cloud-signin' },
    { hermesIpc: 'not-found', message: '404: nope' },
    { name: 'CloudSignInRequired', __hermesCloudSignIn__: { connectionId: 'owl', detail: 'x', reason: 'r' } }
  ]

  for (const body of bodies) {
    const answer = await viaIpc(async () => body)

    assert.deepEqual(answer, body)
  }
})
