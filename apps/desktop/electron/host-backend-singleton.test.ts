// Multiplex-only invariants for the Desktop backend pool: one host backend
// serves every profile, and the local pooled-spawn path is unreachable.
import assert from 'node:assert/strict'

import { test } from 'vitest'

import { resolveProfileBackendRoute, unscopableMutatingRequest } from './connection-config'
import {
  assertNoSecondLocalBackend,
  passiveSiblingOrRefuse,
  SecondLocalBackendError,
  sharesHostBackend
} from './host-backend-singleton'

const LOCAL = { globalRemote: false, primaryProfile: 'default', profileRemoteOverride: false }

test('two local profiles connecting concurrently produce ZERO additional backends, each bound to its own profile', () => {
  // The routing decision is the whole spawn decision: `ensureBackend` spawns a
  // pooled child if and only if the route says `pool`. Resolve both profiles
  // the way two concurrent renderer dials would.
  const routes = ['worker', 'venture'].map(profile => resolveProfileBackendRoute(profile, LOCAL))

  assert.deepEqual(
    routes.filter(route => route.backend === 'pool'),
    [],
    'a local profile must never resolve to a pooled backend of its own'
  )

  // Both land on the SAME backend and still carry distinct wire identities, so
  // each connection's turns bind to its own home (`session.create {profile}` ->
  // `profile_home`; sessionless RPCs take the explicit `profile` argument).
  assert.deepEqual(
    routes.map(route => [route.backend, route.descriptorProfile, route.scopePath]),
    [
      ['primary', 'worker', true],
      ['primary', 'venture', true]
    ]
  )
})

test('the local pool spawn path is unreachable, and the escape hatches still reach it', () => {
  assert.throws(() => assertNoSecondLocalBackend('worker', { isolated: false }), SecondLocalBackendError)

  // HERMES_DESKTOP_ISOLATED_BACKEND=1: a private backend for this app.
  assert.equal(sharesHostBackend({ isolated: true }), false)
  assertNoSecondLocalBackend('worker', { isolated: true })
  assert.equal(resolveProfileBackendRoute('worker', { ...LOCAL, isolatedBackend: true }).backend, 'pool')

  // A remote/SSH backend is a DIFFERENT host: out of scope for the singleton,
  // and its pooled descriptor never meant a local child anyway.
  assert.equal(sharesHostBackend({ profileRemoteOverride: true }), false)
  assert.equal(sharesHostBackend({ primaryRemoteActive: true }), false)
  assertNoSecondLocalBackend('worker', { profileRemoteOverride: true })
  assert.equal(resolveProfileBackendRoute('worker', { ...LOCAL, profileRemoteOverride: true }).backend, 'pool')

  // A mutating request the server cannot profile-scope is the third way
  // through: the pooled backend's HERMES_HOME is its only scope, so the guard
  // must let that spawn happen instead of refusing a legitimate route.
  assert.equal(sharesHostBackend({ unscopableRequest: true }), false)
  assertNoSecondLocalBackend('worker', { unscopableRequest: true })
})

test('the spawn guard and the router agree on which requests keep a backend', () => {
  // The guard is a backstop, not a second opinion: every request the router
  // sends to the pool must be one the guard admits, or the destructive write
  // fails with SecondLocalBackendError instead of reaching the right home.
  const cases: Array<[string, string]> = [
    ['POST', '/api/files/upload'],
    ['DELETE', '/api/files/managed'],
    ['POST', '/api/skills'],
    ['POST', '/api/memory/reset'],
    ['GET', '/api/config'],
    ['PATCH', '/api/sessions/session-1']
  ]

  for (const [requestMethod, requestPath] of cases) {
    const opts = { ...LOCAL, requestMethod, requestPath }
    const pooled = resolveProfileBackendRoute('worker', opts).backend === 'pool'

    assert.equal(
      sharesHostBackend({ unscopableRequest: unscopableMutatingRequest(opts) }),
      !pooled,
      `${requestMethod} ${requestPath}: guard and router disagree`
    )
  }
})

// A passive read (a lookup that must start nothing) of one agent on a saved machine. The pool is keyed
// by machine and agent, so without the sibling rule a machine warm for `default` refuses every other agent.
const warm = (descriptor: object) => ({ connectionPromise: Promise.resolve(descriptor) })
const STUDIO = 'conn:studio::'

test('a passive read of an unopened agent rides the warm connection of the same URL or Cloud machine', async () => {
  const pool = new Map([
    ['conn:studio::default', warm({ baseUrl: 'http://studio', profile: 'default', sharedRemote: true })]
  ])

  assert.deepEqual(await passiveSiblingOrRefuse(pool, STUDIO, 'research', 'conn:studio::research'), {
    baseUrl: 'http://studio',
    profile: 'research',
    sharedRemote: true
  })
})

test('the agent list of a machine warm only for a named agent is answered too', async () => {
  const pool = new Map([
    ['conn:studio::research', warm({ baseUrl: 'http://studio', profile: 'research', sharedRemote: true })]
  ])

  assert.equal((await passiveSiblingOrRefuse(pool, STUDIO, 'default', 'conn:studio::default')).profile, 'default')
})

test('a passive read still starts nothing: no warm connection of that machine, no answer', async () => {
  const pool = new Map<string, { connectionPromise: null | Promise<unknown> }>([
    // Another machine, a dial that has not been made, and one that failed.
    ['conn:attic::default', warm({ baseUrl: 'http://attic', sharedRemote: true })],
    ['conn:studio::default', { connectionPromise: null }],
    ['conn:studio::ops', { connectionPromise: Promise.reject(new Error('dial failed')) }]
  ])

  await assert.rejects(
    passiveSiblingOrRefuse(pool, STUDIO, 'research', 'conn:studio::research'),
    /Passive read: no warm backend for "conn:studio::research"/
  )
})

test('an SSH connection is not shared: each agent owns its tunnel', async () => {
  const pool = new Map([
    ['conn:studio::default', warm({ baseUrl: 'http://127.0.0.1:9', mode: 'ssh', profile: 'default' })]
  ])

  await assert.rejects(passiveSiblingOrRefuse(pool, STUDIO, 'research', 'conn:studio::research'), /Passive read/)
})

// A dial that is still running is not a warm connection: a passive read neither waits for it nor uses it.
const stillDialing = () => ({ connectionPromise: new Promise<unknown>(() => undefined) })
const STALLED = Symbol('stalled')

const settled = <T>(read: Promise<T>) =>
  Promise.race([
    read.catch((error: Error) => error),
    new Promise<typeof STALLED>(done => setTimeout(() => done(STALLED), 50))
  ])

test('a passive read skips an agent still dialing and uses the warm connection behind it', async () => {
  const pool = new Map<string, { connectionPromise: null | Promise<unknown> }>([
    ['conn:studio::ops', stillDialing()],
    ['conn:studio::default', warm({ baseUrl: 'http://studio', profile: 'default', sharedRemote: true })]
  ])

  assert.deepEqual(await settled(passiveSiblingOrRefuse(pool, STUDIO, 'research', 'conn:studio::research')), {
    baseUrl: 'http://studio',
    profile: 'research',
    sharedRemote: true
  })
})

test('a machine whose only connection is still dialing is refused at once', async () => {
  const pool = new Map([['conn:studio::ops', stillDialing()]])
  const outcome = await settled(passiveSiblingOrRefuse(pool, STUDIO, 'research', 'conn:studio::research'))

  assert.ok(outcome instanceof Error, 'refused, not left waiting on the dial')
  assert.match(outcome.message, /Passive read: no warm backend/)
})
