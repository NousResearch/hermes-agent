import assert from 'node:assert/strict'

import { test } from 'vitest'

import { resolveDesktopConnectionRequest } from './desktop-profile'
import {
  appliedPrimaryWindowRoute,
  moveRenamedWindows,
  normalizeWindowConnectionRoute,
  registrySshPoolScopeByConnectionId,
  registrySshScopeForWindowRoute,
  renamedWindowRoute,
  WindowConnectionRouteRegistry
} from './window-connection-route'

test('keeps legacy/profile-only routes distinct from registry identities', () => {
  assert.deepEqual(normalizeWindowConnectionRoute({ profile: 'work' }), {
    connectionId: null,
    profile: 'work',
    registryScoped: false
  })
})

test('preserves a registry connection when no profile is selected', () => {
  assert.deepEqual(
    normalizeWindowConnectionRoute({
      connectionId: 'source-b',
      registryScoped: true
    }),
    {
      connectionId: 'source-b',
      profile: undefined,
      registryScoped: true
    }
  )
})

test('invalid publications clear only the sender route', () => {
  const routes = new WindowConnectionRouteRegistry()

  routes.set(11, { connectionId: 'source-a', profile: 'default', registryScoped: true })
  routes.set(22, { connectionId: 'source-b', profile: 'worker', registryScoped: true })

  routes.set(11, null)

  assert.equal(routes.get(11), null)
  assert.equal(routes.get(22)?.connectionId, 'source-b')
})

test('routes a non-primary SSH connection independently from another window', () => {
  const registry = {
    primary: 'source-a',
    connections: [
      { id: 'source-a', kind: 'ssh' },
      { id: 'source-b', kind: 'ssh' },
      { id: 'source-c', kind: 'remote' }
    ]
  } as never

  const routes = new WindowConnectionRouteRegistry()

  routes.set(11, {
    connectionId: 'source-b',
    profile: 'worker',
    registryScoped: true
  })
  routes.set(22, {
    connectionId: 'source-c',
    profile: 'default',
    registryScoped: true
  })

  assert.equal(registrySshScopeForWindowRoute(routes.get(11), registry), 'conn:source-b::worker')
  assert.equal(registrySshScopeForWindowRoute(routes.get(22), registry), null)
})

test('uses the canonical default profile scope when a registry SSH route has no profile', () => {
  const registry = {
    primary: 'source-a',
    connections: [
      { id: 'source-a', kind: 'ssh' },
      { id: 'source-b', kind: 'ssh' }
    ]
  } as never

  assert.equal(
    registrySshScopeForWindowRoute(
      {
        connectionId: 'source-b',
        profile: undefined,
        registryScoped: true
      },
      registry
    ),
    'conn:source-b::default'
  )
})

test('recovers the bootstrap pool key a registry SSH tunnel was published under', () => {
  const pool = new Map<string, any>([['', { registryConnectionId: 'source-b', ssh: { alive: true } }]])

  assert.equal(registrySshPoolScopeByConnectionId(pool, 'source-b'), '')
})

test('does not match another connection, an unlabelled entry, or a torn-down tunnel', () => {
  const pool = new Map<string, any>([
    ['research', { registryConnectionId: 'source-a', ssh: { alive: true } }],
    ['', { registryConnectionId: '', ssh: { alive: true } }],
    ['worker', { registryConnectionId: 'source-b' }]
  ])

  assert.equal(registrySshPoolScopeByConnectionId(pool, 'source-b'), null)
  assert.equal(registrySshPoolScopeByConnectionId(pool, 'source-c'), null)
})

test('a primary apply re-points the window route so its re-dial leaves the gateway it just left', () => {
  // #92352: the window was on a registered remote (registry-scoped) and the
  // user applied This device. Its recorded route still names the remote, and
  // the apply re-dial is profile-less, so main answered it from that record and
  // the renderer kept dialing the gateway it had just left.
  const stale = { connectionId: 'macmini', profile: 'default', registryScoped: true }

  const registry = {
    primary: 'local',
    connections: [
      { id: 'local', kind: 'local' },
      { id: 'macmini', kind: 'remote' }
    ]
  } as never

  assert.deepEqual(resolveDesktopConnectionRequest(undefined, stale, 'default'), {
    connectionId: 'macmini',
    profile: 'default'
  })

  const applied = appliedPrimaryWindowRoute(registry, stale.profile)

  assert.deepEqual(applied, { connectionId: null, profile: 'default', registryScoped: false })
  // The same profile-less re-dial now resolves to the freshly applied primary
  // instead of the source it left.
  assert.deepEqual(resolveDesktopConnectionRequest(undefined, applied, 'default'), {
    connectionId: null,
    profile: 'default'
  })
})

test('a remote apply stays registry-scoped to the applied source and keeps the viewed profile', () => {
  const registry = {
    primary: 'macmini',
    connections: [
      { id: 'local', kind: 'local' },
      { id: 'macmini', kind: 'remote' }
    ]
  } as never

  const applied = appliedPrimaryWindowRoute(registry, 'work')

  assert.deepEqual(applied, { connectionId: 'macmini', profile: 'work', registryScoped: true })
  // A window launched from this route afterwards inherits the applied source.
  assert.deepEqual(resolveDesktopConnectionRequest(undefined, applied, 'default'), {
    connectionId: 'macmini',
    profile: 'work'
  })
})

test('falls back to the canonical profile when the applied window had no route to keep', () => {
  assert.deepEqual(appliedPrimaryWindowRoute({ primary: 'local' } as never, undefined), {
    connectionId: null,
    profile: 'default',
    registryScoped: false
  })
  assert.deepEqual(appliedPrimaryWindowRoute({ primary: '' } as never, '  '), {
    connectionId: null,
    profile: 'default',
    registryScoped: false
  })
})

test('a renamed agent moves the windows on it, and none on another machine or agent', () => {
  const rename = { newName: 'analyst', oldName: 'worker' }
  const on = (connectionId: null | string, profile = 'worker') => ({ connectionId, profile, registryScoped: false })

  assert.equal(renamedWindowRoute(on('local'), 'local', rename, 'local')?.profile, 'analyst')
  assert.equal(renamedWindowRoute(on(null), 'local', rename, 'local')?.profile, 'analyst')
  assert.equal(renamedWindowRoute(on('studio'), 'studio', rename, null)?.profile, 'analyst')
  assert.equal(renamedWindowRoute(on('studio'), 'local', rename, null), null)
  assert.equal(renamedWindowRoute(on(null), 'local', rename, null), null, 'a route without an id is the remote primary')
  assert.equal(renamedWindowRoute(on('local', 'nora'), 'local', rename, 'local'), null)
  assert.equal(renamedWindowRoute(null, 'local', rename, 'local'), null)
})

test('a rename re-points every window on the agent and tells all but the renaming one', () => {
  const run = (connectionId: null | string) => {
    const log: string[] = []
    const routes = new WindowConnectionRouteRegistry()
    routes.set(1, { connectionId: 'local', profile: 'worker' })
    routes.set(2, { profile: 'worker' })
    routes.set(3, { connectionId: 'studio', profile: 'worker' })
    moveRenamedWindows(
      connectionId,
      { newName: 'analyst', oldName: 'worker' },
      {
        reconnectPrimary: () => log.push('reconnect'),
        record: (window, route) => routes.set(window.id, route),
        routes,
        source: { id: 1 },
        unscoped: connectionId === null ? null : 'local',
        windows: [1, 2, 3].map(id => ({ id, send: () => log.push(`told ${id}`) }))
      }
    )

    return { log, profiles: [1, 2, 3].map(id => routes.get(id)?.profile) }
  }

  assert.deepEqual(run('local'), { log: ['told 2', 'told 3'], profiles: ['analyst', 'analyst', 'worker'] })
  assert.deepEqual(run(null), { log: ['reconnect'], profiles: ['worker', 'analyst', 'worker'] })
})
