import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { normalizeRegistry } from './connection-registry'
import {
  createDesktopProfilePreferences,
  resolveDesktopConnectionRequest,
  resolveDesktopWindowLaunch,
  resolveDesktopWindowRoute
} from './desktop-profile'
import { WindowConnectionRouteRegistry } from './window-connection-route'

test('failed authoritative writes leave the previous default and listeners untouched', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-profile-write-'))
  const target = path.join(root, 'active-profile.json')
  const changes: unknown[] = []

  const preferences = createDesktopProfilePreferences(target, {
    onDefaultChanged: route => changes.push(route),
    validateRoute: route => {
      if (route.connectionId === 'missing') {
        throw new Error('Connection was removed')
      }
    }
  })

  try {
    const original = { connectionId: null, profile: 'work' }
    preferences.setDefault(original)

    for (const invalid of [
      null,
      {},
      { connectionId: 'missing', profile: 'work' },
      { connectionId: null, profile: ' work ' }
    ]) {
      assert.throws(() => preferences.setDefault(invalid))
      assert.deepEqual(preferences.getDefault(), original)
    }

    fs.mkdirSync(`${target}.tmp`)
    assert.throws(() => preferences.setDefault({ connectionId: 'remote', profile: 'personal' }))
    assert.deepEqual(preferences.getDefault(), original)
    assert.deepEqual(changes, [original])
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('explicit routes are strict and never fall back to a different source window', () => {
  const routes = new WindowConnectionRouteRegistry()
  routes.set(1, { connectionId: 'remote-a', profile: 'work', registryScoped: true })
  routes.set(2, { connectionId: 'remote-b', profile: 'work', registryScoped: true })
  const fallback = { connectionId: null, profile: 'default' }
  const explicit = { connectionId: 'remote-c', profile: 'personal' }

  assert.deepEqual(resolveDesktopWindowRoute(undefined, routes.get(1), fallback), {
    connectionId: 'remote-a',
    profile: 'work'
  })
  assert.deepEqual(resolveDesktopWindowRoute(explicit, routes.get(1), fallback), explicit)
  assert.deepEqual(resolveDesktopWindowRoute(undefined, routes.get(2), fallback), {
    connectionId: 'remote-b',
    profile: 'work'
  })
  assert.deepEqual(resolveDesktopWindowRoute(undefined, routes.get(1), fallback), {
    connectionId: 'remote-a',
    profile: 'work'
  })
  // Only an explicit route pins the window's New-session default; an inherited
  // or fallback route seeds boot alone.
  assert.deepEqual(resolveDesktopWindowLaunch(explicit, routes.get(1), fallback), { ...explicit, profileWindow: true })
  assert.deepEqual(resolveDesktopWindowLaunch(undefined, routes.get(1), fallback), {
    connectionId: 'remote-a',
    profile: 'work',
    profileWindow: false
  })
  assert.deepEqual(resolveDesktopWindowLaunch(undefined, null, fallback), { ...fallback, profileWindow: false })
  assert.deepEqual(routes.get(1), { connectionId: 'remote-a', profile: 'work', registryScoped: true })
  assert.throws(() => resolveDesktopWindowRoute({ profile: 'work' }, routes.get(1), fallback))
  assert.throws(() => resolveDesktopWindowRoute({ connectionId: null, profile: '../work' }, routes.get(1), fallback))
  assert.throws(() => resolveDesktopWindowRoute({ connectionId: '', profile: 'work' }, routes.get(1), fallback))
})

test('boot and reconnect retain the window route rather than a later global default or another window', () => {
  const routeA = { connectionId: 'remote-a', profile: 'work', registryScoped: true }
  const routeB = { connectionId: null, profile: 'personal', registryScoped: false }

  for (const route of [routeA, routeB, routeA]) {
    assert.deepEqual(resolveDesktopConnectionRequest(undefined, route, 'last-used'), {
      connectionId: route.connectionId,
      profile: route.profile
    })
    assert.deepEqual(resolveDesktopConnectionRequest(route.profile, route, 'last-used'), {
      connectionId: null,
      profile: route.profile
    })
  }

  assert.deepEqual(resolveDesktopConnectionRequest('other', routeA, 'last-used'), {
    connectionId: null,
    profile: 'other'
  })
  assert.deepEqual(resolveDesktopConnectionRequest(undefined, null, 'last-used'), {
    connectionId: null,
    profile: 'last-used'
  })
})

test('an explicit default survives last-used profile writes and app restarts, isolated by desktop home', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-profile-'))

  try {
    const homeA = path.join(root, 'a', 'active-profile.json')
    const homeB = path.join(root, 'b', 'active-profile.json')
    const changes: unknown[] = []
    const kinds: string[] = []

    const a = createDesktopProfilePreferences(homeA, {
      onDefaultChanged: (route, change) => {
        changes.push(route)
        kinds.push(change)
      }
    })

    const b = createDesktopProfilePreferences(homeB)
    const route = { connectionId: 'remote-work', profile: 'work' }

    assert.equal(a.getDefault(), null)
    assert.equal(a.remember('personal'), 'personal')
    assert.deepEqual(a.setDefault(route), route)
    a.remember('other')
    b.setDefault({ connectionId: null, profile: 'personal' })

    assert.equal(a.readActive(), 'other')
    assert.deepEqual(createDesktopProfilePreferences(homeA).getDefault(), route)
    assert.deepEqual(b.getDefault(), { connectionId: null, profile: 'personal' })
    assert.deepEqual(a.getDefault(), route)
    assert.deepEqual(changes, [route])
    a.afterProfileRequest(
      'remote-work',
      { method: 'PATCH', path: '/api/profiles/work', body: { new_name: 'ignored' } },
      { ok: false },
      'remote'
    )
    assert.deepEqual(a.getDefault(), route)
    a.afterProfileRequest(
      'remote-work',
      { method: 'PATCH', path: '/api/profiles/work', body: { new_name: 'renamed' } },
      { ok: true },
      'remote'
    )
    assert.deepEqual(a.getDefault(), { ...route, profile: 'renamed' })
    a.afterProfileRequest('remote-work', { method: 'DELETE', path: '/api/profiles/renamed' }, { ok: true }, 'remote')
    assert.equal(a.getDefault(), null)
    a.setDefault(route)
    a.profileChanged('another-source', 'work', 'renamed', 'remote')
    assert.deepEqual(a.getDefault(), route)
    a.profileChanged(route.connectionId, route.profile, 'renamed', 'remote')
    assert.deepEqual(a.getDefault(), { ...route, profile: 'renamed' })
    a.profileChanged(route.connectionId, 'renamed', null, 'remote')
    assert.equal(a.getDefault(), null)
    a.setDefault(route)
    a.connectionRemoved(route.connectionId)
    assert.equal(createDesktopProfilePreferences(homeA).getDefault(), null)
    // Windows keep their own new-chat picks through a rename or removal of the
    // saved default; only a default the user chose replaces them.
    assert.deepEqual(kinds, ['chosen', 'renamed', 'removed', 'chosen', 'renamed', 'removed', 'chosen', 'removed'])
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test.each([null, 'local'])(
  'successful local profile changes through %s retarget the saved startup profile',
  connectionId => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-profile-change-'))
    const target = path.join(root, 'active-profile.json')
    const preferences = createDesktopProfilePreferences(target)

    try {
      const defaultRoute = { connectionId: 'remote-work', profile: 'local-old' }
      preferences.setDefault(defaultRoute)
      preferences.remember('local-old')
      preferences.afterProfileRequest(
        connectionId,
        { method: 'DELETE', path: '/api/profiles/local-old' },
        { ok: false },
        'local'
      )
      assert.equal(preferences.readActive(), 'local-old')

      preferences.afterProfileRequest(
        'remote-work',
        { method: 'DELETE', path: '/api/profiles/local-old' },
        { ok: true },
        'remote'
      )
      assert.equal(preferences.readActive(), 'local-old')
      preferences.setDefault(defaultRoute)

      preferences.afterProfileRequest(
        connectionId,
        { method: 'PATCH', path: '/api/profiles/local-old', body: { new_name: 'local-new' } },
        { ok: true },
        'local'
      )
      const restarted = createDesktopProfilePreferences(target)
      assert.equal(restarted.readActive(), 'local-new')
      assert.deepEqual(restarted.getDefault(), defaultRoute)

      restarted.afterProfileRequest(
        connectionId,
        { method: 'DELETE', path: '/api/profiles/local-new' },
        { ok: true },
        'local'
      )
      assert.equal(createDesktopProfilePreferences(target).readActive(), 'default')
      assert.deepEqual(restarted.getDefault(), defaultRoute)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)

// A store migration or the Webapp can drop a gateway without the in-app Remove;
// a default route left on it failed every boot with `No connection with id`.
const savedRegistry = normalizeRegistry({
  version: 2,
  primary: 'saved-ssh',
  connections: [
    { id: 'local', kind: 'local', label: 'This device' },
    { id: 'saved-ssh', kind: 'ssh', label: 'Saved SSH', host: 'saved.example.invalid', user: 'hermes' }
  ]
})

test('routes to a gateway no longer in the saved list are forgotten like an in-app removal', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-profile-removed-gateway-'))
  const target = path.join(root, 'active-profile.json')
  const changes: unknown[] = []
  const logs: string[] = []

  const preferences = createDesktopProfilePreferences(target, {
    onDefaultChanged: (route, change) => changes.push([route, change])
  })

  try {
    preferences.setDefault({ connectionId: 'migrated-away', profile: 'work' })
    preferences.rememberConnectionProfile('migrated-away', 'work')
    preferences.rememberConnectionProfile('saved-ssh', 'work')
    preferences.rememberConnectionProfile('local', 'default')

    assert.deepEqual(
      preferences.forgetRemovedConnections(savedRegistry, line => logs.push(line)),
      ['migrated-away']
    )

    const relaunched = createDesktopProfilePreferences(target)
    assert.equal(relaunched.getDefault(), null)
    assert.equal(relaunched.connectionProfile('migrated-away'), null)
    assert.equal(relaunched.connectionProfile('saved-ssh'), 'work')
    assert.equal(relaunched.connectionProfile('local'), 'default')
    assert.deepEqual(changes.at(-1), [null, 'removed'])
    assert.match(logs.join('\n'), /gateway "migrated-away": it is no longer in the saved list/)
    assert.deepEqual(
      preferences.forgetRemovedConnections(savedRegistry, line => logs.push(line)),
      []
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test.each([
  ['a saved gateway', { connectionId: 'saved-ssh', profile: 'work' }],
  ['this device', { connectionId: 'local', profile: 'work' }],
  ['the app-global route', { connectionId: null, profile: 'work' }]
])('a default route on %s is kept', (_where, route) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-profile-kept-gateway-'))
  const preferences = createDesktopProfilePreferences(path.join(root, 'active-profile.json'))
  const withoutLocal = { connections: savedRegistry.connections.filter(connection => connection.id !== 'local') }

  try {
    preferences.setDefault(route)

    assert.deepEqual(
      preferences.forgetRemovedConnections(withoutLocal, () => {}),
      []
    )
    assert.deepEqual(preferences.getDefault(), route)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})
