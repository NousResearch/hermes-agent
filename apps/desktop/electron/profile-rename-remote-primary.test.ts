import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import {
  type ConnectionRegistry,
  type RegistryConnection,
  reuseMatchingPrimaryRemoteBackend,
  reuseMatchingPrimarySshBackend
} from './connection-registry'
import { createDesktopProfilePreferences } from './desktop-profile'
import { primaryBootRequest } from './primary-boot-join'
import { PrimaryProfilePin } from './primary-profile-pin'
import { servedStartupProfile } from './primary-remote-startup'
import { ProfileDeletionGate } from './profile-delete-routing'
import { dispatchConnectionScopedProfileRename } from './profile-rename-routing'

const RENAME = {
  body: { new_name: 'analyst' },
  connectionId: 'studio',
  method: 'PATCH',
  path: '/api/profiles/worker',
  profile: 'worker'
}

/** Desktop started on `worker`, served by its main machine Studio. The registry reuse, boot key, pin, gate and
 *  preferences are the real ones; only the connection and the gateway's PATCH are stood in. */
function startedOnRemoteAgent(kind: 'cloud' | 'remote' | 'ssh') {
  const root = mkdtempSync(path.join(os.tmpdir(), 'hermes-remote-primary-rename-'))
  const preferences = createDesktopProfilePreferences(path.join(root, 'active-profile.json'))
  const gate = new ProfileDeletionGate()
  const pin = new PrimaryProfilePin()
  const dialed: string[] = []
  const moved: string[] = []
  let studio = ['default', 'worker']

  // This device has a `worker` of its own, last used here.
  preferences.remember('worker')
  pin.pin('worker')

  const source: RegistryConnection =
    kind === 'ssh'
      ? { host: 'studio', id: 'studio', kind, label: 'Studio' }
      : { authMode: 'token', id: 'studio', kind, label: 'Studio', url: 'https://studio.example' }

  const registry: ConnectionRegistry = {
    connections: [{ id: 'local', kind: 'local', label: 'This device' }, source],
    lastUsed: 'studio',
    launchMode: 'primary',
    primary: 'studio',
    version: 2
  }

  const live = {
    authMode: 'token' as const,
    baseUrl: 'https://studio.example',
    connectionId: 'studio',
    mode: 'remote' as const,
    remoteKind: kind === 'remote' ? ('url' as const) : kind,
    ...(kind === 'ssh' ? { ssh: { effectiveConfigFingerprint: 'studio' } } : {})
  }

  const ensureBackend = async (profile: null | string | undefined) => {
    const { key } = primaryBootRequest(profile, pin.resolve(preferences.readActive))
    gate.assertCanStart(key)
    dialed.push(key)

    return live
  }

  const dial = async (profile: null | string) => {
    const route = { connectionId: 'studio', profile, registry, source }

    const connection =
      (await reuseMatchingPrimarySshBackend({
        ...route,
        effectiveFingerprint: async () => 'studio',
        ensurePrimary: () => ensureBackend(profile)
      })) ?? (await reuseMatchingPrimaryRemoteBackend({ ...route, ensurePrimary: ensureBackend }))

    assert.equal(connection?.baseUrl, live.baseUrl, 'the rename must stay on the same connection')

    return connection
  }

  const rename = (send: () => Promise<void>) =>
    dispatchConnectionScopedProfileRename(RENAME, {
      acquire: profile => gate.acquire(profile),
      afterResponse: () => preferences.afterProfileRequest('studio', RENAME, { ok: true }, 'remote'),
      connectionKind: () => kind,
      dispatch: async (routeProfile, { thisDeviceOnly }) => {
        assert.equal(thisDeviceOnly, false)
        await dial(routeProfile)
        await send()
        studio = ['analyst', 'default']
      },
      followRemotePrimary: (connectionId, profile) => {
        preferences.rememberConnectionProfile(connectionId, profile)
        pin.pin(profile)
      },
      isRemotePrimary: async (connectionId, profile) => connectionId === registry.primary && pin.booted === profile,
      isValidProfileName: profile => /^[a-z]+$/.test(profile),
      logRollbackError: error => assert.fail(String(error)),
      moveWindows: (connectionId, { newName }) => moved.push(`${connectionId}::${newName}`),
      prepareLocal: () => assert.fail('a remote rename must not touch the local agent of that name'),
      teardownConnection: async () => {}
    })

  return {
    active: () => preferences.readActive(),
    cleanup: () => rmSync(root, { force: true, recursive: true }),
    dialed,
    gate,
    moved,
    pin,
    /** The agent the next launch opens on Studio. */
    nextLaunch: () => {
      const active = preferences.readActive() ?? 'default'
      const profiles = studio.map(name => ({ name }))

      return servedStartupProfile(active, preferences.connectionProfile('studio'), profiles) ?? active
    },
    rename,
    saved: () => readFileSync(path.join(root, 'active-profile.json'), 'utf8')
  }
}

test.each(['ssh', 'remote', 'cloud'] as const)(
  'the agent Desktop started on is renamed on a %s main machine, and the app follows it',
  async kind => {
    const app = startedOnRemoteAgent(kind)

    try {
      await app.rename(async () => {})
      assert.deepEqual(app.dialed, ['default'])
      assert.equal(app.pin.booted, 'analyst')
      assert.deepEqual(app.moved, ['studio::analyst'])
      assert.equal(app.nextLaunch(), 'analyst')
      assert.equal(app.active(), 'worker', 'the local agent of the same name keeps its place')
      assert.equal(app.gate.blocks('worker'), false)
    } finally {
      app.cleanup()
    }
  }
)

test.each(['ssh', 'remote', 'cloud'] as const)('a refused rename on a %s main machine changes nothing', async kind => {
  const app = startedOnRemoteAgent(kind)
  const before = app.saved()
  const refused = new Error('name taken')

  try {
    await assert.rejects(
      app.rename(async () => {
        throw refused
      }),
      error => error === refused
    )
    assert.equal(app.pin.booted, 'worker')
    assert.deepEqual(app.moved, [])
    assert.equal(app.nextLaunch(), 'worker')
    assert.equal(app.saved(), before)
    assert.equal(app.gate.blocks('worker'), false)
  } finally {
    app.cleanup()
  }
})
