import { describe, expect, it } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import { resolveProfileBackendRoute } from './connection-config'
import { createPrimaryRemoteChecks } from './global-remote-in-use'
import { createGlobalRemoteSessionRoute } from './global-remote-session-route'
import { ensureRegistryLocalBackend } from './registry-local-backend'

const connections = [
  { id: 'local', kind: 'local', label: 'This device' },
  { id: 'studio', kind: 'remote', label: 'Studio', url: 'http://studio:9119' },
  { id: 'vps', kind: 'ssh', host: 'vps', label: 'Vps' }
] as any

type Primary = { machine: string; mode: 'local' | 'remote'; source?: string }

// A Desktop with one primary attempt, and what its "This device" row then talks to. main.ts wires these same pieces.
function dialling(primary: Primary) {
  const state = createBackendConnectionState<never, Primary>()
  const dial = Promise.withResolvers<Primary>()
  const attempt = state.startAttempt()

  if (primary.mode === 'remote') {
    attempt.onRemote(primary.source ?? '')
  }

  state.setPromise(attempt, dial.promise)

  const saved = { mode: 'local', primary: 'local', profileOverride: false }

  const checks = createPrimaryRemoteChecks({
    envUrl: () => undefined,
    pendingRemote: () => state.getPendingRemote(),
    primaryHasRemoteOverride: () => saved.profileOverride,
    registry: () => ({ connections, primary: saved.primary }),
    running: () => state.getConnection(),
    savedMode: () => saved.mode
  })

  const thisDevice = (profile = 'default') =>
    ensureRegistryLocalBackend(
      {
        assertCanStart: () => undefined,
        backendPool: new Map(),
        delegate: async () => (await state.getPromise()) ?? { machine: 'laptop', mode: 'local' },
        dialForcedLocal: async () => ({ machine: 'laptop', mode: 'local' }),
        globalRemote: checks.thisDeviceApart,
        localProfileExists: name => name === 'default',
        logSpawnFailure: () => undefined,
        newEntry: () => ({ connectionPromise: null }),
        profileRemoteOverride: name => name === 'default' && saved.profileOverride
      },
      profile,
      { passive: false }
    )

  return { ...checks, attempt, dial, saved, state, thisDevice }
}

async function desktop(primary: Primary) {
  const app = dialling(primary)
  app.dial.resolve(primary)
  await app.dial.promise

  return app
}

describe('This device after the primary moved', () => {
  it.each([
    { machine: 'studio', mode: 'remote', source: 'registry' },
    { machine: 'studio', mode: 'remote', source: 'settings' },
    { machine: 'vps', mode: 'remote', source: 'settings' }
  ] as Primary[])('answers from this computer while the app still runs on $machine ($source)', async primary => {
    const { saved, state, thisDevice } = await desktop(primary)

    // Before the move, after it (only the saved choice changed), and once the primary reconnected locally.
    saved.primary = primary.machine
    expect(await thisDevice()).toMatchObject({ machine: 'laptop' })
    saved.primary = 'local'
    expect(await thisDevice()).toMatchObject({ machine: 'laptop' })
    state.invalidate()
    expect(state.getConnection()).toBeNull()
    expect(await thisDevice()).toMatchObject({ machine: 'laptop' })
  })

  it('keeps an agent with a remote of its own on that remote, and a local primary shared', async () => {
    const own = await desktop({ machine: 'studio', mode: 'remote', source: 'profile' })
    own.saved.profileOverride = true
    expect(await own.thisDevice()).toMatchObject({ machine: 'studio' })

    const local = await desktop({ machine: 'laptop', mode: 'local' })
    expect(await local.thisDevice()).toBe(await local.state.getPromise())
  })

  it('answers from this computer while the old remote is still being dialled, and after it connects', async () => {
    const { dial, state, thisDevice } = dialling({ machine: 'studio', mode: 'remote', source: 'registry' })

    // Raced: joining the pending dial would hang here.
    const early = await Promise.race([
      thisDevice(),
      new Promise(resolve => setTimeout(resolve, 50, 'waits for studio'))
    ])
    expect(early).toMatchObject({ machine: 'laptop' })

    dial.resolve({ machine: 'studio', mode: 'remote', source: 'registry' })
    await dial.promise
    expect(state.getPendingRemote()).toBeNull()
    expect(await thisDevice()).toMatchObject({ machine: 'laptop' })
  })

  it('forgets the remote when its dial fails or is replaced', async () => {
    const failed = dialling({ machine: 'studio', mode: 'remote', source: 'registry' })
    failed.dial.reject(new Error('offline'))
    await failed.dial.promise.catch(() => undefined)
    expect(failed.globalRemote()).toBe(false)
    failed.state.clearPromiseForAttempt(failed.attempt)
    expect(await failed.thisDevice()).toMatchObject({ machine: 'laptop' })

    const replaced = dialling({ machine: 'studio', mode: 'remote', source: 'registry' })
    replaced.state.invalidate()
    expect(replaced.globalRemote()).toBe(false)
  })

  it('shares a local primary that is still starting', async () => {
    const { dial, globalRemote, thisDevice } = dialling({ machine: 'laptop', mode: 'local' })
    const joined = thisDevice()
    const local: Primary = { machine: 'laptop', mode: 'local' }
    dial.resolve(local)

    expect(globalRemote()).toBe(false)
    expect(await joined).toBe(local)
  })

  it("answers from this computer once the agent's own remote is removed for the next restart", async () => {
    const { globalRemote, saved, thisDevice } = await desktop({ machine: 'studio', mode: 'remote', source: 'profile' })

    // While it stands, agents that exist only on that remote stay reachable, and session lists stay on the primary.
    saved.profileOverride = true
    expect(await thisDevice('alpha')).toMatchObject({ machine: 'studio' })
    expect(globalRemote()).toBe(false)

    saved.profileOverride = false
    expect(await thisDevice()).toMatchObject({ machine: 'laptop' })
    expect(globalRemote()).toBe(false)
  })
})

describe('a pending dial the user already moved away from', () => {
  // The registry remote is still dialling; the saved primary and mode are both local again.
  const superseded = () => dialling({ machine: 'studio', mode: 'remote', source: 'registry' })

  it("keeps an agent's own local backend for a change the server cannot scope", () => {
    const { globalRemote, primaryIsRemote } = superseded()

    const route = resolveProfileBackendRoute('work', {
      globalRemote: globalRemote(),
      ownEntry: true,
      primaryProfile: 'default',
      primaryRemoteActive: primaryIsRemote(),
      requestMethod: 'POST',
      requestPath: '/api/unscoped-change'
    })

    expect(route.backend).toBe('pool')
  })

  it('reads sessions from the primary, not from a global remote nobody configured', async () => {
    const { globalRemote, saved } = superseded()
    // The primary agent's own remote is saved for the next restart.
    saved.profileOverride = true

    const sessions = createGlobalRemoteSessionRoute({
      globalRemoteActive: globalRemote,
      primaryHasRemoteOverride: () => saved.profileOverride,
      request: async () => 'global remote',
      requestPrimary: async () => 'primary',
      resolveGlobalRemote: async () => null,
      resolvePrimary: async () => 'primary',
      waitReady: async () => undefined
    })

    expect(await sessions.request('/api/profiles/sessions', 'GET')).toBe('primary')
  })

  it('reloads the window as a local launch, while a dial of the primary still counts as remote', async () => {
    const { dial, primaryDialIsRemote, primaryIsRemote, thisDevice } = superseded()

    expect(primaryIsRemote()).toBe(false)
    expect(primaryDialIsRemote()).toBe(true)
    expect(await thisDevice()).toMatchObject({ machine: 'laptop' })

    // Connected after all: the app runs on it until it reconnects.
    dial.resolve({ machine: 'studio', mode: 'remote', source: 'registry' })
    await dial.promise
    expect(primaryIsRemote()).toBe(true)
  })
})
