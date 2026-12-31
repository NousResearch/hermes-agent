import { describe, expect, it } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import { globalRemoteInUse } from './global-remote-in-use'
import { ensureRegistryLocalBackend } from './registry-local-backend'

const connections = [
  { id: 'local', kind: 'local', label: 'This device' },
  { id: 'studio', kind: 'remote', label: 'Studio', url: 'http://studio:9119' },
  { id: 'vps', kind: 'ssh', host: 'vps', label: 'Vps' }
] as any

// A Desktop whose primary backend connected as `primary`, and what its "This device" row then talks to.
async function desktop(primary: { machine: string; mode: string; source?: string }) {
  const state = createBackendConnectionState<never, typeof primary>()
  state.setPromise(state.startAttempt(), Promise.resolve(primary))
  await state.getPromise()

  const saved = { mode: 'local', primary: 'local', profileOverride: false }

  const thisDevice = () =>
    ensureRegistryLocalBackend(
      {
        assertCanStart: () => undefined,
        backendPool: new Map(),
        delegate: async () => (await state.getPromise()) ?? { machine: 'laptop', mode: 'local' },
        dialForcedLocal: async () => ({ machine: 'laptop', mode: 'local' }),
        globalRemote: () =>
          globalRemoteInUse({
            registry: () => ({ connections, primary: saved.primary }),
            running: () => state.getConnection(),
            savedMode: () => saved.mode
          }),
        localProfileExists: () => true,
        logSpawnFailure: () => undefined,
        newEntry: () => ({ connectionPromise: null }),
        profileRemoteOverride: () => saved.profileOverride
      },
      'default',
      { passive: false }
    )

  return { saved, state, thisDevice }
}

describe('This device after the primary moved', () => {
  it.each([
    { machine: 'studio', mode: 'remote', source: 'registry' },
    { machine: 'studio', mode: 'remote', source: 'settings' },
    { machine: 'vps', mode: 'remote', source: 'settings' }
  ])('answers from this computer while the app still runs on $machine ($source)', async primary => {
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
})
