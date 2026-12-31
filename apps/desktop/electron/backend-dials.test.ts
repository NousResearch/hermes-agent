import { describe, expect, it, vi } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import { BackendDialClaims } from './backend-dial-claim'
import { createBackendDials } from './backend-dials'
import { createPrimaryRemoteChecks } from './global-remote-in-use'
import { sendRegistryApiRequest } from './registry-api-redial'
import { ensureRegistryLocalBackend, registryLocalRoute } from './registry-local-backend'

type Backend = { baseUrl?: string; machine: string; mode: 'local' | 'remote' }
type Entry = { connectionPromise: Promise<any> | null; remote?: boolean }

const laptop: Backend = { machine: 'laptop', mode: 'local' }
const studio: Backend = { machine: 'studio', mode: 'remote' }

const connections = [
  { id: 'local', kind: 'local', label: 'This device' },
  { id: 'studio', kind: 'remote', label: 'Studio', url: 'http://studio:9119' }
] as any

// main.ts's dial pieces around fake machines: 'default' is the primary agent, every other agent is pooled.
function desktop() {
  const saved = { primary: 'local', own: new Set<string>() }
  const pool = new Map<string, Entry>()
  const state = createBackendConnectionState<never, any>()
  const studioDial = Promise.withResolvers<Backend>()
  const laptopDial = vi.fn(async () => laptop)
  const goesToStudio = (profile: string) => saved.own.has(profile) || (profile === 'default' && saved.primary === 'studio')

  const primary = createPrimaryRemoteChecks({
    envUrl: () => undefined,
    primaryHasRemoteOverride: () => saved.own.has('default'),
    registry: () => ({ connections, primary: saved.primary }),
    running: () => state.getConnection() ?? state.getPendingRemote(),
    savedMode: () => 'local'
  })

  // The v1 route: the primary, or a pooled dial of the agent's own.
  const ensure = (name: unknown): Promise<any> => {
    const profile = String(name ?? '') || 'default'

    if (profile === 'default') {
      if (!state.getPromise()) {
        const attempt = state.startAttempt()
        const remote = goesToStudio(profile)

        if (remote) {
          attempt.onRemote(saved.own.has(profile) ? 'profile' : 'registry')
        }

        state.setPromise(attempt, remote ? studioDial.promise : laptopDial())
      }

      return state.getPromise()!
    }

    const entry = pool.get(profile) ?? { connectionPromise: goesToStudio(profile) ? studioDial.promise : laptopDial(), remote: goesToStudio(profile) }
    pool.set(profile, entry)

    return entry.connectionPromise!
  }

  const localDeps = {
    assertCanStart: () => undefined,
    backendPool: pool,
    delegate: ensure,
    dialForcedLocal: laptopDial,
    globalRemote: (key: string) => primary.thisDeviceApart() || Boolean(pool.get(key)?.remote),
    localProfileExists: () => true,
    logSpawnFailure: () => undefined,
    newEntry: (): Entry => ({ connectionPromise: null }),
    profileRemoteOverride: (key: string) => saved.own.has(key)
  }

  const dials = createBackendDials({
    claims: new BackendDialClaims(),
    localRoute: (profile, scope) => registryLocalRoute(localDeps, profile, scope),
    primaryProfile: () => 'default',
    ridesRemote: key => (key === 'default' ? primary.primaryIsRemote() : saved.own.has(key) || Boolean(pool.get(key)?.remote))
  })

  const wrote: string[] = []

  return {
    dials,
    laptopDial,
    // An agent's window reconnecting by name, as hermes:connection does.
    reconnect: (profile: string) => dials.run(null, profile, () => ensure(profile)),
    saved,
    // A save for This device, as hermes:api does.
    save: (profile: string) =>
      sendRegistryApiRequest<Backend, string>({
        ensure: () => dials.run('local', profile, () => ensureRegistryLocalBackend(localDeps, profile, { passive: false })),
        fetch: async backend => (wrote.push(backend.machine), backend.machine),
        forget: () => undefined,
        pathFor: () => `/api/profiles/${profile}/soul`
      }),
    studioDial,
    wrote
  }
}

// A save that waits for Studio would hang the test instead of failing it.
const soon = <T>(work: Promise<T>) => Promise.race([work, new Promise(resolve => setTimeout(resolve, 50, 'waits for Studio'))])

describe('a save for This device while a dial to another machine is in flight', () => {
  it.each(['studio', 'local'])('lands here during a slow reconnect that names the agent (saved primary now: %s)', async primary => {
    const app = desktop()
    app.saved.primary = 'studio'
    const reconnecting = app.reconnect('default')
    app.saved.primary = primary

    expect(await soon(app.save('default').then(sent => sent.response))).toBe('laptop')
    app.studioDial.resolve(studio)
    expect(await reconnecting).toBe(studio)
    expect(app.wrote).toEqual(['laptop'])
  })

  it.each(['default', 'work'])("lands here once %s's own remote was removed during its dial, and after it connected", async profile => {
    const app = desktop()
    app.saved.own.add(profile)
    const connecting = app.reconnect(profile)
    app.saved.own.delete(profile)

    expect(await soon(app.save(profile).then(sent => sent.response))).toBe('laptop')
    app.studioDial.resolve(studio)
    expect(await connecting).toBe(studio)
    await app.save(profile)
    expect(app.wrote).toEqual(['laptop', 'laptop'])
  })
})

describe('sharing a dial', () => {
  it('two callers for the same machine still share one dial', async () => {
    const here = desktop()
    const [window, save] = await Promise.all([here.reconnect('default'), here.save('default')])
    expect([window, save.connection]).toEqual([laptop, laptop])
    expect(here.laptopDial).toHaveBeenCalledTimes(1)

    const away = desktop()
    away.saved.primary = 'studio'
    const dial = vi.fn(async () => studio)
    expect(await Promise.all([away.dials.run(null, 'default', dial), away.dials.run(null, 'default', dial)])).toEqual([studio, studio])
    expect(dial).toHaveBeenCalledTimes(1)
  })

  it.each(['default', 'work'])('%s with its own remote intact still answers from it, on one dial', async profile => {
    const app = desktop()
    app.saved.own.add(profile)
    const connecting = app.reconnect(profile)
    const save = app.save(profile)
    app.studioDial.resolve(studio)

    expect((await save).connection).toBe(await connecting)
    expect(app.wrote).toEqual(['studio'])
    expect(app.laptopDial).not.toHaveBeenCalled()
  })

  it('refuses, and sends nothing, when This device is handed a remote after all', async () => {
    const { dials, saved } = desktop()
    await expect(dials.run('local', 'default', async () => studio)).rejects.toThrow('nothing was sent')
    // The agent's own remote was removed between the dial and the send.
    saved.own.add('work')
    const late = Promise.withResolvers<Backend>()
    const joined = dials.run('local', 'work', () => late.promise)
    saved.own.delete('work')
    late.resolve(studio)
    await expect(joined).rejects.toThrow('nothing was sent')
    await expect(dials.run('studio', 'default', async () => studio)).resolves.toBe(studio)
  })
})
