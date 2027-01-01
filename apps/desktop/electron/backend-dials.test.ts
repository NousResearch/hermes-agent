import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import { BackendDialClaims } from './backend-dial-claim'
import { createBackendDials } from './backend-dials'
import { createForcedLocalBackendDialer } from './forced-local-backend'
import { createPrimaryRemoteChecks } from './global-remote-in-use'
import { createLaunchedProfileHost } from './launched-profile-host'
import { sendRegistryApiRequest } from './registry-api-redial'
import { ensureRegistryLocalBackend, registryLocalRoute } from './registry-local-backend'

type Backend = { baseUrl?: string; machine: string; mode: 'local' | 'remote' }
type Entry = { connectionPromise: Promise<any> | null; remote?: boolean; remoteBaseUrl: string | null }

const laptop: Backend = { machine: 'laptop', mode: 'local' }
const studio: Backend = { machine: 'studio', mode: 'remote' }

const connections = [
  { id: 'local', kind: 'local', label: 'This device' },
  { id: 'studio', kind: 'remote', label: 'Studio', url: 'http://studio:9119' }
] as any

// main.ts's dial pieces around fake machines: every agent but the primary one is pooled.
function desktop(primaryAgent = 'default') {
  const saved = { primary: 'local', own: new Set<string>() }
  const pool = new Map<string, Entry>()
  const state = createBackendConnectionState<never, any>()
  const studioDial = Promise.withResolvers<Backend>()
  const laptopDial = vi.fn(async () => laptop)
  const goesToStudio = (profile: string) => saved.own.has(profile) || (profile === primaryAgent && saved.primary === 'studio')

  const primary = createPrimaryRemoteChecks({
    envUrl: () => undefined,
    pendingRemote: () => state.getPendingRemote(),
    primaryHasRemoteOverride: () => saved.own.has(primaryAgent),
    registry: () => ({ connections, primary: saved.primary }),
    running: () => state.getConnection(),
    savedMode: () => 'local'
  })

  // The v1 route: the primary, or a pooled dial of the agent's own.
  const ensure = (name: unknown): Promise<any> => {
    const profile = String(name ?? '') || primaryAgent

    if (profile === primaryAgent) {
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

    const entry = pool.get(profile) ?? {
      connectionPromise: goesToStudio(profile) ? studioDial.promise : laptopDial(),
      remote: goesToStudio(profile),
      remoteBaseUrl: null
    }
    pool.set(profile, entry)

    return entry.connectionPromise!
  }

  const localDeps = {
    assertCanStart: () => undefined,
    delegate: ensure,
    dialForcedLocal: createForcedLocalBackendDialer({ pool, start: laptopDial, onError: () => undefined }),
    globalRemote: (key: string) => primary.thisDeviceApart() || Boolean(pool.get(key)?.remote),
    localProfileExists: () => true,
    profileRemoteOverride: (key: string) => saved.own.has(key)
  }

  const dials = createBackendDials({
    claims: new BackendDialClaims(),
    localRoute: (profile, scope) => registryLocalRoute(localDeps, profile, scope),
    primaryProfile: () => primaryAgent,
    ridesRemote: key => (key === primaryAgent ? primary.primaryDialIsRemote() : saved.own.has(key) || Boolean(pool.get(key)?.remote))
  })

  const wrote: string[] = []

  return {
    dials,
    ensureThisDevice: (profile: null | string) => ensureRegistryLocalBackend(localDeps, profile, { passive: false }),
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
  it.each(['local-first', 'remote-first'])(
    'a failed local start does not fail HTTPS boot or an independent SSH dial (%s)',
    async order => {
      const app = desktop()
      app.saved.primary = 'studio'
      const failure = new Error('Gateway inaccessible (service_start_failed)')
      app.laptopDial.mockRejectedValueOnce(failure)

      const openLocal = () => expect(app.save('default')).rejects.toThrow(failure.message)
      const openPrimary = () => expect(app.reconnect('default')).resolves.toBe(studio)
      const pending = order === 'local-first' ? [openLocal(), openPrimary()] : [openPrimary(), openLocal()]
      const ssh = { machine: 'ssh', mode: 'remote' }
      await expect(app.dials.run('ssh', 'default', () => ssh)).resolves.toBe(ssh)
      app.studioDial.resolve(studio)
      await Promise.all(pending)
      expect(app.laptopDial).toHaveBeenCalledOnce()
      expect(app.wrote).toEqual([])
    }
  )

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

describe('the This device agent list while a plugin runs the primary agent', () => {
  it.each(['roster', 'window'])('never shares the plugin backend with a window opening that agent (%s first)', async first => {
    const app = desktop('work')
    app.saved.own.add('work')
    const home = fs.mkdtempSync(path.join(os.tmpdir(), 'plugin-primary-'))

    const host = createLaunchedProfileHost<any>({
      ensureProfileBackend: async () => laptop,
      fetchJson: async () => null,
      hermesHome: home,
      isProfileName: () => true,
      primaryProfile: () => 'work',
      readConfig: () => ({ profiles: { work: { launcher: { plugin: 'openshell' }, mode: 'remote', url: 'http://127.0.0.1:47911' } } }),
      startPrimary: async () => laptop
    })

    const roster = () => host.rosterBackend('local', profile => app.dials.run('local', profile, () => app.ensureThisDevice(profile)))
    const window = () => app.reconnect('work')
    const [one, other] = first === 'roster' ? [roster(), window()] : [window(), roster()]
    const [listed, opened] = first === 'roster' ? [one, other] : [other, one]

    // The list comes from this computer without waiting for the plugin.
    expect(await soon(listed)).toBe(laptop)
    app.studioDial.resolve(studio)
    expect(await opened).toBe(studio)
    fs.rmSync(home, { force: true, recursive: true })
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
