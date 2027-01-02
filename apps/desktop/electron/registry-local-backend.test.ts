import { afterEach, describe, expect, it, vi } from 'vitest'

import { createForcedLocalBackendDialer } from './forced-local-backend'
import { ensureLocalGateway } from './local-gateway'
import { dispatchConnectionScopedProfileDelete } from './profile-delete-routing'
import { ensureRegistryLocalBackend, type RegistryLocalBackendDeps } from './registry-local-backend'

// Inert deps: no process, no filesystem, no dial leaves this map. Each call is recorded.
function deps(overrides: Partial<RegistryLocalBackendDeps> = {}, startError?: Error) {
  const calls: string[] = []
  const pool = new Map()

  const d: RegistryLocalBackendDeps = {
    assertCanStart: key => calls.push(`gate:${key}`),
    delegate: async () => (calls.push('delegate'), { mode: 'remote' }),
    dialForcedLocal: createForcedLocalBackendDialer({
      pool,
      start: async (key, _entry, poolKey) => {
        calls.push(`dial:${key}:${poolKey}`)
        if (startError) {
          throw startError
        }
        return { mode: 'local' }
      },
      onError: profile => calls.push(`log:${profile}`)
    }),
    globalRemote: () => false,
    localProfileExists: () => true,
    profileRemoteOverride: () => false,
    ...overrides
  }

  return { calls, d, pool }
}

afterEach(() => vi.useRealTimers())

describe('ensureRegistryLocalBackend', () => {
  it('keeps the v1 delegation for an ordinary local route', async () => {
    const { calls, d } = deps()

    await expect(ensureRegistryLocalBackend(d, null, { passive: false })).resolves.toEqual({ mode: 'remote' })
    expect(calls).toEqual(['gate:default', 'delegate'])
  })

  it('pools a This device mutation as one forced-local child and never delegates', async () => {
    const { calls, d, pool } = deps({ globalRemote: () => true })
    const first = ensureRegistryLocalBackend(d, null, { passive: false, thisDeviceOnly: true })
    const second = ensureRegistryLocalBackend(d, null, { passive: false, thisDeviceOnly: true })

    await expect(first).resolves.toEqual({ mode: 'local' })
    expect(second).toBe(first)
    expect([...pool.keys()]).toEqual(['conn:local::default'])
    expect(calls).toEqual(['gate:default', 'dial:default:conn:local::default', 'gate:default'])
  })

  it('logs and forgets a failed forced-local dial so the next call redials', async () => {
    const { calls, d, pool } = deps({}, new Error('boom'))

    await expect(ensureRegistryLocalBackend(d, null, { passive: false, thisDeviceOnly: true })).rejects.toThrow('boom')
    expect(pool.size).toBe(0)
    expect(calls).toContain('log:default')
  })

  it('lets a confirmed This device delete reach the repaired local gateway during startup cooldown', async () => {
    vi.useFakeTimers()
    const endpoint = {
      profile_id: '/fixture/default',
      instance_id: 'owner',
      authority_epoch: 1,
      runtime_protocol: 1,
      api_origin: 'http://127.0.0.1:1234',
      capabilities: ['session-authority-v1'],
      supervisor: 'none'
    }
    const run = vi.fn(async () => ({ code: 0, stdout: JSON.stringify({ state: 'ready', endpoint }) }))
    run.mockResolvedValueOnce({
      code: 4,
      stdout: JSON.stringify({ state: 'inaccessible', reason_code: 'service_start_failed' })
    })
    const delegate = vi.fn()
    const { d } = deps({
      globalRemote: () => true,
      delegate,
      dialForcedLocal: createForcedLocalBackendDialer({
        pool: new Map(),
        start: () => ensureLocalGateway(run),
        onError: vi.fn()
      })
    })

    await expect(ensureRegistryLocalBackend(d, 'default', { passive: false })).rejects.toThrow('service_start_failed')
    await vi.advanceTimersByTimeAsync(1_000)
    await expect(ensureRegistryLocalBackend(d, 'default', { passive: false })).rejects.toThrow('service_start_failed')
    await expect(ensureRegistryLocalBackend(d, null, { passive: true, thisDeviceOnly: true })).rejects.toThrow(
      'no warm backend'
    )
    expect(run).toHaveBeenCalledOnce()

    const deleteOnDevice = vi.fn(async (_baseUrl: string) => ({ deleted: true }))
    const deletion = dispatchConnectionScopedProfileDelete(
      { connectionId: 'local', method: 'DELETE', path: '/api/profiles/work' },
      {
        acquire: () => vi.fn(),
        connectionKind: () => 'local',
        dispatch: async (routeProfile, scope) => {
          const connection = await ensureRegistryLocalBackend(d, routeProfile, { ...scope, passive: false })
          return deleteOnDevice(connection.baseUrl)
        },
        isDefaultProfile: key => key === 'default',
        isValidProfileName: key => key === 'work',
        prepareLocal: vi.fn(async () => {}),
        teardownConnection: vi.fn(async () => {})
      }
    )

    await expect(deletion).resolves.toEqual({ deleted: true })
    expect(deleteOnDevice).toHaveBeenCalledExactlyOnceWith(endpoint.api_origin)
    expect(run).toHaveBeenCalledTimes(2)
    expect(delegate).not.toHaveBeenCalled()
  })
})
