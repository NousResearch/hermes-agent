import { afterEach, expect, it, vi } from 'vitest'

import { BackendDialClaims, DIAL_ROUTE_REPLACED } from './backend-dial-claim'
import { createBackendDials } from './backend-dials'
import { createForcedLocalBackendDialer } from './forced-local-backend'
import { ensureLocalGateway } from './local-gateway'

const scope = 'conn:local::default'
const endpoint = {
  profile_id: '/fixture/profile',
  instance_id: 'owner',
  authority_epoch: 1,
  runtime_protocol: 1,
  api_origin: 'http://127.0.0.1:1234',
  capabilities: ['session-authority-v1'],
  supervisor: 'none'
}
const ready = { code: 0, stdout: JSON.stringify({ state: 'ready', endpoint }) }

afterEach(() => vi.useRealTimers())

function localClaims() {
  return createBackendDials({
    claims: new BackendDialClaims(),
    localRoute: () => ({ delegate: false, poolKey: scope }),
    primaryProfile: () => 'default',
    ridesRemote: () => true
  })
}

it.each(['service_start_failed', 'service_identity_unverified'])(
  'backs off automatic local starts across windows after %s, then recovers',
  async reason => {
    vi.useFakeTimers()
    const failure = { code: 4, stdout: JSON.stringify({ state: 'inaccessible', reason_code: reason }) }
    const run = vi.fn(async () => failure)
    const onError = vi.fn()
    const dial = createForcedLocalBackendDialer({ pool: new Map(), start: () => ensureLocalGateway(run), onError })
    const open = () => dial('default', scope)
    const passive = () => dial('default', scope, { passive: true })

    await expect(passive()).rejects.toThrow('no warm backend')
    expect(run).not.toHaveBeenCalled()
    for (const result of await Promise.allSettled([open(), open(), passive()])) {
      expect(result).toMatchObject({
        status: 'rejected',
        reason: expect.objectContaining({ message: expect.stringContaining(reason) })
      })
    }
    expect(run).toHaveBeenCalledTimes(1)

    // Pollers and new windows do not spend or extend the cooldown. Passive
    // update/version reads still never dial a cold backend.
    for (const wait of [59_999, 119_999, 239_999, 299_999, 299_999]) {
      const starts = run.mock.calls.length
      await vi.advanceTimersByTimeAsync(wait)
      await expect(open()).rejects.toThrow(reason)
      await expect(passive()).rejects.toThrow('no warm backend')
      expect(run).toHaveBeenCalledTimes(starts)
      await vi.advanceTimersByTimeAsync(1)
      await expect(open()).rejects.toThrow(reason)
      expect(run).toHaveBeenCalledTimes(starts + 1)
    }

    run.mockResolvedValue(ready)
    await vi.advanceTimersByTimeAsync(300_000)
    const [opened, same] = await Promise.all([open(), open()])
    expect(opened).toMatchObject({ baseUrl: endpoint.api_origin, mode: 'local' })
    expect(same).toBe(opened)
    await expect(passive()).resolves.toBe(opened)
    expect(run).toHaveBeenCalledTimes(7)
    expect(onError).toHaveBeenCalledTimes(6)
  }
)

it('lets an explicit This device retry bypass the cooldown without consuming it on unrelated failures', async () => {
  vi.useFakeTimers()
  const run = vi.fn(async () => ready)
  run.mockResolvedValueOnce({ code: 5, stdout: JSON.stringify({ state: 'starting', reason_code: 'deadline' }) })
  run.mockResolvedValueOnce({
    code: 4,
    stdout: JSON.stringify({ state: 'inaccessible', reason_code: 'service_start_failed' })
  })
  const dial = createForcedLocalBackendDialer({
    pool: new Map(),
    start: () => ensureLocalGateway(run),
    onError: vi.fn()
  })

  await expect(dial('default', scope)).rejects.toThrow('Gateway starting (deadline)')
  await expect(dial('default', scope)).rejects.toThrow('Gateway inaccessible (service_start_failed)')
  const claims = localClaims()
  const automatic = expect(claims.run('local', 'default', () => dial('default', scope))).rejects.toThrow(
    'Gateway inaccessible (service_start_failed)'
  )
  const retry = () =>
    claims.run('local', 'default', () => dial('default', scope, { retry: true }), { retryLocal: true })
  const [first, second] = await Promise.all([retry(), retry(), automatic])
  expect(first).toMatchObject({ baseUrl: endpoint.api_origin, mode: 'local' })
  expect(second).toBe(first)
  expect(run).toHaveBeenCalledTimes(3)
})

it('retires both local claims when an agent route is edited', async () => {
  const claims = localClaims()
  const pending = Promise.withResolvers<string>()
  const waiters = [false, true].map(retryLocal =>
    expect(claims.run('local', 'default', () => pending.promise, { retryLocal })).rejects.toThrow(DIAL_ROUTE_REPLACED)
  )

  claims.forget('default')
  await Promise.all(waiters)
  pending.resolve('old')
  await expect(claims.run('local', 'default', () => 'new', { retryLocal: true })).resolves.toBe('new')
})
