import { expect, test, vi } from 'vitest'

import { sendRegistryApiRequest } from './registry-api-redial'

interface Descriptor {
  baseUrl: string
  gatewayEndpoint?: { instance_id: string }
}

// #145759: a gateway restart retires the instance a cached local registry descriptor names, so the
// ticket mint fails before the request leaves. The send forgets it, re-ensures once, and scopes the
// path to (and reports) the descriptor that actually answered.
test('a registry request on a retired local gateway re-ensures once and answers from the new owner', async () => {
  const stale: Descriptor = { baseUrl: 'http://127.0.0.1:1', gatewayEndpoint: { instance_id: 'old' } }
  const fresh: Descriptor = { baseUrl: 'http://127.0.0.1:2', gatewayEndpoint: { instance_id: 'new' } }
  let cached = stale
  const ensure = vi.fn(async () => cached)
  const forget = vi.fn(() => {
    cached = fresh
  })

  const fetch = vi.fn(async (connection: Descriptor, requestPath: string) => {
    if (connection === stale) {
      throw new Error('Gateway ticket bootstrap failed')
    }

    return { profiles: [], requestPath }
  })

  const sent = await sendRegistryApiRequest({
    ensure,
    fetch,
    forget,
    pathFor: c => `/api/profiles?at=${c.gatewayEndpoint?.instance_id}`
  })

  expect(sent).toEqual({
    connection: fresh,
    requestPath: '/api/profiles?at=new',
    response: { profiles: [], requestPath: '/api/profiles?at=new' }
  })
  expect(forget).toHaveBeenCalledTimes(1)
  expect(ensure).toHaveBeenCalledTimes(2)
  expect(fetch).toHaveBeenCalledTimes(2)
})

// A remote descriptor mints no local ticket: its failure surfaces as-is, forgets nothing local,
// and the request (which the server may have received) is never sent twice.
test('a remote registry request is sent once and never forgets a local descriptor', async () => {
  const remote: Descriptor = { baseUrl: 'https://box.example' }
  const ensure = vi.fn(async () => remote)
  const forget = vi.fn()
  const fetch = vi.fn(async () => {
    throw new Error('Gateway ticket bootstrap failed')
  })

  await expect(sendRegistryApiRequest({ ensure, fetch, forget, pathFor: () => '/api/config' })).rejects.toThrow(
    'Gateway ticket bootstrap failed'
  )
  expect(forget).not.toHaveBeenCalled()
  expect(ensure).toHaveBeenCalledTimes(1)
  expect(fetch).toHaveBeenCalledTimes(1)
})

test('the redial forgets exactly the descriptor that failed', async () => {
  const stale = { gatewayEndpoint: { instance_id: 'gone', transport: 'ssh' } }
  const fresh = { gatewayEndpoint: { instance_id: 'new', transport: 'ssh' } }
  let cached: typeof stale = stale
  const ensure = vi.fn(async () => cached)
  const forget = vi.fn((failed: unknown) => {
    expect(failed).toBe(stale)
    cached = fresh
  })

  const fetch = vi.fn(async (connection: typeof stale) => {
    if (connection === stale) {
      throw new Error('Gateway ticket channel is closed')
    }

    return 'ok'
  })

  const sent = await sendRegistryApiRequest({ ensure, fetch, forget, pathFor: () => '/api/config' })
  expect(sent.response).toBe('ok')
  expect(forget).toHaveBeenCalledWith(stale)
})
