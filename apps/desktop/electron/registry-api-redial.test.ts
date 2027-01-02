import { expect, test, vi } from 'vitest'

import { unwrapCloudSignInIpc } from '../../shared/src/cloud-signin-ipc'

import { withCloudSignInSentinel } from './cloud-auth-errors'
import { apiRequestRegistryConnectionId, pathForRegistryBackendRequest } from './connection-config'
import { tagRegistrySessionResponse } from './profile-session-routing'
import { sendRegistryApiRequest } from './registry-api-redial'
import { sshTransferSource } from './transfer-destination'

interface Descriptor {
  baseUrl: string
  gatewayEndpoint?: { instance_id: string }
}

test.each(['first dial', 'redial', 'same URL'])('checks the transfer destination at dispatch: %s', async stage => {
  const expectedTransferUrl = 'https://ONE.example:443/dashboard/?x=1#fragment'
  const original = { baseUrl: 'https://one.example/dashboard', gatewayEndpoint: { instance_id: 'old' } }
  const edited = { baseUrl: 'https://two.example/dashboard' }
  const ensure = vi.fn<() => Promise<Descriptor>>().mockResolvedValue(edited)
  if (stage !== 'first dial') {
    ensure.mockResolvedValueOnce(original)
  }
  const fetch = vi.fn(async (descriptor: Descriptor) => {
    if (stage === 'redial' && descriptor === original) {
      throw new Error('Gateway ticket bootstrap failed')
    }
    return 'sent'
  })
  const invoke = withCloudSignInSentinel(() => sendRegistryApiRequest({
    ensure, expectedTransferUrl, fetch, forget: vi.fn(), pathFor: () => '/api/ops/import'
  }))
  const reply = invoke().then(unwrapCloudSignInIpc)
  if (stage === 'same URL') {
    await expect(reply).resolves.toMatchObject({ response: 'sent' })
  } else {
    await expect(reply).rejects.toEqual({ hermesIpc: 'transfer-target-changed' })
  }
  expect(fetch.mock.calls.map(([descriptor]) => descriptor)).not.toContain(edited)
  expect(ensure).toHaveBeenCalledTimes(stage === 'redial' ? 2 : 1)
})

// An SSH descriptor's base URL is a local tunnel; the pin is the saved row each (re)dial reads.
test.each(['first dial', 'redial', 'unchanged'])('checks an SSH transfer source at dispatch: %s', async stage => {
  const row = { host: 'one.example', kind: 'ssh', user: 'me' }
  const expectedTransferSource = sshTransferSource(row)
  const local = { baseUrl: 'http://127.0.0.1:1', gatewayEndpoint: { instance_id: 'old' } }
  const ensure = vi.fn(async () => {
    if (stage === 'first dial' || ensure.mock.calls.length > 1) {
      row.host = stage === 'unchanged' ? row.host : 'two.example'
    }
    return local
  })
  const sentTo: string[] = []
  const fetch = vi.fn(async () => {
    sentTo.push(row.host)
    if (stage === 'redial' && sentTo.length === 1) {
      throw new Error('Gateway ticket bootstrap failed')
    }
    return 'sent'
  })
  const invoke = withCloudSignInSentinel(() => sendRegistryApiRequest({
    ensure, expectedTransferSource, fetch, forget: vi.fn(), pathFor: () => '/api/ops/backup/chunk', savedRow: () => row
  }))
  const reply = invoke().then(unwrapCloudSignInIpc)
  if (stage === 'unchanged') {
    await expect(reply).resolves.toMatchObject({ response: 'sent' })
  } else {
    await expect(reply).rejects.toEqual({ hermesIpc: 'transfer-target-changed' })
  }
  expect(sentTo).not.toContain('two.example')
})

// #145759: a gateway restart retires the instance a cached local registry descriptor names, so the
// ticket mint fails before the request leaves. The send forgets it, re-ensures once, and scopes the
// path to (and reports) the descriptor that actually answered.
test('a registry request on a retired local gateway re-ensures once and answers from the new owner', async () => {
  const stale: Descriptor = { baseUrl: 'http://127.0.0.1:1', gatewayEndpoint: { instance_id: 'old' } }
  const fresh: Descriptor = { baseUrl: 'http://127.0.0.1:2', gatewayEndpoint: { instance_id: 'new' } }
  let cached = stale
  const ensure = vi.fn(async () => cached)
  const forget = vi.fn(() => { cached = fresh })

  const fetch = vi.fn(async (connection: Descriptor, requestPath: string) => {
    if (connection === stale) {throw new Error('Gateway ticket bootstrap failed')}

    return { profiles: [], requestPath }
  })

  const sent = await sendRegistryApiRequest({ ensure, fetch, forget, pathFor: c => `/api/profiles?at=${c.gatewayEndpoint?.instance_id}` })

  expect(sent).toEqual({ connection: fresh, requestPath: '/api/profiles?at=new', response: { profiles: [], requestPath: '/api/profiles?at=new' } })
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
  const fetch = vi.fn(async () => { throw new Error('Gateway ticket bootstrap failed') })

  await expect(sendRegistryApiRequest({ ensure, fetch, forget, pathFor: () => '/api/config' })).rejects.toThrow('Gateway ticket bootstrap failed')
  expect(forget).not.toHaveBeenCalled()
  expect(ensure).toHaveBeenCalledTimes(1)
  expect(fetch).toHaveBeenCalledTimes(1)
})

test.each([200, 404])('keeps a by-id read on the saved SSH connection (HTTP %s)', async status => {
  const request = { connectionId: 'fixture-ssh', path: '/api/sessions/saved', profile: 'default' }
  const pinned = apiRequestRegistryConnectionId(request)
  expect(pinned).toBe('fixture-ssh')
  const secondary = { baseUrl: 'http://127.0.0.1:1', mode: 'remote', sharedRemote: true }
  const ensure = vi.fn(async () => secondary)
  const forget = vi.fn()
  const fetch = vi.fn(async (_connection: typeof secondary, _path: string) => {
    if (status === 404) {
      throw Object.assign(new Error('404 session not found'), { statusCode: 404 })
    }
    return { connection_id: 'incoming-value', id: 'saved', profile: 'default' }
  })
  const result = sendRegistryApiRequest({
    ensure,
    fetch,
    forget,
    pathFor: connection => pathForRegistryBackendRequest(request.path, request.profile, connection, 'GET')
  })

  if (status === 404) {
    await expect(result).rejects.toThrow('404 session not found')
  } else {
    const { requestPath, response } = await result
    expect(tagRegistrySessionResponse(requestPath, response, pinned!)).toEqual({
      connection_id: 'fixture-ssh',
      id: 'saved',
      profile: 'default'
    })
  }
  expect(fetch.mock.calls).toEqual([[secondary, '/api/sessions/saved?profile=default']])
  expect(ensure).toHaveBeenCalledTimes(1)
  expect(forget).not.toHaveBeenCalled()
})

test('the redial forgets exactly the descriptor that failed', async () => {
  const stale = { gatewayEndpoint: { instance_id: 'gone', transport: 'ssh' } }
  const fresh = { gatewayEndpoint: { instance_id: 'new', transport: 'ssh' } }
  let cached: typeof stale = stale
  const ensure = vi.fn(async () => cached)
  const forget = vi.fn((failed: unknown) => { expect(failed).toBe(stale); cached = fresh })

  const fetch = vi.fn(async (connection: typeof stale) => {
    if (connection === stale) {throw new Error('Gateway ticket channel is closed')}

    return 'ok'
  })

  const sent = await sendRegistryApiRequest({ ensure, fetch, forget, pathFor: () => '/api/config' })
  expect(sent.response).toBe('ok')
  expect(forget).toHaveBeenCalledWith(stale)
})
