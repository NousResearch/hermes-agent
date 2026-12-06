import { describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'

import { CloudRestError, createCloudMachinesClient } from './cloud-machines-client'

const wireSnapshot = {
  accounts: [
    {
      account: {
        canConnect: true,
        canCreate: true,
        id: 'u1:org-a',
        label: 'a@example.com',
        org: { id: 'org-a', isPersonal: false, name: 'Alpha', role: 'OWNER', slug: 'alpha' },
        source: 'added',
        userId: 'u1'
      },
      error: null,
      errorCode: null,
      listedAt: 5,
      machines: [
        { dashboardUrl: 'https://me.example', id: 'm1', isSleeping: true, name: 'Me', self: true, status: 'RUNNING' }
      ],
      state: 'ready'
    }
  ],
  portalBaseUrl: 'https://portal',
  self: { machineId: 'm1' }
}

function fakeApi(answer: (request: HermesApiRequest) => unknown) {
  return vi.fn(async (request: HermesApiRequest) => answer(request)) as unknown as (<T>(
    request: HermesApiRequest
  ) => Promise<T>) & { mock: { calls: [HermesApiRequest][] } }
}

describe('createCloudMachinesClient', () => {
  it('reads the snapshot from the attached gateway, pinned to the given connection', async () => {
    const api = fakeApi(() => wireSnapshot)
    const client = createCloudMachinesClient({ api, connectionId: 'local' })

    const snapshot = await client.snapshot()

    expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'local', path: '/api/cloud/machines' })
    expect(snapshot.self).toEqual({ machineId: 'm1' })
    expect(snapshot.accounts[0].account.source).toBe('added')
    expect(snapshot.accounts[0].machines[0]).toMatchObject({
      accountId: 'u1:org-a',
      connectionId: null,
      health: 'UNKNOWN',
      isSleeping: true,
      missing: false,
      self: true
    })
  })

  it('leaves the connection unset for the Webapp (the serving gateway)', async () => {
    const api = fakeApi(() => wireSnapshot)

    await createCloudMachinesClient({ api }).snapshot()

    expect(api.mock.calls[0][0].connectionId).toBeUndefined()
  })

  it('turns a refused route into its code and minimum balance, across an IPC prefix', async () => {
    const api = fakeApi(() => {
      throw new Error(
        'Error invoking remote method \'hermes:api\': Error: 402: {"detail":{"code":"insufficient_balance","message":"Low","minBalanceUsd":5}}'
      )
    })
    const client = createCloudMachinesClient({ api, newKey: () => 'key', sleep: async () => undefined })

    const error = await client.createMachine({ accountId: 'u1:org-a', name: 'Hermes 2' }).catch(e => e)

    expect(error).toBeInstanceOf(CloudRestError)
    expect(error).toMatchObject({ code: 'insufficient_balance', message: 'Low', minBalanceUsd: 5, status: 402 })
    expect(api.mock.calls).toHaveLength(1)
  })

  it('retries a create in progress with the same idempotency key', async () => {
    let calls = 0
    const api = fakeApi(request => {
      if (request.path.startsWith('/api/cloud/machines')) {
        return wireSnapshot
      }

      calls += 1

      if (calls === 1) {
        throw new Error('409: {"detail":{"code":"create_in_progress","message":"busy"}}')
      }

      return { agent: { id: 'new', name: 'Hermes 2', status: 'STARTING' } }
    })
    const keys = ['first', 'second']
    const client = createCloudMachinesClient({ api, newKey: () => keys.shift()!, sleep: async () => undefined })

    const machine = await client.createMachine({ accountId: 'u1:org-a', model: 'm', name: 'Hermes 2', size: 's' })

    const creates = api.mock.calls
      .map(([request]) => request)
      .filter(request => request.path.startsWith('/api/cloud/agents'))
    expect(creates.map(request => (request.body as { idempotencyKey: string }).idempotencyKey)).toEqual([
      'first',
      'first'
    ])
    expect(creates[0].path).toBe('/api/cloud/agents?account=u1%3Aorg-a')
    expect(machine).toMatchObject({ accountId: 'u1:org-a', id: 'new', status: 'STARTING' })
  })

  it('submitting a create again after an unreachable portal reuses its key, never a second machine', async () => {
    let creates = 0
    const api = fakeApi(request => {
      if (request.path.startsWith('/api/cloud/machines')) {
        return wireSnapshot
      }

      creates += 1

      if (creates <= 3) {
        throw new Error('502: {"detail":{"code":"portal_unreachable","message":"Could not reach Nous Portal"}}')
      }

      return { agent: { id: 'new', name: 'Hermes 2', status: 'STARTING' } }
    })
    const keys = ['first', 'second', 'third']
    const client = createCloudMachinesClient({ api, newKey: () => keys.shift()!, sleep: async () => undefined })
    const input = { accountId: 'u1:org-a', model: 'm', name: 'Hermes 2', size: 's' }

    await expect(client.createMachine(input)).rejects.toMatchObject({ code: 'portal_unreachable' })
    await client.createMachine(input)
    await client.createMachine({ ...input, name: 'Hermes 3' })

    const sent = api.mock.calls
      .map(([request]) => request)
      .filter(request => request.path.startsWith('/api/cloud/agents'))
      .map(request => (request.body as { idempotencyKey: string }).idempotencyKey)
    expect(sent).toEqual(['first', 'first', 'first', 'first', 'second'])
  })

  it('tells subscribers only when a read differs from the last one', async () => {
    const api = fakeApi(() => wireSnapshot)
    const client = createCloudMachinesClient({ api, pollMs: 60_000 })
    const seen = vi.fn()
    const stop = client.onChanged(seen)

    await client.snapshot()
    await client.snapshot()

    expect(seen).toHaveBeenCalledTimes(1)
    stop()
  })

  it('runs the device sign-in over the accounts routes', async () => {
    const api = fakeApi(request => {
      if (request.method === 'POST') {
        return { expiresIn: 600, flowId: 'f/1', interval: 5, userCode: 'ABCD', verificationUri: 'https://p/device' }
      }

      return request.method === 'DELETE' ? {} : { message: 'nope', status: 'denied' }
    })
    const client = createCloudMachinesClient({ api })

    const start = await client.startSignIn()
    const status = await client.pollSignIn(start.flowId)
    await client.cancelSignIn(start.flowId)

    expect(start).toMatchObject({ flowId: 'f/1', userCode: 'ABCD', verificationUriComplete: null })
    expect(status).toEqual({ message: 'nope', status: 'denied' })
    expect(api.mock.calls.map(([request]) => `${request.method ?? 'GET'} ${request.path}`)).toEqual([
      'POST /api/cloud/accounts/sign-in',
      'GET /api/cloud/accounts/sign-in/f%2F1',
      'DELETE /api/cloud/accounts/sign-in/f%2F1'
    ])
  })
})
