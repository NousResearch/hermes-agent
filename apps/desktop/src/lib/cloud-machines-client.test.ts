import { describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'

import { CloudRestError, cloudRestError, createCloudMachinesClient, ROUTE_MISSING_CODE } from './cloud-machines-client'

const wireSnapshot = {
  accounts: [
    {
      account: {
        canConnect: true,
        canCreate: true,
        id: 'u1:org-a',
        label: 'a@example.com',
        org: { id: 'org-a', isPersonal: false, name: 'Alpha', role: 'OWNER', slug: 'alpha' },
        source: 'install',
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
    expect(snapshot.canDisconnect).toBe(false)
    expect(snapshot.self).toEqual({ machineId: 'm1' })
    expect(snapshot.accounts[0].account.source).toBe('install')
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
    const client = createCloudMachinesClient({ api })

    const error = await client.startMachine('u1:org-a', 'm1').catch((e: unknown) => e)

    expect(error).toBeInstanceOf(CloudRestError)
    expect(error).toMatchObject({ code: 'insufficient_balance', message: 'Low', minBalanceUsd: 5, status: 402 })
    expect(api.mock.calls).toHaveLength(1)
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

  it('connects a disconnected machine via POST /api/cloud/agents/{id}/connect and publishes the snapshot', async () => {
    const api = fakeApi(() => ({
      ...wireSnapshot,
      canDisconnect: true,
      accounts: [
        {
          ...wireSnapshot.accounts[0],
          machines: [
            {
              ...wireSnapshot.accounts[0].machines[0],
              connectionId: 'conn-m1',
              disconnected: false,
              self: false
            }
          ]
        }
      ]
    }))
    const client = createCloudMachinesClient({ api, connectionId: 'local', pollMs: 60_000 })
    const seen = vi.fn()
    const stop = client.onChanged(seen)

    const snapshot = await client.connectMachine('u1:org-a', 'm1')

    expect(api.mock.calls[0][0]).toMatchObject({
      connectionId: 'local',
      method: 'POST',
      path: '/api/cloud/agents/m1/connect?account=u1%3Aorg-a'
    })
    expect(snapshot.canDisconnect).toBe(true)
    expect(snapshot.accounts[0].machines[0]).toMatchObject({ connectionId: 'conn-m1', disconnected: false })
    expect(seen).toHaveBeenCalledTimes(1)
    stop()
  })

  it('never lets a read that started before a newer one overwrite it', async () => {
    const answers: ((value: unknown) => void)[] = []
    const api = fakeApi(() => new Promise(resolve => answers.push(resolve)))
    const client = createCloudMachinesClient({ api, pollMs: 60_000 })
    const seen = vi.fn()
    const stop = client.onChanged(seen)
    const newer = { ...wireSnapshot, accounts: [] }

    const older = client.snapshot()
    const refreshed = client.refresh()
    answers[1](newer)
    await expect(refreshed).resolves.toMatchObject({ accounts: [] })
    // The older read lands last: it answers with the newer view and tells nobody.
    answers[0](wireSnapshot)
    await expect(older).resolves.toMatchObject({ accounts: [] })
    expect(seen).toHaveBeenCalledTimes(1)
    expect(seen.mock.calls[0][0]).toMatchObject({ accounts: [] })
    stop()
  })
})

describe('cloudRestError', () => {
  it('reads a 404 with no error code as a missing route, and keeps a 404 the route answered', () => {
    expect(cloudRestError(new Error('404: {"detail":"Not Found"}')).code).toBe(ROUTE_MISSING_CODE)
    expect(cloudRestError(new Error('Error invoking remote method: 404: {"detail":"Not Found"}')).code).toBe(
      ROUTE_MISSING_CODE
    )
    expect(cloudRestError(new Error('404: {"detail":{"code":"unknown_account","message":"No"}}')).code).toBe(
      'unknown_account'
    )
    expect(cloudRestError(new Error('409: {"detail":"Conflict"}')).code).toBe('refused')
  })
})
