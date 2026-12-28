import { describe, expect, it, vi } from 'vitest'

import type { CloudMachinesBridge, CloudMachinesSnapshot } from '../../../electron/cloud-machines-types'

import { installLogin } from './backup-install-login'

const snapshot = (entry: Partial<CloudMachinesSnapshot['accounts'][number]>): CloudMachinesSnapshot => ({
  accounts: [
    {
      account: { id: 'acct' } as CloudMachinesSnapshot['accounts'][number]['account'],
      error: null,
      errorCode: null,
      listedAt: null,
      machines: [],
      state: 'idle',
      ...entry
    }
  ],
  portalBaseUrl: '',
  self: { machineId: null }
})

describe('installLogin', () => {
  it('reports a failed first listing as an error to retry, never as an account with no machines', async () => {
    const failed = snapshot({ error: 'Nous Portal is unreachable', errorCode: 'portal_unreachable', state: 'error' })
    const refresh = vi.fn(async () => failed)
    const bridge = { refresh, snapshot: async () => failed } as unknown as CloudMachinesBridge

    expect(await installLogin(bridge)).toEqual({ kind: 'error', message: 'Nous Portal is unreachable' })
    expect(refresh).toHaveBeenCalledTimes(1) // Retry lists again: a failed listing is run once more
  })

  it('still answers a genuinely empty account with its empty list', async () => {
    const empty = snapshot({ listedAt: 1, state: 'ready' })
    const bridge = { refresh: vi.fn(), snapshot: async () => empty } as unknown as CloudMachinesBridge

    expect(await installLogin(bridge)).toEqual({ agents: [], kind: 'machines' })
  })

  it('treats a listing still loading after the refresh as unresolved, not as no machines', async () => {
    const loading = snapshot({ state: 'loading' })
    const bridge = { refresh: async () => loading, snapshot: async () => loading } as unknown as CloudMachinesBridge

    expect(await installLogin(bridge)).toEqual({ kind: 'error', message: '' })
  })

  it('treats a failed read of the listing as an error to retry, and only a 404 as no install login', async () => {
    const failing = (message: string) =>
      ({ snapshot: async () => Promise.reject(new Error(message)) }) as unknown as CloudMachinesBridge

    expect(await installLogin(failing('502: gateway restarting'))).toEqual({
      kind: 'error',
      message: '502: gateway restarting'
    })
    expect(await installLogin(failing('404: not found'))).toEqual({ kind: 'none' })
  })

  it('takes a remote-only Desktop (no local gateway answers) to its own Portal sign-in, not an error', async () => {
    const { CloudRestError } = await import('@/lib/cloud-machines-client')
    const bridge = {
      snapshot: async () => Promise.reject(new CloudRestError('no_gateway', 'connect ECONNREFUSED', 0))
    } as unknown as CloudMachinesBridge

    expect(await installLogin(bridge)).toEqual({ kind: 'none' })
  })
})
