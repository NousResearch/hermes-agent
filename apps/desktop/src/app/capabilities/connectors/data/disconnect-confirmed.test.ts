import { describe, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'

import type { AccountRow } from '../types'

import { connectorsAccountsQueryKey } from './keys'
import { disconnectConfirmed, readFreshAccounts } from './mutations'
import type { WriteOutcome } from './mutations'
import { asConnectorError } from './rpc'

const ok = (): Promise<WriteOutcome> => Promise.resolve({ ok: true })

const row = (connection_id: string, overrides: Partial<AccountRow> = {}): AccountRow => ({
  active: true,
  alias: null,
  connection_id,
  connector: 'gmail',
  created_at: '2026-10-01T00:00:00Z',
  label: 'Gmail',
  status: 'active',
  updated_at: '2026-10-01T00:00:00Z',
  ...overrides
})

describe('disconnectConfirmed', () => {
  it('signs out only confirmed live accounts of the app, never one added since or retired meanwhile', async () => {
    // Work went on the first try; Late connected and Personal was retired before Try again.
    const disconnect = vi.fn(ok)
    const outcome = await disconnectConfirmed(
      'gmail',
      ['ca_work', 'ca_personal', 'ca_home'],
      async () => [row('ca_personal', { disabled: true }), row('ca_late'), row('ca_home')],
      disconnect
    )

    expect(outcome).toEqual({ ok: true })
    expect(disconnect.mock.calls).toEqual([['ca_home']])

    // A lost answer for the last account: a fresh read without it is success, not a stale error.
    disconnect.mockClear()
    expect(await disconnectConfirmed('gmail', ['ca_home'], async () => [row('ca_late')], disconnect)).toEqual({
      ok: true
    })
    expect(disconnect).not.toHaveBeenCalled()
  })

  it('fails without removing anything when the fresh inventory cannot be read', async () => {
    const disconnect = vi.fn(ok)
    const outcome = await disconnectConfirmed(
      'gmail',
      ['ca_work'],
      () => Promise.reject(asConnectorError(new Error('offline'))),
      disconnect
    )

    expect(outcome.ok).toBe(false)
    expect(disconnect).not.toHaveBeenCalled()
  })
})

describe('readFreshAccounts', () => {
  it('never answers with a read that was already in flight before the mutation', async () => {
    const key = connectorsAccountsQueryKey('fresh-probe')
    let finishStale: (value: { accounts: AccountRow[] }) => void = () => undefined
    const stale = queryClient
      .fetchQuery({ queryFn: () => new Promise(resolve => (finishStale = resolve)), queryKey: key })
      .catch(() => undefined)

    const fetcher = vi.fn(async () => ({ accounts: [row('ca_late')] }))
    const fresh = readFreshAccounts('fresh-probe', fetcher)
    finishStale({ accounts: [row('ca_work')] })
    await stale

    expect((await fresh).map(account => account.connection_id)).toEqual(['ca_late'])
    expect(fetcher).toHaveBeenCalledTimes(1)
  })
})
