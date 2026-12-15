import { describe, expect, it, vi } from 'vitest'

import { disconnectConfirmed } from './mutations'
import type { WriteOutcome } from './mutations'
import { asConnectorError } from './rpc'

const ok = (): Promise<WriteOutcome> => Promise.resolve({ ok: true })
const row = (connection_id: string) => ({ connection_id })

describe('disconnectConfirmed', () => {
  it('signs out only the confirmed accounts still present, never one added since', async () => {
    // Work went on the first try; Late connected after the confirmation was shown.
    const disconnect = vi.fn(ok)
    const outcome = await disconnectConfirmed(
      ['ca_work', 'ca_personal'],
      async () => [row('ca_personal'), row('ca_late')],
      disconnect
    )

    expect(outcome).toEqual({ ok: true })
    expect(disconnect.mock.calls).toEqual([['ca_personal']])

    // A lost answer for the last account: a fresh read without it is success, not a stale error.
    disconnect.mockClear()
    expect(await disconnectConfirmed(['ca_personal'], async () => [row('ca_late')], disconnect)).toEqual({ ok: true })
    expect(disconnect).not.toHaveBeenCalled()
  })

  it('fails without removing anything when the fresh inventory cannot be read', async () => {
    const disconnect = vi.fn(ok)
    const outcome = await disconnectConfirmed(
      ['ca_work'],
      () => Promise.reject(asConnectorError(new Error('offline'))),
      disconnect
    )

    expect(outcome.ok).toBe(false)
    expect(disconnect).not.toHaveBeenCalled()
  })
})
