import { beforeEach, describe, expect, it, vi } from 'vitest'

import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { billingCommands } from '../app/slash/commands/billing.js'
import { t } from '../i18n/runtime.js'

const billing = billingCommands[0]!

const buildCtx = (results: Record<string, unknown>) => {
  const sys = vi.fn()
  const rpc = vi.fn((method: string) => Promise.resolve(results[method]))

  const guarded =
    <T>(fn: (r: T) => void) =>
    (r: null | T) => {
      if (r) {
        fn(r)
      }
    }

  const ctx = {
    gateway: { rpc },
    guarded,
    guardedErr: vi.fn(),
    sid: 'sid-1',
    stale: () => false,
    transcript: { page: vi.fn(), panel: vi.fn(), sys }
  }

  const run = async (arg: string) => {
    billing.run(arg, ctx as any, 'billing')
    await rpc.mock.results[0]?.value
    await Promise.resolve()
    await Promise.resolve()
  }

  return { rpc, run, sys }
}

describe('/billing (TUI)', () => {
  beforeEach(() => resetOverlayState())

  it('bare and `topup` open the /topup overview; `upgrade` opens the plan screen', async () => {
    const balance = { balance_display: '$1.00', logged_in: true, ok: true }
    const plan = { logged_in: true, ok: true, portal_url: 'https://portal/billing' }

    for (const arg of ['', 'topup']) {
      resetOverlayState()
      const { run, rpc } = buildCtx({ 'billing.state': balance })
      await run(arg)
      expect(rpc).toHaveBeenCalledWith('billing.state', {})
      expect(getOverlayState().billing?.screen).toBe('overview')
    }

    const { run, rpc } = buildCtx({ 'subscription.state': plan })
    await run('upgrade')
    expect(rpc).toHaveBeenCalledWith('subscription.state', {})
    expect(getOverlayState().subscription?.screen).toBe('overview')
  })

  it('an unknown word prints the usage and opens nothing', async () => {
    const { run, rpc, sys } = buildCtx({})
    await run('upgarde')
    expect(sys).toHaveBeenCalledWith(t('slashCmd.topup.billingUsage'))
    expect(rpc).not.toHaveBeenCalled()
    expect(getOverlayState().billing).toBeNull()
  })

  it('an Object.prototype name prints the usage instead of crashing', async () => {
    for (const arg of ['constructor', '__proto__', 'toString']) {
      const { run, rpc, sys } = buildCtx({})
      await run(arg)
      expect(sys).toHaveBeenCalledWith(t('slashCmd.topup.billingUsage'))
      expect(rpc).not.toHaveBeenCalled()
    }
  })
})
