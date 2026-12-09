// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'
import type { HermesGateway } from '@/hermes'

import {
  reconnectAction,
  reconnectGateway,
  recoverRegisteredPrimaryGateway,
  registerGatewayReconnect,
  registerPrimaryGatewayRecovery
} from './gateway-reconnect'

const disposers: Array<() => void> = []

afterEach(() => {
  while (disposers.length > 0) {
    disposers.pop()?.()
  }

  clearNotifications()
})

describe('gateway reconnect controller', () => {
  it('coalesces repeated requests onto one active reconnect', async () => {
    let finish: (() => void) | undefined

    const handler = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<void>(resolve => {
            finish = resolve
          })
      )
      .mockResolvedValueOnce(undefined)

    disposers.push(registerGatewayReconnect(handler))

    const first = reconnectGateway()
    const second = reconnectGateway()

    expect(second).toBe(first)
    await Promise.resolve()
    expect(handler).toHaveBeenCalledTimes(1)

    finish?.()
    await first

    await reconnectGateway()
    expect(handler).toHaveBeenCalledTimes(2)
  })

  it('only lets the current registration remove itself', async () => {
    const stale = vi.fn()
    const current = vi.fn()
    const disposeStale = registerGatewayReconnect(stale)
    disposers.push(registerGatewayReconnect(current))

    disposeStale()
    await reconnectGateway()

    expect(stale).not.toHaveBeenCalled()
    expect(current).toHaveBeenCalledOnce()
  })

  it('rejects when the gateway boot owner is not mounted', async () => {
    await expect(reconnectGateway()).rejects.toThrow()
  })

  it('registers and disposes primary gateway recovery per gateway instance', async () => {
    const gatewayA = {} as HermesGateway
    const gatewayB = {} as HermesGateway
    const stale = vi.fn(async () => ({ gateway: null, reauthError: null }))
    const current = vi.fn(async () => ({ gateway: gatewayA, reauthError: null }))

    expect(recoverRegisteredPrimaryGateway(gatewayA)).toBeNull()

    const disposeStale = registerPrimaryGatewayRecovery(gatewayA, stale)
    const disposeCurrent = registerPrimaryGatewayRecovery(gatewayA, current)
    disposers.push(disposeCurrent)

    disposeStale()
    await expect(recoverRegisteredPrimaryGateway(gatewayA)).resolves.toEqual({
      gateway: gatewayA,
      reauthError: null
    })
    expect(stale).not.toHaveBeenCalled()
    expect(current).toHaveBeenCalledOnce()
    expect(recoverRegisteredPrimaryGateway(gatewayB)).toBeNull()

    disposeCurrent()
    expect(recoverRegisteredPrimaryGateway(gatewayA)).toBeNull()
  })

  it('clears a wedged in-flight attempt when a new boot owner registers (#164424)', async () => {
    const wedged = vi.fn(() => new Promise<void>(() => undefined))
    const fresh = vi.fn().mockResolvedValue(undefined)

    disposers.push(registerGatewayReconnect(wedged))
    void reconnectGateway()
    await Promise.resolve()
    expect(wedged).toHaveBeenCalledOnce()

    // Re-mounting the boot owner installs a fresh handler and must not stay
    // trapped behind the unmounted owner's unsettled promise.
    disposers.push(registerGatewayReconnect(fresh))
    await reconnectGateway()
    expect(fresh).toHaveBeenCalledOnce()
  })

  it('reconnectAction surfaces an error toast instead of swallowing rejections (#164424)', async () => {
    const action = reconnectAction()
    action.onClick()

    await vi.waitFor(() => {
      const errorToast = $notifications.get().find(entry => entry.kind === 'error')
      expect(errorToast).toBeTruthy()
      expect(errorToast?.message).toMatch(/unavailable/i)
    })
  })
})
