import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'

import {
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
})
