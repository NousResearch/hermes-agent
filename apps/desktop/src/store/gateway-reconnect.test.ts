import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { deferred } from '@/test/deferred'

import {
  reconnectGateway,
  recoverRegisteredPrimaryGateway,
  registerGatewayReconnect,
  registerPrimaryGatewayRecovery
} from './gateway-reconnect'

const disposers: Array<() => void> = []
const initialEpoch = $gatewayActivationEpoch.get()

afterEach(() => {
  while (disposers.length > 0) {
    disposers.pop()?.()
  }

  $gatewayActivationEpoch.set(initialEpoch)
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

  it('dials the newly activated route instead of joining the previous route’s dial', async () => {
    const first = deferred()
    const seenEpochs: number[] = []
    const handler = vi.fn(() => {
      seenEpochs.push($gatewayActivationEpoch.get())

      return seenEpochs.length === 1 ? first.promise : undefined
    })
    disposers.push(registerGatewayReconnect(handler))

    const epoch = $gatewayActivationEpoch.get()
    const beforeSwitch = reconnectGateway()
    await Promise.resolve()

    $gatewayActivationEpoch.set(epoch + 1)
    const afterSwitch = reconnectGateway()
    await Promise.resolve()
    first.resolve()
    await Promise.all([beforeSwitch, afterSwitch])

    expect(seenEpochs).toEqual([epoch, epoch + 1])
  })

  it('does not hand the new route a rejection from the previous route’s dial', async () => {
    const first = deferred()
    const staleError = new Error('old route dial failed')
    const handler = vi.fn().mockReturnValueOnce(first.promise).mockResolvedValue(undefined)
    disposers.push(registerGatewayReconnect(handler))

    const epoch = $gatewayActivationEpoch.get()
    const beforeSwitch = reconnectGateway()
    await Promise.resolve()

    $gatewayActivationEpoch.set(epoch + 1)
    const afterSwitch = reconnectGateway()

    first.reject(staleError)

    await expect(beforeSwitch).rejects.toBe(staleError)
    await expect(afterSwitch).resolves.toBeUndefined()
    expect(handler).toHaveBeenCalledTimes(2)
  })

  it('dials a replacement handler while the previous registration is still pending', async () => {
    const first = deferred()
    const stale = vi.fn(() => first.promise)
    const current = vi.fn()
    disposers.push(registerGatewayReconnect(stale))

    const pendingStale = reconnectGateway()
    await Promise.resolve()
    expect(stale).toHaveBeenCalledOnce()

    disposers.push(registerGatewayReconnect(current))
    const pendingCurrent = reconnectGateway()
    await Promise.resolve()
    const currentDials = current.mock.calls.length

    first.resolve()
    await Promise.all([pendingStale, pendingCurrent])

    expect(currentDials).toBe(1)
  })

  it('keeps joining the dial in force after a superseded route’s dial settles late', async () => {
    const first = deferred()
    const second = deferred()
    const handler = vi
      .fn()
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(second.promise)
      .mockResolvedValue(undefined)
    disposers.push(registerGatewayReconnect(handler))

    const epoch = $gatewayActivationEpoch.get()
    const beforeSwitch = reconnectGateway()
    await Promise.resolve()

    $gatewayActivationEpoch.set(epoch + 1)
    const afterSwitch = reconnectGateway()
    await Promise.resolve()
    const dialsForNewRoute = handler.mock.calls.length

    first.resolve()
    await beforeSwitch

    const joined = reconnectGateway()
    await Promise.resolve()
    const joinedInForce = joined === afterSwitch
    const dialsWhileNewPending = handler.mock.calls.length

    second.resolve()
    await Promise.all([afterSwitch, joined])

    await reconnectGateway()

    expect(dialsForNewRoute).toBe(2)
    expect(joinedInForce).toBe(true)
    expect(dialsWhileNewPending).toBe(2)
    expect(handler).toHaveBeenCalledTimes(3)
  })

  it('still queues a same-route forced retry behind the pending dial', async () => {
    const first = deferred()
    const handler = vi.fn().mockReturnValueOnce(first.promise).mockResolvedValue(undefined)
    disposers.push(registerGatewayReconnect(handler))

    const before = reconnectGateway()
    const queued = reconnectGateway({ forceRevalidate: true })
    await Promise.resolve()
    expect(handler).toHaveBeenCalledTimes(1)

    first.resolve()
    await expect(queued).resolves.toBeUndefined()
    expect(handler).toHaveBeenCalledTimes(2)
    await before
  })

  it('dials the route applied mid-switch instead of the socket it replaced', async () => {
    const socketA = {}
    const socketB = {}
    let serving: unknown = socketA
    const first = deferred()
    const dialled: unknown[] = []
    const handler = vi.fn(() => {
      dialled.push(serving)

      return dialled.length === 1 ? first.promise : undefined
    })
    disposers.push(registerGatewayReconnect(handler, () => serving))

    const epoch = $gatewayActivationEpoch.get()
    const beforeSwitch = reconnectGateway()
    await Promise.resolve()

    // The switch is requested here: the epoch moves, the serving socket does not.
    $gatewayActivationEpoch.set(epoch + 1)
    expect(reconnectGateway()).toBe(beforeSwitch)

    // applyActive() finally swaps the active socket.
    serving = socketB
    const afterSwitch = reconnectGateway()
    await Promise.resolve()

    expect(dialled).toEqual([socketA, socketB])

    first.reject(new Error('socket A dial failed'))

    await expect(beforeSwitch).rejects.toThrow('socket A dial failed')
    await expect(afterSwitch).resolves.toBeUndefined()
  })

  it('keeps one dial while the socket already serving is re-selected', async () => {
    const socket = {}
    const first = deferred()
    const handler = vi.fn(() => first.promise)
    disposers.push(registerGatewayReconnect(handler, () => socket))

    const epoch = $gatewayActivationEpoch.get()
    const dial = reconnectGateway()
    await Promise.resolve()

    // Re-selecting the route in force (or a switch away that never applies)
    // bumps the epoch while this same socket keeps serving.
    $gatewayActivationEpoch.set(epoch + 1)
    expect(reconnectGateway()).toBe(dial)

    const queued = reconnectGateway({ forceRevalidate: true })
    await Promise.resolve()
    expect(handler).toHaveBeenCalledTimes(1)

    first.resolve()
    await expect(queued).resolves.toBeUndefined()
    expect(handler).toHaveBeenCalledTimes(2)
    await dial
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
