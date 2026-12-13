// @vitest-environment jsdom
import { afterEach, describe, expect, it, type Mock, vi } from 'vitest'

import { hermesApi, setApiRequestConnection } from '@/api/client'

import { beginGatewaySwitch, endGatewaySwitch, registerGatewayScopedReset } from './gateway-switch'

const originalDesktop = window.hermesDesktop
const disposers: Array<() => void> = []

afterEach(() => {
  while (disposers.length > 0) {
    disposers.pop()?.()
  }

  endGatewaySwitch()
  setApiRequestConnection(null)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: originalDesktop, writable: true })
})

function installMockApi(api: Mock) {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api }, writable: true })
}

function registerTestReset(id: string, reset: () => void): () => void {
  const dispose = registerGatewayScopedReset(id, reset)
  disposers.push(dispose)

  return dispose
}

describe('registerGatewayScopedReset', () => {
  it('runs every registered reset synchronously inside beginGatewaySwitch', () => {
    const calls: string[] = []
    registerTestReset('registry-first', () => calls.push('first'))
    registerTestReset('registry-second', () => calls.push('second'))

    const token = beginGatewaySwitch()

    expect(calls).toEqual(['first', 'second'])
    endGatewaySwitch(token)
  })

  it('keeps one handler per id and does not let a stale disposer remove a newer handler', () => {
    const calls: string[] = []
    const disposeFirst = registerTestReset('registry-replaced', () => calls.push('old'))
    registerTestReset('registry-replaced', () => calls.push('new'))

    disposeFirst()

    const token = beginGatewaySwitch()

    expect(calls).toEqual(['new'])
    endGatewaySwitch(token)
  })

  it('removes its handler once disposed', () => {
    const reset = vi.fn()
    const dispose = registerTestReset('registry-disposed', reset)

    dispose()

    const token = beginGatewaySwitch()

    expect(reset).not.toHaveBeenCalled()
    endGatewaySwitch(token)
  })

  it('isolates a throwing reset handler so subsequent resets still run and beginGatewaySwitch succeeds', () => {
    const calls: string[] = []
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    try {
      registerTestReset('registry-throws', () => {
        calls.push('boom')
        throw new Error('handler blew up')
      })
      registerTestReset('registry-after-throw', () => calls.push('survived'))

      const token = beginGatewaySwitch()

      expect(calls).toEqual(['boom', 'survived'])
      expect(errorSpy).toHaveBeenCalledTimes(1)
      endGatewaySwitch(token)
    } finally {
      errorSpy.mockRestore()
    }
  })
})

describe('callApiCoalesced across a gateway switch', () => {
  it('does not coalesce an in-flight GET with a GET started after the switch', async () => {
    const first = Promise.withResolvers<{ ok: boolean }>()
    const second = Promise.withResolvers<{ ok: boolean }>()
    const api = vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    installMockApi(api)

    const before = hermesApi<{ ok: boolean }>({ path: '/api/profiles' })
    const token = beginGatewaySwitch()
    const after = hermesApi<{ ok: boolean }>({ path: '/api/profiles' })

    expect(api).toHaveBeenCalledTimes(2)

    first.resolve({ ok: true })
    second.resolve({ ok: false })

    expect(await before).toEqual({ ok: true })
    expect(await after).toEqual({ ok: false })
    expect(api).toHaveBeenCalledTimes(2)

    endGatewaySwitch(token)
  })
})
