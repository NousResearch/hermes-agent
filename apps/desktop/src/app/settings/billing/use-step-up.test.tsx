import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { createElement, type PropsWithChildren } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const apiMocks = vi.hoisted(() => ({
  stepUp: vi.fn(),
  subscribeVerification: undefined as
    | undefined
    | ((listener: (payload: unknown) => void) => (() => void) | Promise<() => void>)
}))

const gatewayMock = vi.hoisted(() => {
  const handlers = new Map<string, Set<(event: unknown) => void>>()

  const gateway = {
    on: vi.fn((eventName: string, handler: (event: unknown) => void) => {
      let set = handlers.get(eventName)

      if (!set) {
        set = new Set()
        handlers.set(eventName, set)
      }

      set.add(handler)

      return () => set?.delete(handler)
    })
  }

  return {
    count: (eventName: string) => handlers.get(eventName)?.size ?? 0,
    emit: (eventName: string, event: unknown) => {
      handlers.get(eventName)?.forEach(handler => handler(event))
    },
    gateway,
    reset: () => {
      handlers.clear()
      gateway.on.mockClear()
    }
  }
})

vi.mock('@/store/gateway', async () => {
  const { atom } = (await vi.importActual('nanostores')) as { atom: (value: unknown) => unknown }

  return {
    $gateway: atom(gatewayMock.gateway)
  }
})

vi.mock('./api', () => ({
  useBillingApi: () => ({
    stepUp: apiMocks.stepUp,
    // Absent by default so the shared tests keep exercising the active-gateway fallback.
    get subscribeVerification() {
      return apiMocks.subscribeVerification
    }
  })
}))

import { $stepUpInFlight, useStepUpFlow } from './use-step-up'

function createWrapper(client: QueryClient) {
  return function wrapper({ children }: PropsWithChildren) {
    return createElement(QueryClientProvider, { client }, children)
  }
}

beforeEach(() => {
  apiMocks.stepUp.mockReset()
  apiMocks.subscribeVerification = undefined
  gatewayMock.reset()
})

afterEach(() => {
  vi.clearAllMocks()
})

describe('useStepUpFlow', () => {
  it('subscribes for verification, opens the verification URL, cleans up, and invalidates on completion', async () => {
    let resolveStepUp: (value: unknown) => void = () => {}

    const stepUpPromise = new Promise(resolve => {
      resolveStepUp = resolve
    })

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const invalidate = vi.spyOn(client, 'invalidateQueries')

    apiMocks.stepUp.mockReturnValue(stepUpPromise)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        openExternal: vi.fn()
      }
    })

    const { result, unmount } = renderHook(() => useStepUpFlow(), { wrapper: createWrapper(client) })

    act(() => {
      void result.current.start()
    })

    expect(result.current.phase).toBe('waiting')
    expect(gatewayMock.count('billing.step_up.verification')).toBe(1)

    act(() => {
      gatewayMock.emit('billing.step_up.verification', {
        payload: {
          user_code: 'ABCD-1234',
          verification_url: 'https://portal.nousresearch.com/device'
        },
        type: 'billing.step_up.verification'
      })
    })

    expect(result.current.phase).toBe('verifying')
    expect(result.current.verification).toEqual({
      code: 'ABCD-1234',
      url: 'https://portal.nousresearch.com/device'
    })

    result.current.openVerification()
    expect(window.hermesDesktop?.openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/device')

    await act(async () => {
      resolveStepUp({ data: { granted: true, ok: true }, ok: true })
      await stepUpPromise
    })

    await waitFor(() => {
      expect(invalidate).toHaveBeenCalledWith({ queryKey: ['billing', 'state'] })
      expect(invalidate).toHaveBeenCalledWith({ queryKey: ['billing', 'subscription'] })
    })

    unmount()
    expect(gatewayMock.count('billing.step_up.verification')).toBe(0)
  })

  it('listens on the api-scoped socket, not the window gateway, when the api owns a route', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { promise: stepUpPromise, resolve: resolveStepUp } = Promise.withResolvers<unknown>()

    apiMocks.stepUp.mockReturnValue(stepUpPromise)

    const release = vi.fn()
    let listener: ((payload: unknown) => void) | undefined
    apiMocks.subscribeVerification = handler => {
      listener = handler

      return release
    }

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        openExternal: vi.fn()
      }
    })

    const { result, unmount } = renderHook(() => useStepUpFlow(), { wrapper: createWrapper(client) })

    act(() => {
      void result.current.start()
    })

    await waitFor(() => {
      expect(listener).toBeDefined()
    })
    // A secondary/remote scope must not also subscribe the active primary.
    expect(gatewayMock.count('billing.step_up.verification')).toBe(0)

    act(() => {
      listener?.({
        user_code: 'ABCD-5678',
        verification_url: 'https://portal.nousresearch.com/device'
      })
    })

    expect(result.current.verification).toEqual({
      code: 'ABCD-5678',
      url: 'https://portal.nousresearch.com/device'
    })

    await act(async () => {
      resolveStepUp({ data: { granted: true, ok: true }, ok: true })
      await stepUpPromise
    })

    await waitFor(() => {
      expect(release).toHaveBeenCalled()
    })

    unmount()
  })

  it("one flow dismissing never resumes billing refetches during another flow's approval", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    let resolveStepUp: (value: unknown) => void = () => {}

    apiMocks.stepUp.mockReturnValue(new Promise(resolve => (resolveStepUp = resolve)))

    const owner = renderHook(() => useStepUpFlow(), { wrapper: createWrapper(client) })
    const other = renderHook(() => useStepUpFlow(), { wrapper: createWrapper(client) })

    act(() => {
      void owner.result.current.start()
    })
    expect($stepUpInFlight.get()).toBe(true)

    act(() => other.result.current.dismiss())
    expect($stepUpInFlight.get()).toBe(true)

    other.unmount()
    expect($stepUpInFlight.get()).toBe(true)

    await act(async () => resolveStepUp({ data: { granted: false, ok: true }, ok: true }))
    expect($stepUpInFlight.get()).toBe(false)
    owner.unmount()
  })
})
