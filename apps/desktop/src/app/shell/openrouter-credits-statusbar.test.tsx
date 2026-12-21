// @vitest-environment jsdom
import type { SessionAccountUsage } from '@hermes/shared'
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { useOpenRouterCreditsStatusbarItem } from './openrouter-credits-statusbar'

function usage(credit_balance_usd: number): SessionAccountUsage {
  return { provider: 'openrouter', credit_balance_usd, lines: [], nous_route: false }
}

describe('OpenRouter credits owner fencing', () => {
  it('keeps the old balance hidden throughout an OpenRouter → other provider → OpenRouter return', async () => {
    const pending: Array<(value: SessionAccountUsage) => void> = []
    const requestGateway = vi.fn(
      (_method: string) =>
        new Promise<SessionAccountUsage>(resolve => {
          pending.push(resolve)
        })
    )
    const { result, rerender } = renderHook(
      ({ enabled }: { enabled: boolean }) =>
        useOpenRouterCreditsStatusbarItem({
          enabled,
          ownerKey: JSON.stringify(['connection-a', 'profile-a', 0]),
          requestGateway: requestGateway as never,
          routeAuthorized: true,
          routeProfile: 'profile-a',
          routeRevision: 0,
          sessionId: 'shared-session-id',
          turnActive: false
        }),
      { initialProps: { enabled: true } }
    )

    await vi.waitFor(() => expect(pending).toHaveLength(1))
    await act(async () => pending[0](usage(11.11)))
    expect(result.current.label).toBe('OpenRouter · $11.11')

    rerender({ enabled: false })
    expect(result.current.hidden).toBe(true)
    rerender({ enabled: true })

    await vi.waitFor(() => expect(pending).toHaveLength(2))
    expect(result.current.hidden).toBe(true)
    expect(result.current.label).toBeUndefined()

    await act(async () => pending[1](usage(22.22)))
    expect(result.current.hidden).toBe(false)
    expect(result.current.label).toBe('OpenRouter · $22.22')
  })

  it('rejects a deferred old-owner response after a same-session-ID owner switch', async () => {
    let currentOwner = 'connection-a'
    const pending: Array<{ owner: string; resolve: (value: SessionAccountUsage) => void }> = []
    const requestGateway = vi.fn(
      (_method: string) =>
        new Promise<SessionAccountUsage>(resolve => {
          pending.push({ owner: currentOwner, resolve })
        })
    )
    const { result, rerender } = renderHook(
      ({ ownerKey }: { ownerKey: string }) =>
        useOpenRouterCreditsStatusbarItem({
          enabled: true,
          ownerKey,
          requestGateway: requestGateway as never,
          routeAuthorized: true,
          routeProfile: 'profile-a',
          routeRevision: 0,
          sessionId: 'shared-session-id',
          turnActive: false
        }),
      { initialProps: { ownerKey: JSON.stringify(['connection-a', 'profile-a', 0]) } }
    )
    const chip = () => result.current

    await vi.waitFor(() => expect(pending).toHaveLength(1))
    currentOwner = 'connection-b'
    rerender({ ownerKey: JSON.stringify(['connection-b', 'profile-b', 1]) })

    expect(chip().hidden).toBe(true)
    await act(async () => pending[0].resolve(usage(11.11)))
    expect(chip().hidden).toBe(true)
    expect(chip().label).toBeUndefined()

    await vi.waitFor(() => expect(pending).toHaveLength(2))
    await act(async () => pending[1].resolve(usage(22.22)))

    expect(pending.map(call => call.owner)).toEqual(['connection-a', 'connection-b'])
    expect(chip().hidden).toBe(false)
    expect(chip().label).toBe('OpenRouter · $22.22')
  })
})
