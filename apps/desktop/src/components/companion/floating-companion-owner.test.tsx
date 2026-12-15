import { act, cleanup, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { notifyCompanionChanged, setChangeEventsAvailable } from '@/store/live-sync'
import { $companionInfo, setCompanionInfo } from '@/store/companion'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, pinNewChatProfile } from '@/store/profile'
import { $gatewayState, $selectedStoredSessionId, setConnection } from '@/store/session'

import { FloatingCompanion } from './floating-companion'

const requests = vi.hoisted(() => {
  const state = {
    calls: [] as Array<{ method: string; profile: unknown }>,
    // Stable like the real hook's `requestGateway` (a fresh closure per render would re-run the pull effect).
    request: async (method: string, params: { profile?: string } = {}): Promise<unknown> => {
      state.calls.push({ method, profile: params.profile })

      return params.profile === 'bravo' ? state.bravo : { enabled: false }
    },
    bravo: null as unknown
  }

  return state
})

const BRAVO = {
  displayName: 'Bravo pup',
  enabled: true,
  frameH: 208,
  frameW: 192,
  scale: 0.33,
  slug: 'bravo-companion',
  spritesheetBase64: 'stub',
  spritesheetRevision: '1:1'
}

requests.bravo = BRAVO

// Each agent's backend answer: the window agent's companion is off, bravo's is on.
vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway: requests.request })
}))
vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'dark' }) }))
vi.mock('@/components/companion/companion-sprite', () => ({
  CompanionSprite: () => <canvas aria-label="companion" />,
  roamWalkRow: () => ({ mirror: false, row: undefined })
}))

describe('FloatingCompanion treats companion.changed as a refresh hint for the shown agent (HADESK-675)', () => {
  afterEach(() => {
    cleanup()
    requests.calls = []
    setCompanionInfo({ enabled: false })
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    $selectedStoredSessionId.set(null)
    $activeGatewayProfile.set('default')
    $gatewayState.set('idle')
    setChangeEventsAvailable(false)
    setConnection(null)
  })

  it("fetches another agent's companion after the window agent broadcast enabled=false", async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setChangeEventsAvailable(true)
    $gatewayState.set('open')
    // The backend's own (window) agent turned its companion off; the payload names no profile.
    notifyCompanionChanged({ enabled: false })

    render(
      <MemoryRouter>
        <FloatingCompanion />
      </MemoryRouter>
    )

    act(() => {
      pinNewChatProfile('bravo')
    })

    await waitFor(() => expect($companionInfo.get().slug).toBe('bravo-companion'))
    expect(requests.calls.some(call => call.method === 'companion.info' && call.profile === 'bravo')).toBe(true)
  })

  it('a saved enabled=false broadcast does not hide the next window agent after a rail switch', async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setChangeEventsAvailable(true)
    $gatewayState.set('open')
    notifyCompanionChanged({ enabled: false })

    render(
      <MemoryRouter>
        <FloatingCompanion />
      </MemoryRouter>
    )

    act(() => {
      $activeGatewayProfile.set('bravo')
    })

    await waitFor(() => expect($companionInfo.get().slug).toBe('bravo-companion'))
  })

  it("still clears the shown companion when the window agent's own companion is turned off", async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setChangeEventsAvailable(true)
    $gatewayState.set('open')
    setCompanionInfo({ ...BRAVO, slug: 'dot', displayName: 'Dot' })

    render(
      <MemoryRouter>
        <FloatingCompanion />
      </MemoryRouter>
    )

    act(() => notifyCompanionChanged({ enabled: false }))

    await waitFor(() => expect($companionInfo.get().enabled).toBe(false))
  })
})
