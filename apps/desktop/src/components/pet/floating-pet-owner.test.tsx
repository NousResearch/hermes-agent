import { act, cleanup, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { notifyPetChanged, setChangeEventsAvailable } from '@/store/live-sync'
import { $petInfo, setPetInfo } from '@/store/pet'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, pinNewChatProfile } from '@/store/profile'
import { $gatewayState, $selectedStoredSessionId, setConnection } from '@/store/session'

import { FloatingPet } from './floating-pet'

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
  slug: 'bravo-pet',
  spritesheetBase64: 'stub',
  spritesheetRevision: '1:1'
}

requests.bravo = BRAVO

// Each agent's backend answer: the window agent's pet is off, bravo's is on.
vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway: requests.request })
}))
vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'dark' }) }))
vi.mock('@/components/pet/pet-sprite', () => ({
  PetSprite: () => <canvas aria-label="pet" />,
  roamWalkRow: () => ({ mirror: false, row: undefined })
}))

describe('FloatingPet treats pet.changed as a refresh hint for the shown agent (HADESK-675)', () => {
  afterEach(() => {
    cleanup()
    requests.calls = []
    setPetInfo({ enabled: false })
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    $selectedStoredSessionId.set(null)
    $activeGatewayProfile.set('default')
    $gatewayState.set('idle')
    setChangeEventsAvailable(false)
    setConnection(null)
  })

  it("fetches another agent's pet after the window agent broadcast enabled=false", async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setChangeEventsAvailable(true)
    $gatewayState.set('open')
    // The backend's own (window) agent turned its pet off; the payload names no profile.
    notifyPetChanged({ enabled: false })

    render(
      <MemoryRouter>
        <FloatingPet />
      </MemoryRouter>
    )

    act(() => {
      pinNewChatProfile('bravo')
    })

    await waitFor(() => expect($petInfo.get().slug).toBe('bravo-pet'))
    expect(requests.calls.some(call => call.method === 'pet.info' && call.profile === 'bravo')).toBe(true)
  })

  it('a saved enabled=false broadcast does not hide the next window agent after a rail switch', async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setChangeEventsAvailable(true)
    $gatewayState.set('open')
    notifyPetChanged({ enabled: false })

    render(
      <MemoryRouter>
        <FloatingPet />
      </MemoryRouter>
    )

    act(() => {
      $activeGatewayProfile.set('bravo')
    })

    await waitFor(() => expect($petInfo.get().slug).toBe('bravo-pet'))
  })

  it("still clears the shown pet when the window agent's own pet is turned off", async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setChangeEventsAvailable(true)
    $gatewayState.set('open')
    setPetInfo({ ...BRAVO, slug: 'dot', displayName: 'Dot' })

    render(
      <MemoryRouter>
        <FloatingPet />
      </MemoryRouter>
    )

    act(() => notifyPetChanged({ enabled: false }))

    await waitFor(() => expect($petInfo.get().enabled).toBe(false))
  })
})
