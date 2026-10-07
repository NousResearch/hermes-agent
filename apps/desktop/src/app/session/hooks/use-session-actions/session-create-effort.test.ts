import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/store/gateway', () => ({ activeGatewayConnectionId: () => 'studio', requestGatewayForAgent: vi.fn() }))

vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: atom('default'),
  $newChatProfile: atom<null | string>(null),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined),
  normalizeProfileKey: (profile: string) => profile,
  resolveNewChatOwnerRoute: () => null
}))

import { setCurrentReasoningEffort, setDefaultReasoningEffort } from '@/store/session'

import { desktopSessionCreateParams } from './session-create-request'

// The composer is seeded from the profile default: shipping that seed would make every new
// chat an explicit pick (adaptive reasoning off, per-model reasoning_overrides clobbered).
describe('desktopSessionCreateParams reasoning effort', () => {
  afterEach(() => {
    setCurrentReasoningEffort('')
    setDefaultReasoningEffort('')
  })

  it('omits an effort that only mirrors the profile default', async () => {
    setDefaultReasoningEffort('high')
    setCurrentReasoningEffort('high')

    expect(await desktopSessionCreateParams('/w')).not.toHaveProperty('reasoning_effort')
  })

  // Only the destination gateway can refuse Persistent for the picked model (and the create then
  // retries with that model's level): inheriting it instead runs it as Max on such a route.
  it('ships a Persistent default for the gateway to judge', async () => {
    setDefaultReasoningEffort('persistent')
    setCurrentReasoningEffort('persistent')

    expect(await desktopSessionCreateParams('/w')).toMatchObject({ reasoning_effort: 'persistent' })
  })

  it('ships a distinct pick', async () => {
    setDefaultReasoningEffort('high')
    setCurrentReasoningEffort('low')

    expect(await desktopSessionCreateParams('/w')).toMatchObject({ reasoning_effort: 'low' })
  })

  // The composer effort is reseeded per foreground owner: before another owner's chat is
  // activated it is still the outgoing owner's, so it must not pin that chat.
  it('ships a distinct pick only to a chat of the foreground owner', async () => {
    setDefaultReasoningEffort('medium')
    setCurrentReasoningEffort('xhigh')

    const otherProfile = { connectionId: 'studio', profile: 'project' }
    const otherConnection = { connectionId: 'laptop', profile: 'default' }
    const foreground = { connectionId: 'studio', profile: 'default' }

    expect(await desktopSessionCreateParams('/w', otherProfile)).not.toHaveProperty('reasoning_effort')
    expect(await desktopSessionCreateParams('/w', otherConnection)).not.toHaveProperty('reasoning_effort')
    expect(await desktopSessionCreateParams('/w', foreground)).toMatchObject({ reasoning_effort: 'xhigh' })
  })
})
