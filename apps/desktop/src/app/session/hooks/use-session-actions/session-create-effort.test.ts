// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/store/gateway', () => ({ activeGatewayConnectionId: () => 'studio', requestGatewayForAgent: vi.fn() }))

vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: atom('default'),
  $newChatProfile: atom<null | string>(null),
  ambientNewChatProfile: () => 'default',
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined),
  normalizeProfileKey: (profile: string) => profile,
  resolveNewChatOwnerRoute: () => null
}))

import { setComposerReasoningEffort } from '@/store/composer-reasoning-effort'
import { setComposerSelectionOwner } from '@/store/session'

import { desktopSessionCreateParams } from './session-create-request'

describe('desktopSessionCreateParams reasoning effort', () => {
  afterEach(() => {
    setComposerSelectionOwner('studio', 'project')
    setComposerReasoningEffort('')
    setComposerSelectionOwner('studio', 'default')
    setComposerReasoningEffort('')
  })

  // An effort sent here is the chat's own choice and turns adaptive reasoning off for it, so a pick
  // made for one agent must not reach a chat of another, whichever agent is in front.
  it("sends a chat the pick of its own owner, never the foreground owner's", async () => {
    const foreground = { connectionId: 'studio', profile: 'default' }
    const otherProfile = { connectionId: 'studio', profile: 'project' }
    const otherConnection = { connectionId: 'laptop', profile: 'default' }

    setComposerSelectionOwner('studio', 'default')
    setComposerReasoningEffort('xhigh')
    expect(await desktopSessionCreateParams('/w', foreground)).toMatchObject({ reasoning_effort: 'xhigh' })
    expect(await desktopSessionCreateParams('/w', otherProfile)).not.toHaveProperty('reasoning_effort')
    expect(await desktopSessionCreateParams('/w', otherConnection)).not.toHaveProperty('reasoning_effort')

    setComposerSelectionOwner('studio', 'project')
    setComposerReasoningEffort('low')
    setComposerSelectionOwner('studio', 'default')
    expect(await desktopSessionCreateParams('/w', otherProfile)).toMatchObject({ reasoning_effort: 'low' })
  })
})
