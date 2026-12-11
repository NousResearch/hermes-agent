// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $voiceConversationStartRequest } from '@/store/composer'
import type * as ProfileStore from '@/store/profile'
import { $activeGatewayProfile, $freshSessionRequest, markFreshSessionServed } from '@/store/profile'

import { routeWakeDetection } from './wake-routing'

// The chime needs WebAudio; jsdom has none. Its own module owns that guard.
vi.mock('@/lib/wake-sound', () => ({ playWakeSound: vi.fn() }))

// Opening another agent's new chat dials that agent's backend. Keep the real
// draft bookkeeping (requestFreshSession bumps $freshSessionRequest) and drop only the dial.
vi.mock('@/store/profile', async importOriginal => {
  const actual = await importOriginal<typeof ProfileStore>()

  return {
    ...actual,
    ensureGatewayProfile: vi.fn(async () => undefined),
    newSessionInProfile: vi.fn((name: string) => {
      actual.$newChatProfile.set(actual.normalizeProfileKey(name))
      actual.requestFreshSession()
    })
  }
})

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

describe('routeWakeDetection', () => {
  beforeEach(() => {
    $activeGatewayProfile.set('default')
  })

  it("starts voice only once the woken agent's new chat is open", async () => {
    // "Hey work" heard while the default agent is on screen. The composer still shows the
    // default agent's draft; a voice start consumed there is torn down the moment the work
    // agent's draft replaces it, so the user hears the chime and nothing listens.
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'work' }, vi.fn())
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before)

    markFreshSessionServed($freshSessionRequest.get())
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })

  it("starts voice at once for the agent that is already on screen", () => {
    const startFreshSessionDraft = vi.fn()
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'default' }, startFreshSessionDraft)

    expect(startFreshSessionDraft).toHaveBeenCalledTimes(1)
    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })
})
