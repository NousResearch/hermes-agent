// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $voiceConversationStartRequest } from '@/store/composer'
import { $gatewaySwitching } from '@/store/gateway-switch'
import type * as ProfileStore from '@/store/profile'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  markFreshSessionServed,
  newSessionInAgent,
  newSessionInProfile
} from '@/store/profile'
import { armWakeWord, releaseWakeForConnectionSwitch } from '@/store/wake-word'

import { routeWakeDetection, useWakeWordAutoArm } from './wake-routing'

// The chime needs WebAudio; jsdom has none. Its own module owns that guard.
vi.mock('@/lib/wake-sound', () => ({ playWakeSound: vi.fn() }))

vi.mock('@/store/wake-word', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  armWakeWord: vi.fn(async () => undefined),
  releaseWakeForConnectionSwitch: vi.fn()
}))

// The connection the agent on screen is served by.
const route = vi.hoisted(() => ({ connectionId: 'local' as null | string }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => route.connectionId
}))

// Opening another agent's new chat dials that agent's backend. Keep the real
// draft bookkeeping (requestFreshSession bumps $freshSessionRequest) and drop only the dial.
vi.mock('@/store/profile', async importOriginal => {
  const actual = await importOriginal<typeof ProfileStore>()

  return {
    ...actual,
    ensureGatewayProfile: vi.fn(async () => undefined),
    newSessionInAgent: vi.fn(() => actual.requestFreshSession()),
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
    route.connectionId = 'local'
    vi.mocked(newSessionInAgent).mockClear()
    vi.mocked(newSessionInProfile).mockClear()
  })

  it("starts voice only once the woken agent's new chat is open", async () => {
    // "Hey work" heard while the default agent is on screen. The composer still shows the
    // default agent's draft; a voice start consumed there is torn down the moment the work
    // agent's draft replaces it, so the user hears the chime and nothing listens.
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'work' })
    await flush()

    // Spoken, not clicked: it asks for no keyboard.
    expect(newSessionInProfile).toHaveBeenCalledWith('work', { byHand: false })
    expect($voiceConversationStartRequest.get()).toBe(before)

    markFreshSessionServed($freshSessionRequest.get())
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })

  it('calls in the chat already open for the agent on screen, like its call button', () => {
    // A fresh draft first raced the composer's start and produced a glitchy new chat; the wake
    // word now takes the call button's path, start_new_session or not.
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'default', start_new_session: true })

    expect(newSessionInProfile).not.toHaveBeenCalled()
    expect(newSessionInAgent).not.toHaveBeenCalled()
    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })

  it('opens the agent on the backend whose listener fired, not a same-named one on screen', async () => {
    // A second connection is on screen and also has a "default". The listener that heard
    // "hey hermes" belongs to the first backend: its Hermes opens, not the on-screen one.
    route.connectionId = 'conn-b'
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'default' }, 'local')
    await flush()

    expect(newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'local', profile: 'default' }, { byHand: false })
    expect(newSessionInProfile).not.toHaveBeenCalled()
    expect($voiceConversationStartRequest.get()).toBe(before)

    markFreshSessionServed($freshSessionRequest.get())
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })

  it('treats a local listener with no connection id as the local connection', () => {
    route.connectionId = null
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'default' }, 'local')

    expect(newSessionInAgent).not.toHaveBeenCalled()
    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })
})

describe('useWakeWordAutoArm', () => {
  it("releases the outgoing backend's ear as a connection switch begins, and re-arms once it settles", () => {
    vi.mocked(armWakeWord).mockClear()
    $gatewaySwitching.set(false)
    renderHook(() => useWakeWordAutoArm('open'))
    expect(armWakeWord).toHaveBeenCalledTimes(1)

    act(() => $gatewaySwitching.set(true))
    expect(releaseWakeForConnectionSwitch).toHaveBeenCalledTimes(1)
    expect(armWakeWord).toHaveBeenCalledTimes(1)

    act(() => $gatewaySwitching.set(false))
    expect(armWakeWord).toHaveBeenCalledTimes(2)
  })

  it('re-arms when a failed switch lowers the barrier in the same tick', () => {
    // beginGatewaySwitch's catch ends the switch synchronously: no render sees `switching`, so
    // an effect keyed on it never re-ran and the released ear stayed off.
    vi.mocked(armWakeWord).mockClear()
    vi.mocked(releaseWakeForConnectionSwitch).mockClear()
    $gatewaySwitching.set(false)
    renderHook(() => useWakeWordAutoArm('open'))

    act(() => {
      $gatewaySwitching.set(true)
      $gatewaySwitching.set(false)
    })

    expect(releaseWakeForConnectionSwitch).toHaveBeenCalledTimes(1)
    expect(armWakeWord).toHaveBeenCalledTimes(2)
  })
})
