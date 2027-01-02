// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { playWakeSound } from '@/lib/wake-sound'
import { $voiceConversationStartRequest } from '@/store/composer'
import { $gatewaySwitching } from '@/store/gateway-switch'
import type * as ProfileStore from '@/store/profile'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  ensureGatewayProfile,
  markFreshSessionServed,
  newSessionInAgent,
  newSessionInProfile
} from '@/store/profile'
import { armWakeWord, releaseWakeForConnectionSwitch } from '@/store/wake-word'

import { routeWakeDetection, useWakeWordAutoArm } from './wake-routing'

const wakeMocks = vi.hoisted(() => ({
  releaseWakeUtteranceOffer: vi.fn(() => true),
  resumeWakeAfterVoice: vi.fn(async () => undefined),
  stopClientCapture: vi.fn(),
  wakeUtteranceHandoffPhase: vi.fn((): 'absent' | 'claimed' | 'offered' | 'recording' => 'absent')
}))

// The chime needs WebAudio; jsdom has none. Its own module owns that guard.
vi.mock('@/lib/wake-sound', () => ({ playWakeSound: vi.fn() }))

vi.mock('@/store/wake-word', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  armWakeWord: vi.fn(async () => undefined),
  releaseWakeForConnectionSwitch: vi.fn(),
  releaseWakeUtteranceOffer: wakeMocks.releaseWakeUtteranceOffer,
  resumeWakeAfterVoice: wakeMocks.resumeWakeAfterVoice,
  stopClientCapture: wakeMocks.stopClientCapture,
  wakeUtteranceHandoffPhase: wakeMocks.wakeUtteranceHandoffPhase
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
    vi.mocked(ensureGatewayProfile).mockReset()
    vi.mocked(ensureGatewayProfile).mockResolvedValue(undefined)
    vi.mocked(newSessionInAgent).mockClear()
    vi.mocked(newSessionInProfile).mockClear()
    wakeMocks.releaseWakeUtteranceOffer.mockReset()
    wakeMocks.releaseWakeUtteranceOffer.mockReturnValue(true)
    wakeMocks.resumeWakeAfterVoice.mockClear()
    wakeMocks.stopClientCapture.mockClear()
    wakeMocks.wakeUtteranceHandoffPhase.mockReset()
    wakeMocks.wakeUtteranceHandoffPhase.mockReturnValue('absent')
    vi.mocked(playWakeSound).mockClear()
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

    // The profile switch landed: the active route now serves the woken agent.
    $activeGatewayProfile.set('work')
    markFreshSessionServed($freshSessionRequest.get())
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before + 1)
  })

  it('waits for the agent switch itself before checking the owner — a wake for another agent is not dropped', async () => {
    // The regression: freshSessionServed() resolved 45–180 ms before
    // $activeGatewayProfile changed, so startVoiceOnOwner compared the OLD
    // agent, saw a mismatch, and abandoned the wake meant for the agent being
    // switched to. The owner check must wait for the switch to land.
    const before = $voiceConversationStartRequest.get()
    let finishSwitch: () => void = () => undefined

    vi.mocked(newSessionInProfile).mockImplementationOnce(
      () => new Promise<void>(resolve => (finishSwitch = resolve))
    )

    routeWakeDetection({ profile: 'work' })
    await flush()

    // The draft is served while the switch has not landed yet: still waiting.
    markFreshSessionServed($freshSessionRequest.get())
    await flush()
    expect($voiceConversationStartRequest.get()).toBe(before)

    // The switch lands, and only then does voice start on the woken agent.
    $activeGatewayProfile.set('work')
    finishSwitch()
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before + 1)
    expect(wakeMocks.releaseWakeUtteranceOffer).not.toHaveBeenCalled()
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

  it("opens the agent on the backend whose listener fired, not a same-named one on screen", async () => {
    // A second connection is on screen and also has a "default". The listener that heard
    // "hey hermes" belongs to the first backend: its Hermes opens, not the on-screen one.
    route.connectionId = 'conn-b'
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'default' }, 'local')
    await flush()

    expect(newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'local', profile: 'default' }, { byHand: false })
    expect(newSessionInProfile).not.toHaveBeenCalled()
    expect($voiceConversationStartRequest.get()).toBe(before)

    // The new chat on the listener's backend is now the active route.
    route.connectionId = 'local'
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

  it('does not start voice and releases the wake offer when the profile switch fails', async () => {
    vi.mocked(ensureGatewayProfile).mockRejectedValueOnce(new Error('switch failed'))
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'work', start_new_session: false })
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before)
    expect(wakeMocks.releaseWakeUtteranceOffer).toHaveBeenCalledOnce()
    expect(wakeMocks.resumeWakeAfterVoice).not.toHaveBeenCalled()
  })

  it('re-arms the ear when a failed switch had no client handoff to release', async () => {
    vi.mocked(ensureGatewayProfile).mockRejectedValueOnce(new Error('switch failed'))
    wakeMocks.releaseWakeUtteranceOffer.mockReturnValueOnce(false)
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'work', start_new_session: false })
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before)
    expect(wakeMocks.releaseWakeUtteranceOffer).toHaveBeenCalledOnce()
    expect(wakeMocks.resumeWakeAfterVoice).toHaveBeenCalledOnce()
  })

  it('does not start voice when a resolved switch landed on another route', async () => {
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'work', start_new_session: false })
    await flush()

    // ensureGatewayProfile resolved, but the active route is still `default`.
    expect($voiceConversationStartRequest.get()).toBe(before)
    expect(wakeMocks.releaseWakeUtteranceOffer).toHaveBeenCalledOnce()
  })

  it('releases the wake offer when a new-session wake serves another owner', async () => {
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'work' })
    await flush()
    markFreshSessionServed($freshSessionRequest.get())
    await flush()

    expect($voiceConversationStartRequest.get()).toBe(before)
    expect(wakeMocks.releaseWakeUtteranceOffer).toHaveBeenCalledOnce()
  })

  it.each(['offered', 'claimed', 'recording'] as const)(
    'ignores a duplicate wake while the handoff is %s',
    async phase => {
      wakeMocks.wakeUtteranceHandoffPhase.mockReturnValue(phase)
      const before = $voiceConversationStartRequest.get()

      routeWakeDetection({ profile: 'work' })
      await flush()

      expect($voiceConversationStartRequest.get()).toBe(before)
      expect(newSessionInProfile).not.toHaveBeenCalled()
      expect(newSessionInAgent).not.toHaveBeenCalled()
      expect(wakeMocks.stopClientCapture).not.toHaveBeenCalled()
      expect(playWakeSound).not.toHaveBeenCalled()
      expect(wakeMocks.releaseWakeUtteranceOffer).not.toHaveBeenCalled()
    }
  )

  it('uses the stop-and-start fallback only when no client handoff exists', () => {
    const before = $voiceConversationStartRequest.get()

    routeWakeDetection({ profile: 'default' })

    expect(wakeMocks.stopClientCapture).toHaveBeenCalledOnce()
    expect(playWakeSound).toHaveBeenCalledOnce()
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
