// @vitest-environment jsdom
// Check completion cue ownership races without opening a real audio device.
import { afterEach, expect, it, vi } from 'vitest'

import { getAudioContext } from '@/lib/audio-context'
import { disposeActiveBrowserClientLogs } from '@/lib/browser-client-logs'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import {
  $completionSoundVariantId,
  $completionSoundWhen,
  DEFAULT_COMPLETION_SOUND_VARIANT_ID,
  NO_COMPLETION_SOUND_VARIANT_ID
} from '@/store/completion-sound'
import { $hapticsMuted, setHapticsMuted } from '@/store/haptics'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { playCompletionSound, previewCompletionSound } from './completion-sound'

vi.mock('@/lib/audio-context', () => ({ getAudioContext: vi.fn(() => null) }))

const original = window.hermesDesktop

afterEach(() => {
  window.hermesDesktop = original
  setHapticsMuted(false)
  $completionSoundVariantId.set(DEFAULT_COMPLETION_SOUND_VARIANT_ID)
  $completionSoundWhen.set('always')
  vi.clearAllMocks()
})

it('rechecks mute after ownership resolves, including a failed claim and a later retry', async () => {
  for (const fail of [false, true]) {
    let resolve!: (owns: boolean) => void
    let reject!: (error: Error) => void

    const pending = new Promise<boolean>((yes, no) => {
      resolve = yes
      reject = no
    })

    const claim = vi.fn(() => pending)
    window.hermesDesktop = { ...original, claimAmbientCue: claim }
    setHapticsMuted(false)
    playCompletionSound('session')
    expect(claim).toHaveBeenCalledWith('sound:session', false)
    setHapticsMuted(true)

    if (fail) {
      reject(new Error('Ownership bridge unavailable'))
    } else {
      resolve(true)
    }

    // Drain the real ownership helper and its completion callback.
    await pending.catch(() => undefined)
    await Promise.resolve()
    expect(getAudioContext).not.toHaveBeenCalled()
    playCompletionSound('session')
    expect(claim).toHaveBeenCalledTimes(1)
  }

  setHapticsMuted(false)
  window.hermesDesktop = { ...original, claimAmbientCue: vi.fn(async () => true) }
  playCompletionSound('session')
  await Promise.resolve()
  await Promise.resolve()
  expect(getAudioContext).toHaveBeenCalledTimes(1)
  expect($hapticsMuted.get()).toBe(false)
})

it('keeps the cue but stays silent in Do Not Disturb, and plays when it is off or unreadable', async () => {
  const claim = vi.fn(async () => true)
  const doNotDisturb = vi.fn(async () => true)
  window.hermesDesktop = { ...original, claimAmbientCue: claim, doNotDisturb }

  playCompletionSound('session')
  await vi.waitFor(() => expect(doNotDisturb).toHaveBeenCalledTimes(1))
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(claim).toHaveBeenCalledTimes(1)
  expect(getAudioContext).not.toHaveBeenCalled()

  previewCompletionSound()
  expect(getAudioContext).toHaveBeenCalledTimes(1)

  doNotDisturb.mockResolvedValueOnce(false).mockRejectedValueOnce(new Error('bridge gone'))
  playCompletionSound('session')
  playCompletionSound('session')
  await vi.waitFor(() => expect(getAudioContext).toHaveBeenCalledTimes(3))
})

it('stays silent on None and never claims the cue from an audible peer', () => {
  const claim = vi.fn(async () => true)
  window.hermesDesktop = { ...original, claimAmbientCue: claim }
  $completionSoundVariantId.set(NO_COMPLETION_SOUND_VARIANT_ID)

  playCompletionSound('session')
  previewCompletionSound()

  expect(claim).not.toHaveBeenCalled()
  expect(getAudioContext).not.toHaveBeenCalled()
})

it('in background mode leaves the cue to an unfocused window and still previews while focused', async () => {
  const claim = vi.fn(async () => true)
  const hasFocus = vi.spyOn(document, 'hasFocus').mockReturnValue(true)
  window.hermesDesktop = { ...original, claimAmbientCue: claim }
  $completionSoundWhen.set('background')

  playCompletionSound('session')
  expect(claim).not.toHaveBeenCalled()
  expect(getAudioContext).not.toHaveBeenCalled()

  previewCompletionSound()
  expect(getAudioContext).toHaveBeenCalledTimes(1)

  hasFocus.mockReturnValue(false)
  playCompletionSound('session')
  // `true` lets the main process refuse while another Hermes window is focused.
  expect(claim).toHaveBeenCalledWith('sound:session', true)
  await vi.waitFor(() => expect(getAudioContext).toHaveBeenCalledTimes(2))
  hasFocus.mockRestore()
})

it('does not let a suspended browser-bridge tab steal the completion sound from a playable peer (including when userActivation is absent)', async () => {
  const originalActivation = Object.getOwnPropertyDescriptor(navigator, 'userActivation')
  const originalAutoplayPolicy = Object.getOwnPropertyDescriptor(navigator, 'getAutoplayPolicy')
  const originalAudioCtx = Object.getOwnPropertyDescriptor(window, 'AudioContext')
  window.localStorage.clear()
  seedWebappSession('served-token')

  try {
    let audioState: AudioContextState = 'suspended'
    const close = vi.fn(async () => undefined)

    Object.defineProperty(window, 'AudioContext', {
      configurable: true,
      value: class ProbeAudioContext {
        close = close
        get state() {
          return audioState
        }
      }
    })

    Reflect.deleteProperty(window, 'hermesDesktop')
    expect(installBrowserDesktopBridge()).toBe(true)
    const suspendedBridge = window.hermesDesktop!
    const suspendedClaimSpy = vi.spyOn(suspendedBridge, 'claimAmbientCue')

    Reflect.deleteProperty(window, 'hermesDesktop')
    expect(installBrowserDesktopBridge()).toBe(true)
    const playableBridge = window.hermesDesktop!

    // Case 1: userActivation.hasBeenActive === false with suspended AudioContext bails before claiming.
    Object.defineProperty(navigator, 'userActivation', {
      configurable: true,
      value: { hasBeenActive: false, isActive: false }
    })
    window.hermesDesktop = suspendedBridge
    playCompletionSound('autoplay-session')
    await new Promise(resolve => setTimeout(resolve, 40))
    expect(suspendedClaimSpy).not.toHaveBeenCalled()
    expect(getAudioContext).not.toHaveBeenCalled()

    // Case 2: userActivation API absent altogether with suspended AudioContext also bails before claiming.
    Object.defineProperty(navigator, 'userActivation', {
      configurable: true,
      value: undefined
    })
    playCompletionSound('autoplay-session')
    await new Promise(resolve => setTimeout(resolve, 40))
    expect(suspendedClaimSpy).not.toHaveBeenCalled()
    expect(getAudioContext).not.toHaveBeenCalled()

    // Playable peer tab (userActivation.hasBeenActive === true) still claims and plays once.
    Object.defineProperty(navigator, 'userActivation', {
      configurable: true,
      value: { hasBeenActive: true, isActive: false }
    })
    window.hermesDesktop = playableBridge
    playCompletionSound('autoplay-session')

    await vi.waitFor(() => {
      expect(getAudioContext).toHaveBeenCalledTimes(1)
    })

    // A tab with userActivation absent whose AudioContext starts running (autoplay allowed) still plays.
    Object.defineProperty(navigator, 'userActivation', {
      configurable: true,
      value: undefined
    })
    audioState = 'running'
    window.hermesDesktop = suspendedBridge
    playCompletionSound('autoplay-running-session')

    await vi.waitFor(() => {
      expect(getAudioContext).toHaveBeenCalledTimes(2)
    })

    // Firefox-style getAutoplayPolicy('audiocontext') === 'allowed' also allows playing.
    audioState = 'suspended'
    Object.defineProperty(navigator, 'getAutoplayPolicy', {
      configurable: true,
      value: () => 'allowed'
    })
    playCompletionSound('autoplay-policy-session')

    await vi.waitFor(() => {
      expect(getAudioContext).toHaveBeenCalledTimes(3)
    })
  } finally {
    if (originalActivation) {
      Object.defineProperty(navigator, 'userActivation', originalActivation)
    } else {
      Reflect.deleteProperty(navigator, 'userActivation')
    }

    if (originalAutoplayPolicy) {
      Object.defineProperty(navigator, 'getAutoplayPolicy', originalAutoplayPolicy)
    } else {
      Reflect.deleteProperty(navigator, 'getAutoplayPolicy')
    }

    if (originalAudioCtx) {
      Object.defineProperty(window, 'AudioContext', originalAudioCtx)
    } else {
      Reflect.deleteProperty(window, 'AudioContext')
    }

    disposeActiveBrowserClientLogs()
    clearWebappSession()
    window.localStorage.clear()
    document.documentElement.removeAttribute('data-hermes-desktop-host')
  }
})

it('plays the turn-end sound once when two browser-bridge tabs observe the same session', async () => {
  window.localStorage.clear()
  seedWebappSession('served-token')

  try {
    Reflect.deleteProperty(window, 'hermesDesktop')
    expect(installBrowserDesktopBridge()).toBe(true)
    const firstBridge = window.hermesDesktop!

    Reflect.deleteProperty(window, 'hermesDesktop')
    expect(installBrowserDesktopBridge()).toBe(true)
    const secondBridge = window.hermesDesktop!

    window.hermesDesktop = firstBridge
    playCompletionSound('shared-session')
    window.hermesDesktop = secondBridge
    playCompletionSound('shared-session')

    await vi.waitFor(() => {
      expect(getAudioContext).toHaveBeenCalledTimes(1)
    })
    // Give any duplicate async claim a chance to settle too.
    await new Promise(resolve => setTimeout(resolve, 60))
    expect(getAudioContext).toHaveBeenCalledTimes(1)
  } finally {
    disposeActiveBrowserClientLogs()
    clearWebappSession()
    window.localStorage.clear()
    document.documentElement.removeAttribute('data-hermes-desktop-host')
  }
})
