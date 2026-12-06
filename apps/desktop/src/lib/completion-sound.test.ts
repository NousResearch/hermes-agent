// @vitest-environment jsdom
// Check completion cue ownership races without opening a real audio device.
import { afterEach, expect, it, vi } from 'vitest'

import { getAudioContext } from '@/lib/audio-context'
import { disposeActiveBrowserClientLogs } from '@/lib/browser-client-logs'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import {
  $completionSoundVariantId,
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
    expect(claim).toHaveBeenCalledWith('sound:session')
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

it('stays silent on None and never claims the cue from an audible peer', () => {
  const claim = vi.fn(async () => true)
  window.hermesDesktop = { ...original, claimAmbientCue: claim }
  $completionSoundVariantId.set(NO_COMPLETION_SOUND_VARIANT_ID)

  playCompletionSound('session')
  previewCompletionSound()

  expect(claim).not.toHaveBeenCalled()
  expect(getAudioContext).not.toHaveBeenCalled()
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
