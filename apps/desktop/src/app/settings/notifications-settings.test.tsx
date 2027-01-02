// Check that the visible sound control silences real cue callers without audio output.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { getAudioContext } from '@/lib/audio-context'
import { completionSoundMasterGain, playCompletionSound, previewCompletionSound } from '@/lib/completion-sound'
import { startThinkingSound, stopThinkingSound } from '@/lib/thinking-sound'
import { playWakeSound } from '@/lib/wake-sound'
import {
  $completionSoundVolume,
  DEFAULT_COMPLETION_SOUND_VOLUME,
  setCompletionSoundVolume
} from '@/store/completion-sound'
import { $hapticsMuted, setHapticsMuted } from '@/store/haptics'

import { NotificationsSettings } from './notifications-settings'

vi.mock('@/lib/audio-context', () => ({ getAudioContext: vi.fn(() => null) }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))
// Keep native alerts disabled while exercising the separate real sound owner.
vi.mock('@/store/native-notifications', async () => {
  const { atom } = await import('nanostores')

  return {
    $nativeNotifyPrefs: atom({ enabled: false, kinds: {} }),
    NATIVE_NOTIFICATION_KINDS: [],
    sendTestNativeNotification: vi.fn(),
    setNativeNotifyEnabled: vi.fn(),
    setNativeNotifyKind: vi.fn()
  }
})

beforeEach(() => {
  vi.useFakeTimers()
  setHapticsMuted(false)
  setCompletionSoundVolume(DEFAULT_COMPLETION_SOUND_VOLUME)
  vi.clearAllMocks()
})

afterEach(() => {
  cleanup()
  stopThinkingSound()
  setHapticsMuted(false)
  setCompletionSoundVolume(DEFAULT_COMPLETION_SOUND_VOLUME)
  vi.useRealTimers()
})

it('offers a persisted mute that silences automatic completion, wake and thinking cues with native alerts off', () => {
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="sounds" />
    </MemoryRouter>
  )
  const toggle = screen.getByRole('switch', { name: 'Mute interface sounds' })

  // Native alert preferences alone do not own the foreground completion cue.
  playCompletionSound()
  expect(getAudioContext).toHaveBeenCalledTimes(1)
  vi.mocked(getAudioContext).mockClear()
  fireEvent.click(toggle)
  expect($hapticsMuted.get()).toBe(true)
  expect(localStorage.getItem('hermes.desktop.hapticsMuted')).toBe('true')

  playCompletionSound()
  playWakeSound()
  startThinkingSound()
  act(() => vi.advanceTimersByTime(2_000))
  expect(getAudioContext).not.toHaveBeenCalled()

  // An explicit audition remains available without enabling automatic cues.
  previewCompletionSound()
  expect(getAudioContext).toHaveBeenCalledTimes(1)
  vi.mocked(getAudioContext).mockClear()

  cleanup()
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="sounds" />
    </MemoryRouter>
  )
  const restoredToggle = screen.getByRole('switch', { name: 'Mute interface sounds' })
  expect(restoredToggle.getAttribute('aria-checked')).toBe('true')
  fireEvent.click(restoredToggle)
  expect(localStorage.getItem('hermes.desktop.hapticsMuted')).toBe('false')
  previewCompletionSound()
  expect(getAudioContext).toHaveBeenCalledTimes(1)
})

it('silences cues in this window when a peer window saves mute', () => {
  localStorage.setItem('hermes.desktop.hapticsMuted', 'true')
  window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.hapticsMuted' }))
  playCompletionSound()
  playWakeSound()
  startThinkingSound()
  act(() => vi.advanceTimersByTime(2_000))
  expect($hapticsMuted.get()).toBe(true)
  expect(getAudioContext).not.toHaveBeenCalled()

  window.dispatchEvent(new StorageEvent('storage', { key: 'unrelated' }))
  expect($hapticsMuted.get()).toBe(true)
  localStorage.setItem('hermes.desktop.hapticsMuted', 'false')
  window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.hapticsMuted' }))
  expect($hapticsMuted.get()).toBe(false)
  playCompletionSound()
  expect(getAudioContext).toHaveBeenCalledTimes(1)

  setHapticsMuted(true)
  localStorage.removeItem('hermes.desktop.hapticsMuted')
  window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.hapticsMuted' }))
  expect($hapticsMuted.get()).toBe(false)
})

it('persists completion sound volume, maps gain cleanly, and silences playback at 0%', () => {
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="sounds" />
    </MemoryRouter>
  )

  const slider = screen.getByRole('slider', { name: 'Completion sound volume' })
  expect(slider).toHaveProperty('value', String(DEFAULT_COMPLETION_SOUND_VOLUME))
  expect(completionSoundMasterGain(0)).toBe(0)
  expect(completionSoundMasterGain(50)).toBeCloseTo(0.48, 5)
  expect(completionSoundMasterGain(100)).toBeCloseTo(0.96, 5)

  fireEvent.change(slider, { target: { value: '100' } })
  expect($completionSoundVolume.get()).toBe(100)
  expect(localStorage.getItem('hermes.desktop.completionSoundVolume')).toBe('100')

  fireEvent.change(slider, { target: { value: '0' } })
  expect($completionSoundVolume.get()).toBe(0)
  vi.mocked(getAudioContext).mockClear()
  playCompletionSound()
  previewCompletionSound()
  expect(getAudioContext).not.toHaveBeenCalled()
})

it('adopts a completion sound volume saved by a peer window', () => {
  // Turning the volume down in one window must silence the cue in every other one (shared preference).
  $completionSoundVolume.set(DEFAULT_COMPLETION_SOUND_VOLUME)

  localStorage.setItem('hermes.desktop.completionSoundVolume', '20')
  window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.completionSoundVolume' }))

  expect($completionSoundVolume.get()).toBe(20)
  // Adopted, not echoed back: the peer's value stays exactly what it wrote.
  expect(localStorage.getItem('hermes.desktop.completionSoundVolume')).toBe('20')
})

it('shows and follows the background-only choice a peer window saves', () => {
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="sounds" />
    </MemoryRouter>
  )
  const when = screen.getByRole('combobox', { name: 'Play completion sound' })
  expect(when.textContent).toBe('Always')

  const key = 'hermes.desktop.completionSoundWhen'
  localStorage.setItem(key, 'background')
  act(() => void window.dispatchEvent(new StorageEvent('storage', { key })))
  expect(when.textContent).toBe('Only when Hermes is in the background')

  localStorage.removeItem(key)
  act(() => void window.dispatchEvent(new StorageEvent('storage', { key })))
  expect(when.textContent).toBe('Always')
})

it('previews the volume only for keys that actually moved the slider', () => {
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="sounds" />
    </MemoryRouter>
  )

  const slider = screen.getByRole('slider', { name: 'Completion sound volume' })
  const audio = vi.mocked(getAudioContext)

  // Tabbing onto the slider, or a modifier alone, changes nothing and must stay silent.
  fireEvent.keyDown(slider, { key: 'Tab' })
  fireEvent.keyUp(slider, { key: 'Tab' })
  fireEvent.keyUp(slider, { key: 'Shift' })
  expect(audio).not.toHaveBeenCalled()

  // Arrow right moves the volume 50% → 55%: one preview.
  fireEvent.keyDown(slider, { key: 'ArrowRight' })
  fireEvent.change(slider, { target: { value: '55' } })
  fireEvent.keyUp(slider, { key: 'ArrowRight' })
  expect(audio).toHaveBeenCalledTimes(1)

  // At the 100% bound the same key cannot move it, so there is nothing to audition.
  fireEvent.change(slider, { target: { value: '100' } })
  audio.mockClear()
  fireEvent.keyDown(slider, { key: 'ArrowRight' })
  fireEvent.keyUp(slider, { key: 'ArrowRight' })
  expect(audio).not.toHaveBeenCalled()
})
