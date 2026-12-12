// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { I18nProvider } from '@/i18n'
import { $routeRequest } from '@/store/recovery-requests'
import { $voiceLiveStatus } from '@/store/voice-live'
import { $wakeWord } from '@/store/wake-word'

import { VoiceEngineRows } from './voice-engine-rows'
import { VoiceMenu } from './voice-menu'

const BASE_WAKE = {
  available: true,
  enabled: false,
  engineFailing: false,
  listening: false,
  notice: '',
  pending: false,
  phrase: 'hey hermes',
  unheard: [],
  unsaved: '',
  unsavedIf: ''
}

beforeEach(() => {
  $routeRequest.set(null)
  $voiceLiveStatus.set(null)
  $wakeWord.set(BASE_WAKE)
})

afterEach(() => {
  cleanup()
  $routeRequest.set(null)
  $voiceLiveStatus.set(null)
  $wakeWord.set(BASE_WAKE)
})

describe('VoiceMenu wake-word feedback (HADESK-85)', () => {
  const baseProps = {
    autoSpeak: false,
    disabled: false,
    onDictate: vi.fn(),
    onStartConversation: vi.fn(),
    onToggleAutoSpeak: vi.fn(),
    state: { voice: { active: false, enabled: true } } as never,
    voiceStatus: 'idle' as const
  }

  it('shows wake.notice inside the open menu when wake word is unavailable', async () => {
    $wakeWord.set({ ...BASE_WAKE, notice: 'Microphone unavailable' })
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceMenu {...baseProps} />
      </I18nProvider>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice' }))
    await waitFor(() => {
      expect(screen.getByText('Microphone unavailable')).toBeTruthy()
    })
  })

  it('shows a loading state inside the open menu while wake word is starting', async () => {
    $wakeWord.set({ ...BASE_WAKE, pending: true })
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceMenu {...baseProps} />
      </I18nProvider>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice' }))
    await waitFor(() => {
      expect(screen.getByText('Loading…')).toBeTruthy()
    })
  })
})

describe('VoiceEngineRows missing key navigation (HADESK-87)', () => {
  it('offers an enabled menu item opening Voice settings when live voice is unavailable', () => {
    $voiceLiveStatus.set({
      available: false,
      engines: { 'gpt-live': { available: false, model: 'gpt-live-1', reason: 'no OpenAI API key', voice: 'marin' } },
      greeting: true,
      mode: 'chained',
      model: '',
      reason: null,
      selected: 'chained',
      voice: ''
    })
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <DropdownMenu open>
          <DropdownMenuContent>
            <VoiceEngineRows disabled={false} />
          </DropdownMenuContent>
        </DropdownMenu>
      </I18nProvider>
    )

    const reason = screen.getByText('Needs an OpenAI API key')
    const actionItem = reason.closest('[role="menuitem"]')
    expect(actionItem).not.toBeNull()
    expect(actionItem?.getAttribute('aria-disabled')).not.toBe('true')

    fireEvent.click(actionItem!)
    expect($routeRequest.get()?.path).toBe('/settings?tab=config:voice&full=1')
  })
})

describe('VoiceEngineRows engine family', () => {
  it('names the engine Auto picked and enables only the engines with a key', () => {
    $voiceLiveStatus.set({
      available: true,
      engines: {
        'gemini-live': { available: true, model: 'gemini-3.8-live', reason: null, voice: 'Laomedeia' },
        'gpt-live': { available: false, model: 'gpt-live-1', reason: 'no OpenAI API key', voice: 'marin' },
        'grok-live': { available: true, model: 'grok-voice-latest', reason: null, voice: 'eve' }
      },
      greeting: true,
      mode: 'grok-live',
      model: 'grok-voice-latest',
      reason: null,
      selected: 'auto',
      voice: 'eve'
    })
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <DropdownMenu open>
          <DropdownMenuContent>
            <VoiceEngineRows disabled={false} />
          </DropdownMenuContent>
        </DropdownMenu>
      </I18nProvider>
    )

    const auto = screen.getByRole('menuitemradio', { name: 'Auto — Grok Voice' })
    expect(auto.getAttribute('aria-checked')).toBe('true')
    const disabled = (name: RegExp) => screen.getByRole('menuitemradio', { name }).hasAttribute('data-disabled')
    expect(disabled(/^GPT-Live/)).toBe(true)
    expect(disabled(/^Grok Voice \(/)).toBe(false)
    expect(disabled(/^Gemini Live/)).toBe(false)
  })
})
