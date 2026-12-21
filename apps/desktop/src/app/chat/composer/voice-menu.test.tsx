// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { I18nProvider } from '@/i18n'
import { closeManualOnboarding } from '@/store/onboarding'
import { clearPendingProviderOAuth, peekPendingProviderOAuth } from '@/store/onboarding'
import { $routeRequest } from '@/store/recovery-requests'
import { $voiceLiveStatus } from '@/store/voice-live'
import { $wakeWord } from '@/store/wake-word'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'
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
  unheard: [], unsaved: '', unsavedIf: ''
}

beforeEach(() => {
  $routeRequest.set(null)
  $voiceLiveStatus.set(null)
  $wakeWord.set(BASE_WAKE)
})

afterEach(() => {
  cleanup()
  closeManualOnboarding()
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
  it("opens each missing engine's setup for the composer's agent, and says only GPT-Live can run on Nous credits", () => {
    $voiceLiveStatus.set({
      available: false,
      engines: {
        'elevenlabs-live': { available: false, model: '', reason: 'no key', source: null, voice: '' },
        'fish-live': { available: false, model: 'realtime-1-mini', reason: 'no key', source: null, voice: '' },
        'gemini-live': { available: true, model: 'gemini-3.8-live', reason: null, source: null, voice: 'Kore' },
        'gpt-live': { available: false, model: 'gpt-live-1', reason: 'no OpenAI API key', source: null, voice: 'marin' },
        'grok-live': { available: false, model: 'grok-voice-latest', reason: 'no xAI API key', source: null, voice: 'ara' }
      },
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
            <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'remote', profile: 'studio' }}>
              <VoiceEngineRows disabled={false} />
            </ComposerScopeProvider>
          </DropdownMenuContent>
        </DropdownMenu>
      </I18nProvider>
    )

    const opened = (text: string) => {
      const item = screen.getByText(text).closest('[role="menuitem"]')
      expect(item?.getAttribute('aria-disabled')).not.toBe('true')
      fireEvent.click(item!)
      const url = new URL($routeRequest.get()!.path, 'app://hermes')

      return [url.pathname, url.searchParams.get('tab'), url.searchParams.get('pview'), url.searchParams.get('key')]
    }

    expect(opened('Grok Voice: sign in or add an xAI API key')).toEqual(['/settings', 'providers', 'keys', 'XAI_API_KEY'])
    expect(opened('ElevenLabs Realtime: add an ElevenLabs API key')).toEqual([
      '/settings',
      'keys',
      null,
      'ELEVENLABS_API_KEY'
    ])
    expect($routeRequest.get()?.path).toContain('agentProfile=studio&panel=settings&connection=remote')
    expect(opened('Connect Fish Audio')).toEqual(['/settings', 'config:voice', null, null])
    expect(Object.fromEntries(new URL($routeRequest.get()!.path, 'app://hermes').searchParams)).toEqual({
      agentProfile: 'studio',
      connection: 'remote',
      page: 'conversation',
      panel: 'settings',
      tab: 'config:voice',
      voiceAccess: 'fish-live'
    })
    expect(opened('GPT-Live: sign in to Nous or ChatGPT, or add an OpenAI API key')).toEqual([
      '/settings',
      'providers',
      'keys',
      'OPENAI_API_KEY'
    ])
    // Gemini has its key: no row for it.
    expect(screen.queryByText(/^Gemini Live: sign in/)).toBeNull()
    expect(screen.getByText(/GPT-Live runs on your Nous account/)).toBeTruthy()
  })
})

describe('VoiceEngineRows Grok Voice sign-in', () => {
  it('offers the xAI sign-in when Grok Voice has no credential', () => {
    clearPendingProviderOAuth()
    $voiceLiveStatus.set({
      available: false,
      engines: {
        'grok-live': { available: false, model: 'grok-voice-latest', reason: 'no credential', source: null, voice: 'ara' }
      },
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

    expect(screen.getByText('Grok Voice: sign in or add an xAI API key')).toBeTruthy()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Sign in with xAI' }))
    expect(peekPendingProviderOAuth()).toBe('xai-oauth')
    clearPendingProviderOAuth()
  })
})

describe('VoiceEngineRows engine family', () => {
  it('names the engine Auto picked and enables only the engines with a key', () => {
    $voiceLiveStatus.set({
      available: true,
      engines: {
        'gemini-live': { available: true, model: 'gemini-3.8-live', reason: null, source: null, voice: 'Laomedeia' },
        'gpt-live': { available: false, model: 'gpt-live-1', reason: 'no OpenAI API key', source: null, voice: 'marin' },
        'grok-live': { available: true, model: 'grok-voice-latest', reason: null, source: null, voice: 'eve' }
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
    // An older gateway doesn't know Fish and would reject that mode.
    expect(screen.queryByRole('menuitemradio', { name: /^Fish Audio Realtime/ })).toBeNull()
  })
})
