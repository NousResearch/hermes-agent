// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { I18nProvider } from '@/i18n'
import { closeManualOnboarding } from '@/store/onboarding'
import { clearPendingProviderOAuth, peekPendingProviderOAuth } from '@/store/onboarding'
import { $routeRequest } from '@/store/recovery-requests'
import { $voiceLiveStatus } from '@/store/voice-live'
import { $voiceLiveOwnerStatuses, voiceLiveOwnerKey } from '@/store/voice-live-owners'
import { $wakeWord } from '@/store/wake-word'

import { useComposerVoice } from './hooks/use-composer-voice'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'
import { VoiceEngineRows } from './voice-engine-rows'
import { VoiceMenu } from './voice-menu'

const { configWrites, rig } = vi.hoisted(() => ({
  configWrites: vi.fn(async () => undefined),
  // The composer-voice rig: live sessions created, notices shown, the active route, a dictation.
  rig: {
    active: null as null | { connectionId: string; profile: string },
    dictation: null as null | PromiseWithResolvers<void>,
    live: [] as Array<{ handlers: { onClosed: (reason: string, usage: number) => void }; owner: unknown }>,
    notices: [] as Array<{ action?: { onClick: () => void }; id?: string }>,
    open: null as null | PromiseWithResolvers<void>
  }
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => rig.active?.connectionId ?? null,
  activeGatewayProfileKey: () => rig.active?.profile ?? 'default',
  requestGatewayForAgent: configWrites
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  notify: (notice: (typeof rig.notices)[number]) => {
    rig.notices.push(notice)
  }
}))

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceLiveStatus: () => new Promise(() => undefined)
}))

vi.mock('@/lib/voice-live-engines', () => ({
  LIVE_ENGINES: {
    'grok-live': {
      create: (handlers: (typeof rig.live)[number]['handlers'], owner: unknown) => {
        rig.live.push({ handlers, owner })

        return { close: vi.fn(), start: async () => rig.open?.promise }
      }
    }
  }
}))

vi.mock('@/app/chat/composer/hooks/use-voice-conversation', () => ({
  useVoiceConversation: () => ({ end: vi.fn(), status: 'idle' })
}))

vi.mock('@/app/chat/composer/hooks/use-voice-recorder', () => ({
  useVoiceRecorder: () => ({
    cancel: vi.fn(),
    dictate: vi.fn(),
    finishDictation: () => rig.dictation?.promise,
    hasDictation: () => Boolean(rig.dictation),
    voiceActivityState: { status: 'idle' },
    voiceStatus: 'idle'
  })
}))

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
  it("opens each missing engine's own vendor key card, and says only GPT-Live can run on Nous credits", () => {
    $voiceLiveStatus.set({
      available: false,
      engines: {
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
            <VoiceEngineRows disabled={false} />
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
  })
})

describe('VoiceEngineRows in a split of two agents (#137801)', () => {
  it("shows each composer its own agent's engines, writes a pick to that agent only, and offers no other agent's Keys page", async () => {
    const engines = (grok: boolean) => ({
      'grok-live': { available: grok, model: 'grok-voice-latest', reason: grok ? null : 'no xAI API key', source: null, voice: 'rex' }
    })
    const entry = (mode: 'chained' | 'grok-live', grok: boolean) => ({
      available: grok, engines: engines(grok), greeting: true, mode, model: '', reason: null, selected: mode, voice: ''
    })
    const key = (connectionId: string, profile: string) => voiceLiveOwnerKey({ connectionId, profile })!
    $voiceLiveOwnerStatuses.set({
      [key('conn-a', 'alpha')]: entry('chained', false),
      [key('conn-b', 'bot')]: entry('grok-live', true)
    })
    const rows = (connectionId: string, profile: string) => (
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId, profile }}>
        <div data-testid={profile}>
          <VoiceEngineRows disabled={false} />
        </div>
      </ComposerScopeProvider>
    )

    try {
      render(
        <I18nProvider configClient={null} initialLocale="en">
          <DropdownMenu open>
            <DropdownMenuContent>
              {rows('conn-a', 'alpha')}
              {rows('conn-b', 'bot')}
            </DropdownMenuContent>
          </DropdownMenu>
        </I18nProvider>
      )

      const checked = (profile: string) =>
        screen.getByTestId(profile).querySelector('[role="menuitemradio"][aria-checked="true"]')?.textContent

      expect(checked('alpha')).toMatch(/Speech-to-text/)
      expect(checked('bot')).toMatch(/Grok/)
      // alpha is not the active route's agent: the Keys page would save its xAI key elsewhere.
      expect(screen.getByTestId('alpha').textContent).not.toMatch(/add an xAI API key/)

      configWrites.mockClear()
      fireEvent.click(screen.getByTestId('bot').querySelector('[role="menuitemradio"][aria-checked="false"]')!)
      await waitFor(() => expect(configWrites).toHaveBeenCalled())

      expect(configWrites.mock.calls.map(call => (call as unknown[]).slice(0, 2))).toEqual([['conn-b', 'bot']])
      cleanup()

      // A composer whose owner was unresolved (ambient: agent A) when its call started, then
      // resolves to Bot B: the call's "Call again" and "Use API key", and a dictation hand-off
      // that finishes after the change, act for nobody.
      const A = { connectionId: 'conn-a', profile: 'alpha' }
      const B = { connectionId: 'conn-b', profile: 'bot' }
      const grok = (apiKey = true) => ({
        ...entry('grok-live', true),
        engines: {
          'grok-live': {
            ...engines(true)['grok-live'],
            auth: 'subscription' as const,
            credentials: { apiKey, nous: false, subscription: true }
          }
        }
      })
      rig.active = A
      $apiRequestScope.set({ ...A })
      const pane = () => {
        let owner: { connectionId?: string; profile?: string } = {}
        const hook = renderHook(
          () =>
            useComposerVoice({
              busy: false,
              clearDraft: vi.fn(),
              disabled: false,
              focusInput: vi.fn(),
              insertText: vi.fn(),
              onSubmit: vi.fn(),
              onTranscribeAudio: vi.fn(),
              sessionId: 'session',
              sessionKey: 'session',
              target: 'tile:test'
            } as never),
          {
            wrapper: ({ children }: { children: ReactNode }) => (
              <I18nProvider configClient={null} initialLocale="en">
                <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ...owner }}>{children}</ComposerScopeProvider>
              </I18nProvider>
            )
          }
        )
        $voiceLiveStatus.set(grok())

        return {
          hook,
          moveToB: () => {
            owner = B
            $voiceLiveOwnerStatuses.set({ [key('conn-b', 'bot')]: grok() })
            hook.rerender()
          }
        }
      }

      const closed = pane()
      await act(async () => closed.hook.result.current.startConversation())
      const call = rig.live.at(-1)!
      closed.moveToB()
      act(() => call.handlers.onClosed('connection_lost', 5))
      const callAgain = rig.notices.findLast(notice => notice.action)?.action?.onClick
      expect(callAgain).toBeTypeOf('function')
      await act(async () => callAgain?.())
      expect(closed.hook.result.current.voiceConversationActive).toBe(false)
      cleanup()

      rig.open = Promise.withResolvers()
      const refused = pane()
      await act(async () => refused.hook.result.current.startConversation())
      refused.moveToB()
      configWrites.mockClear()
      await act(async () => rig.open?.reject(new Error('refused')))
      rig.notices.find(notice => notice.id === 'voice-subscription-refused')?.action?.onClick()
      await act(async () => undefined)
      expect(configWrites).not.toHaveBeenCalled()
      cleanup()

      rig.open = null
      rig.dictation = Promise.withResolvers()
      const handoff = pane()
      act(() => handoff.hook.result.current.startConversation())
      handoff.moveToB()
      await act(async () => rig.dictation?.resolve())
      expect(handoff.hook.result.current.voiceConversationActive).toBe(false)
      cleanup()

      // The owner resolves to B between the call's pin and its live session: the session (and so
      // the whole call) is still A's.
      rig.dictation = null
      const sessions = rig.live.length
      const pinned = pane()
      act(() => {
        pinned.hook.result.current.startConversation()
        pinned.moveToB()
      })
      await waitFor(() => expect(rig.live.length).toBeGreaterThan(sessions))
      expect(rig.live.at(-1)?.owner).toEqual(A)
    } finally {
      $voiceLiveOwnerStatuses.set({})
      $apiRequestScope.set({ connectionId: null, profile: null })
      Object.assign(rig, { active: null, dictation: null, live: [], notices: [], open: null })
    }
  })
})
